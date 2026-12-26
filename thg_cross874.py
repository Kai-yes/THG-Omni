#!/usr/bin/env python3
"""Paired 2 x 4 NExT-QA diagnostic. Keep next to thg_filter_pair.py.
--prepare, --smoke --gpu 7, --run --gpu 7, --score. No training or downloads.
Only --score and the final scoring phase of --run use test answers.
"""
from pathlib import Path
import argparse, os, sys, re, json, subprocess, shlex, time, fcntl, shutil
from collections import Counter
from contextlib import nullcontext
os.chdir(Path(__file__).resolve().parent)
import thg_filter_pair as b

SRC=b.N/'thg_filter_pair_v1'
OUT=b.N/'thg_cross874_v1'
SESSION='thg_cross874_v1'
ARMS=('none','text','shuffled','matched')
STAGES=('task','joint')
SHUFFLE_SEED=20261119
BOOT=20261223
PREFIX='Auxiliary structured visual evidence:\n'
CHECK=b.check
def say(*x):print(*x,flush=True)
def path(sid):return OUT/'qa'/(sid+'.json')

# Same video-disjoint, bijective control as S15, restricted to this frozen subset.
def make_shuffle_map(samples):
    import random
    from collections import defaultdict
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["video_id"]].append(sample["sample_id"])
    rng = random.Random(SHUFFLE_SEED)
    videos = sorted(groups)
    rng.shuffle(videos)
    ordered = []
    for video in videos:
        group = sorted(groups[video])
        rng.shuffle(group)
        ordered.extend(group)
    shift = max(map(len, groups.values()))
    if shift * 2 > len(ordered):
        raise RuntimeError("Cannot derange videos: one video supplies more than half the questions")
    mapping = {sid: ordered[(i + shift) % len(ordered)] for i, sid in enumerate(ordered)}
    video_by_id = {sample["sample_id"]: sample["video_id"] for sample in samples}
    if len(set(mapping.values())) != len(samples):
        raise RuntimeError("Graph shuffle must be a one-to-one permutation")
    if any(video_by_id[sid] == video_by_id[donor] for sid, donor in mapping.items()):
        raise RuntimeError("A shuffled graph came from the same video")
    return mapping



# Reuse the previous NExT-QA plaintext renderer.
def render_plaintext(text):
    """Render each JSON record as field sentences; retain all fields/values.

    Keep record and field order, strings verbatim, numeric precision as parsed,
    nested scope, confidence, IDs, ratios and geometry. Lists retain JSON list
    notation to avoid losing item boundaries. Geometry triples become sentences.
    This is a serialization control, not an unstructured information ablation.
    """
    lines, records, values, triples = [], 0, 0, 0

    def sentences(obj):
        nonlocal values
        out = []
        for key, value in obj.items():
            # Reject ambiguous labels rather than silently collapse key names.
            label = key.replace("_", " ")
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", key):
                raise ValueError(f"Unexpected field key: {key!r}")
            if isinstance(value, dict) and value:
                out.append(label + ": (" + sentences(value) + ").")
            else:
                values += 1
                # Quotes preserve arbitrary string punctuation and exact text.
                out.append(label + " is " + json.dumps(value, ensure_ascii=False) + ".")
        return " ".join(out)

    for line in text.splitlines():
        if line.startswith("{"):
            obj = json.loads(line)
            if not isinstance(obj, dict) or "claim_type" not in obj:
                raise ValueError("Unknown claim schema")
            records += 1
            lines.append("Claim: " + sentences(obj))
        elif line.startswith("- ("):
            match = re.fullmatch(r"- \(([^,()]+), ([^,()]+), ([^,()]+)\)", line)
            if not match:
                raise ValueError(f"Unknown geometric relation: {line}")
            subject, relation, target = match.groups()
            lines.append(f"- {subject} has relation {relation} to {target}.")
            triples += 1
        else:
            lines.append(line)
    rendered = "\n".join(lines)
    return rendered, dict(claims=records, leaf_fields=values, geometry_relations=triples)


def training_inventory():
    # Independent of inference. Read only schema/aggregate metadata, never print targets.
    train=b.R/'outputs/training/s31x_task_initialized_joint_graph_dataset_v2'
    scripts=b.R/'scripts/training'
    report={}
    for name in ('s31x_train.jsonl','s31x_development.jsonl','s31x_protocol_and_freeze.json'):
        src=train/name
        try:
            if not src.is_file():report[name]='missing';continue
            if name.endswith('jsonl'):
                cols=Counter();n=0;counts=Counter()
                with src.open(encoding='utf-8-sig') as f:
                    for line in f:
                        if not line.strip():continue
                        r=json.loads(line);n+=1
                        cols.update(r.keys())
                        for key in ('kind','sample_kind','example_kind','training_kind','task_type'):
                            if key in r:counts[str(r[key])[:65]]+=1;break
                report[name]=dict(n=n,columns=sorted(cols),kinds=dict(counts) if len(counts)<16 else {})
            else:
                meta=b.read(src)
                report[name]={k:meta.get(k) for k in ('schema_version','status','train_rows','train_kinds','development_rows','seed')}
        except Exception as exc:report[name]=str(exc)[:180]
    for prefix in ['S31X','S31Y']:
        report[prefix]=sorted(f.name for f in scripts.glob(prefix+'*.py'))
    report['joint_summary']=(b.TRAIN/'summary.json').is_file()
    b.atomic_json(OUT/'training_inventory.json',report)
    say('后续等预算训练所需文件（本轮不训练）',json.dumps(report,ensure_ascii=False)[:1800])

def prepare():
    for src in (b.S20_PATH,b.S02_PATH,SRC/'plan.json',SRC/'qa_settings.json',SRC/'verify_settings.json',b.FROZEN/'nextqa_test_8564_answers.json'):
        CHECK(src.is_file(),'缺少原项目文件 '+str(src))
    plan=b.read(SRC/'plan.json');cfg=b.read(SRC/'qa_settings.json')
    CHECK(cfg['plan']==b.digest(plan) and cfg['fps']==0.25 and cfg['seed']==b.SEED,'旧实验 plan 或采样配置不匹配')
    media=b.read(SRC/'verify_settings.json')['assets']['media']
    qs=plan['questions'];byid={q['sample_id']:q for q in qs};vids={q['video'] for q in qs}
    CHECK(len(qs)==len(byid)==874 and len(vids)==plan['n_videos']==100,'需要原来的 874 题及 100 个视频')
    for v in vids:
        m=media[v]
        CHECK(m['video'] and Path(m['video']).is_file() and (not m['audio'] or Path(m['audio']).is_file()),'缺媒体 '+v)
    for k in ('base','task','joint'):
        p=cfg['weights'][k];CHECK(b.ready(k,p),'缺权重 '+k+' '+str(p))
    donors=make_shuffle_map([dict(video_id=q['video'],sample_id=q['sample_id']) for q in qs])
    examples=[];old={};tot=Counter()
    for sid,q in byid.items():
        CHECK(re.fullmatch(r'NExTQA_test_\d+',sid),'异常题号 '+sid)
        graph=PREFIX+q['body'];text,counts=render_plaintext(graph)
        CHECK(counts['claims']==len(q['keys']),'转换后声明数不一致 '+sid)
        if q['keys']:
            CHECK(q['body']==q['prefix']+'\n'+'\n'.join(plan['claims'][k]['line'] for k in q['keys']),'原图内容与声明不符 '+sid)
        tot.update(counts)
        graphs=dict(none='',text=text,shuffled=PREFIX+byid[donors[sid]]['body'],matched=graph)
        examples.append(dict(sid=sid,video=q['video'],qtype=q['qtype'],donor=donors[sid],graphs=graphs))
        f=SRC/'qa'/(sid+'.json')
        if f.is_file():
            row=b.read(f)
            CHECK(row['sample_id']==sid and row['video']==q['video'],'旧预测编号错位 '+sid)
            ans=row['answers']['unfiltered']
            CHECK('raw' in ans and 'prediction' in ans,'旧预测格式异常 '+sid)
            old[sid]=ans
    CHECK(tot['claims']==sum(len(q['keys']) for q in qs),'转换遗漏')
    # Blind pilot, chosen without looking at correctness or any labels.
    pilot=[]
    def add(sid):
        if sid not in pilot and len(pilot)<6:pilot.append(sid)
    add(max(byid,key=lambda sid:len(byid[sid]['body'])))
    for cond in (lambda q:not media[q['video']]['audio'],lambda q:not q['keys']):
        for q in qs:
            if cond(q):add(q['sample_id']);break
    for typ in sorted({q['qtype'] for q in qs}):
        add(next(q['sample_id'] for q in qs if q['qtype']==typ))
    for sid in byid:add(sid)
    sig=dict(version='cross874_v1',source_qa=cfg,media=b.digest(media),old_predictions=b.digest(old),
             inputs=b.digest(examples),arms=list(ARMS),stages=list(STAGES),tokens=32,bootstrap_seed=BOOT,
             shuffle_seed=SHUFFLE_SEED,pilot=pilot,primary='(joint matched - joint text) - (task matched - task text)',
             helper=b.digest(Path(b.__file__).read_text()),main=b.digest(Path(__file__).read_text()))
    b.lock(OUT/'protocol.json',sig)
    b.lock(OUT/'donors.json',donors)
    b.atomic_json(OUT/'example.json',max(examples,key=lambda x:len(x['graphs']['matched'])))
    complete=sum(path(sid).is_file() for sid in byid)
    report=dict(questions=len(qs),videos=len(vids),cells=8*len(qs),old_joint_matched=len(old),
        missing_audio_videos=sum(not media[v]['audio'] for v in vids),no_semantic=sum(not q['keys'] for q in qs),
        text_unchanged=sum(x['graphs']['matched']==x['graphs']['text'] for x in examples),
        shuffled_unchanged=sum(x['graphs']['matched']==x['graphs']['shuffled'] for x in examples),
        same_video_donors=0,**tot)
    b.atomic_json(OUT/'coverage.json',report)
    say('固定输入',json.dumps(report,ensure_ascii=False))
    say('试跑题号',pilot,'完整保存',complete,'/ 874','输出',OUT)
    return examples,old,media,cfg,byid,pilot

def infer(bundle,smoke=False):
    import torch
    examples,old,media,cfg,byid,pilot=bundle
    w=cfg['weights']
    CHECK(torch.cuda.is_available() and torch.cuda.device_count()==1,'需要单张可见 GPU')
    s20=b.module_at(b.S20_PATH)
    from transformers import Qwen2_5OmniProcessor
    from qwen_omni_utils import process_mm_info
    torch.manual_seed(b.SEED)
    proc=Qwen2_5OmniProcessor.from_pretrained(w['base'],local_files_only=True)
    # Task-LoRA is already merged into the backbone. The only switch is joint LoRA.
    model=b.load_model('thg_matched_graph',w['base'],w['task'],w['joint'])
    CHECK(hasattr(model,'disable_adapter'),'无法独立切换 joint adapter')
    def one(x,reuse):
        sid=x['sid'];q=byid[sid];m=media[x['video']]
        ans={s:{} for s in STAGES};mm=None;lengths={}
        for arm in ARMS:
            graph=x['graphs'][arm]
            content=b.chat_media(m,cfg['fps'])+[dict(type='text',text=b.build_user_text(s20,q,graph))]
            msg=[dict(role='system',content=[dict(type='text',text=b.SYSTEM_PROMPT)]),dict(role='user',content=content)]
            if mm is None:mm=process_mm_info(msg,use_audio_in_video=False)
            aud,imgs,vid=mm
            prompt=proc.apply_chat_template([msg],tokenize=False,add_generation_prompt=True)
            batch=proc(text=prompt,audio=aud,images=imgs,videos=vid,return_tensors='pt',padding=True,use_audio_in_video=False)
            batch=batch.to('cuda:0').to(model.dtype);lengths[arm]=int(batch.input_ids.shape[1])
            for stage in STAGES:
                if reuse and stage=='joint' and arm=='matched':
                    ans[stage][arm]=old[sid];continue
                with (model.disable_adapter() if stage=='task' else nullcontext()),torch.inference_mode():
                    ids=model.generate(**batch,do_sample=False,max_new_tokens=32,eos_token_id=151645,pad_token_id=151643)
                raw=proc.decode(ids[0,lengths[arm]:],skip_special_tokens=True).strip()
                ans[stage][arm]=dict(raw=raw,prediction=b.extract_single_choice(s20,raw))
                del ids
            del batch
        b.atomic_json(path(sid),dict(sid=sid,video=x['video'],answers=ans,tokens=lengths,reused_joint_matched=reuse))
        say(sid,{s:[ans[s][a]['prediction'] for a in ARMS] for s in STAGES},lengths)
    index={x['sid']:x for x in examples}
    for sid in pilot:
        if not path(sid).exists():one(index[sid],False)
    rows=[b.read(path(s)) for s in pilot]
    missing=[s+'_'+k for s in STAGES for k in ARMS if all(r['answers'][s][k]['prediction'] is None for r in rows)]
    CHECK(not missing,'试跑整组均无法解析，停止推理 '+str(missing))
    differences=[r['sid'] for r in rows if r['sid'] not in old or r['answers']['joint']['matched']['prediction']!=old[r['sid']]['prediction']]
    reuse=len(old)==len(examples) and not differences
    b.lock(OUT/'cache_policy.json',dict(pilot_differences=differences,reuse=reuse))
    say('试跑完成，复用剩余旧联合模型匹配图预测',reuse,'试跑不一致题号',differences)
    if smoke:return
    todo=[x for x in examples if not path(x['sid']).exists()]
    for n,x in enumerate(todo,len(examples)-len(todo)+1):
        one(x,reuse)
        if n%5==0 or n==len(examples):say('已保存',n,'/ 874，峰值显存 GiB',round(torch.cuda.max_memory_allocated()/2**30,2))

def score(bundle):
    import numpy as np
    examples,old,_,_,_,pilot=bundle
    pending=sum(not path(x['sid']).is_file() for x in examples)
    CHECK(not pending,'还有 '+str(pending)+' 道题未推理，不提前计分')
    policy=b.read(OUT/'cache_policy.json')
    s02=b.module_at(b.S02_PATH)
    gold={str(s02.sample_id(r)):s02.normalize_gold(r) for r in s02.load_rows(b.FROZEN/'nextqa_test_8564_answers.json')}
    names=[s+'_'+k for s in STAGES for k in ARMS]
    vals=[];invalid=Counter();tokens=[];reused=0
    for x in examples:
        sid=x['sid'];r=b.read(path(sid))
        CHECK(r['sid']==sid and r['video']==x['video'] and gold.get(sid) is not None,'题号不一致或答案缺失 '+sid)
        CHECK(r['reused_joint_matched']==(policy['reuse'] and sid not in pilot),'缓存策略不一致 '+sid)
        if r['reused_joint_matched']:
            CHECK(r['answers']['joint']['matched']==old[sid],'缓存内容改变 '+sid);reused+=1
        row=[]
        for s in STAGES:
            for k in ARMS:
                pred=r['answers'][s][k]['prediction']
                y=s02.normalize_prediction(pred) if pred is not None else None
                invalid[s+'_'+k]+=int(y is None)
                row.append(int(y is not None and y==gold[sid]))
        vals.append(row);tokens.append([r['tokens'][k] for k in ARMS])
    mat=np.asarray(vals,dtype=float);tok=np.asarray(tokens)
    def summary(mask):
        ii=np.flatnonzero(mask)
        if not len(ii):return None
        x=mat[ii];v=[examples[j]['video'] for j in ii]
        d={};paired={}
        for control in ('text','none','shuffled'):
            for i,s in enumerate(STAGES):
                name=s+'_matched_minus_'+control
                change=x[:,4*i+3]-x[:,4*i+ARMS.index(control)]
                d[name]=change
                paired[name]=dict(fixes=int((change>0).sum()),regressions=int((change<0).sum()))
            d['interaction_vs_'+control]=d['joint_matched_minus_'+control]-d['task_matched_minus_'+control]
        diffs=np.column_stack(list(d.values()))
        _,ix=np.unique(v,return_inverse=True)
        sizes=np.bincount(ix);nv=len(sizes);sums=np.zeros((nv,diffs.shape[1]));np.add.at(sums,ix,diffs)
        ci=None
        if nv>1:
            rng=np.random.default_rng(BOOT)
            mult=rng.multinomial(nv,np.full(nv,1/nv),size=5000)
            ci=np.percentile(100*(mult@sums)/(mult@sizes)[:,None],[2.5,97.5],axis=0)
        return dict(n=len(ii),videos=nv,accuracy_pct=dict(zip(names,(100*x.mean(axis=0)).round(4).tolist())),
            paired_delta_pp={k:dict(mean=round(float(100*diffs[:,j].mean()),4),
                ci95=None if ci is None else ci[:,j].round(4).tolist(),**paired.get(k,{})) for j,k in enumerate(d)})
    groups={'Causal':('CH','CW'),'Temporal':('TC','TN','TP'),'Descriptive':('DC','DL','DO')}
    result=dict(primary=summary([True]*len(examples)),primary_contrast='interaction_vs_text',
        exploratory_by_type={name:summary([x['qtype'] in kinds for x in examples]) for name,kinds in groups.items()},
        raw_question_types=dict(Counter(x['qtype'] for x in examples)),invalid_counted_wrong=dict(invalid),
        mean_prompt_tokens=dict(zip(ARMS,tok.mean(axis=0).round(2).tolist())),
        mean_text_minus_matched_tokens=round(float((tok[:,1]-tok[:,3]).mean()),2),
        reused_joint_matched=reused,coverage=b.read(OUT/'coverage.json'),
        definition='interaction_vs_text = (joint matched - joint text) - (task matched - task text) in pp. Paired bootstrap, 5000 video draws of 100 clusters with replacement for overall, question weighted. Conditional on fixed shuffle. Subgroups exploratory. Format sensitivity is not an equal-budget training comparison.')
    b.atomic_json(OUT/'summary.json',result)
    say(json.dumps(result['primary'],indent=2))
    say('无法解析按错计',dict(invalid),'平均输入长度',result['mean_prompt_tokens'])
    say('评分完成',OUT/'summary.json')

def main():
    p=argparse.ArgumentParser();m=p.add_mutually_exclusive_group(required=True)
    for name in ['prepare','run','smoke','score']:m.add_argument('--'+name,action='store_true')
    p.add_argument('--gpu',type=int,default=0);p.add_argument('--foreground',action='store_true')
    a=p.parse_args();CHECK(a.gpu>=0,'卡号应当非负');OUT.mkdir(parents=True,exist_ok=True);log=OUT/'run.log'
    if (a.run or a.smoke) and not a.foreground:
        log.touch(exist_ok=True)
        CHECK(shutil.which('tmux'),'需要 tmux')
        if subprocess.run(['tmux','has-session','-t','='+SESSION],capture_output=True).returncode==0:
            say('任务已存在',log);return
        cmd=shlex.join([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--foreground'])
        bcmd='export PATH='+shlex.quote(os.environ['PATH'])+'; '+cmd+' 2>&1 | tee -a '+shlex.quote(str(log))
        subprocess.run(['tmux','new-session','-d','-s',SESSION,'-c',str(Path.cwd()),'bash -o pipefail -c '+shlex.quote(bcmd)],check=True)
        say('已提交 tmux',SESSION,'GPU',a.gpu,log);return
    os.environ['CUDA_VISIBLE_DEVICES']=''
    with (OUT/'run.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bundle=prepare()
        if a.prepare:
            training_inventory()
            say('PREPARE PASS。未读取测试答案，未加载模型。');return
        if a.run or a.smoke:
            if a.smoke and (OUT/'cache_policy.json').is_file():
                say('六题试跑已经完成，使用 --run 继续');return
            if not (OUT/'cache_policy.json').is_file() or any(not path(x['sid']).exists() for x in bundle[0]):
                while True:
                    free=int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                    if free>=30000:break
                    say('等待 GPU',a.gpu,'剩余 MiB',free);time.sleep(60)
                os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(a.gpu),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
                infer(bundle,a.smoke)
            if a.smoke:return
        score(bundle)
if __name__=='__main__':main()
