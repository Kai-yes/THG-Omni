#!/usr/bin/env python3
"""Step-matched text supervision control for THG-Omni. Run from the project root.
python -B thg_text_sft.py --prepare
python -B thg_text_sft.py --run --gpu 7
--run launches tmux, then CPU preparation, isolated smoke, formal training,
874 x 4 predictions, and paired scoring. --score reads complete outputs only.
No original files modified. No automatic model downloads. No confidence intervals.
"""
import argparse, fcntl, hashlib, importlib, json, math, os, re, shlex
import shutil, subprocess, sys, time
from pathlib import Path
from collections import Counter
from functools import lru_cache
HERE=Path(__file__).resolve()
ROOT=HERE.parent
os.chdir(ROOT)
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import thg_cross874 as cx
b=cx.b
read=b.read
save=b.atomic_json
require=b.check
OUT=ROOT/'outputs/training/thg_text_sft_v1'
DATA=OUT/'data'
EV=ROOT/'outputs/nextqa/thg_text_sft874_v1'
OLD=ROOT/'outputs/nextqa/thg_cross874_v1'
SCRIPTS=ROOT/'scripts/training'
Y='S31Y_train_task_initialized_joint_graph_lora'
X=ROOT/'outputs/training/s31x_task_initialized_joint_graph_dataset_v2'
ORIG=ROOT/'outputs/training/s31y_task_initialized_joint_graph_lora_v1'
SESSION='thg_text_sft_v1'
ARMS=('none','text','shuffled','matched')
DROPOUT='task_qa_graph_dropout'
EXPECTED={DROPOUT:1155,'verified_graph_qa':578,'task_qa_matched_graph':866,
          'graph_matching_matched':144,'graph_matching_mismatched':144}
SETTINGS=dict(seed=42,epochs=1,train_samples=2887,development_samples=312,
    gradient_accumulation_steps=16,expected_optimizer_steps_total=181,learning_rate=1e-5,
    weight_decay=0.,max_grad_norm=1.,lora_rank=8,lora_alpha=16,lora_dropout=0.05,
    video_fps=0.25,video_min_pixels=784,video_max_pixels=38416)
def say(*s):print(time.strftime('%F %T'),*s,flush=True)
def digest_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()
def freeze(p,obj):
    if p.exists():
        require(read(p)==obj,'配置与旧结果不一致，已停止以防混用 '+str(p))
    else:save(p,obj)
def lines(path):
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():yield json.loads(line)
def save_rows(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    if p.exists() and digest_file(p)==digest_file(tmp):tmp.unlink()
    else:tmp.replace(p)
def y_module():
    sys.path.insert(0,str(SCRIPTS))
    y=importlib.import_module(Y)
    require(y.ROOT.resolve()==ROOT,'请在原项目目录下使用 S31Y')
    return y

# S31I uses one JSON claim per line and S23A uses "- key: value".
# Follow the exact cross874 claim renderer; preserve the original headers and
# identifiers. An incomplete final fact in S31X is not a complete observation.
def fact(line):
    key,sep,val=line[2:].partition(': ')
    require(bool(key and sep and val),'无法解析几何事实 '+line[:80])
    if key.endswith(('.first_frame','.coverage_ratio')):
        who,field=key.rsplit('.',1)
        return 'The '+field.replace('_',' ')+' of '+who+' is '+val+'.'
    m=re.fullmatch(r'P\((\S+) (left_of|right_of|above|below) (\S+)\)',key)
    if m:
        a,rel,c=m.groups()
        return 'The probability that '+a+' is '+rel.replace('_',' ')+' '+c+' is '+val+'.'
    if key in ('late_minus_early_normalized_distance','co_visible_ratio','positive_iou_frame_fraction'):
        key=key.replace('_',' ')
    return 'The value of '+key+' is '+val+'.'

@lru_cache(maxsize=8192)
def convert(graph):
    out=[];stat=Counter()
    if not graph:return '',{}
    require(graph.startswith(cx.PREFIX),'缺少原始 evidence 前缀')
    chunks=graph.split('\n')
    truncated=chunks[-1]=='[TRUNCATED]'
    for i,line in enumerate(chunks):
        partial=truncated and i==len(chunks)-2
        if line in ('','Auxiliary structured visual evidence:','Structured scene-graph facts:',
                    'Verified human-centric graph evidence:','[TRUNCATED]'):
            out.append(line);continue
        if partial:
            # Preserve a clipped record exactly instead of adding missing closing fields.
            try:
                if not line.startswith('{'):raise ValueError()
                json.loads(line)
            except ValueError:
                out.append(line);stat['verbatim_cut_tails']+=1;continue
        if line.startswith(('{','- (')):
            sentence,counts=cx.render_plaintext(line)
            stat.update(counts)
        elif line.startswith('- '):
            sentence=fact(line);stat['facts']+=1
        else:
            raise ValueError('未识别 S31X 证据格式 '+repr(line[:100]))
        out.append(sentence)
    text='\n'.join(out)
    require(text!=graph and stat['claims']+stat['facts']+stat['geometry_relations']>0,
            '该样本没有完整可转换的事实，已停止')
    require(text.endswith('[TRUNCATED]')==truncated,'截断标记不一致')
    return text,dict(stat)

def converted_rows(rows,label,tokenizer):
    stats=Counter();result=[];by_kind=Counter()
    for raw in rows:
        g=raw['graph_text'];kind=raw['sample_kind']
        require((kind==DROPOUT)==(g==''),'空证据类型不符 '+raw['sample_id'])
        try:t,counts=convert(g)
        except Exception as exc:raise ValueError(raw['sample_id']+' '+str(exc)) from exc
        row=dict(raw,graph_text=t)
        require(dict(row,graph_text=g)==raw,'更改了非证据字段')
        result.append(row)
        stats['rows']+=1;stats['changed']+=int(t!=g)
        stats['inherited_truncations']+=int(g.endswith('[TRUNCATED]'))
        stats.update(counts)
        if g:by_kind[kind]+=1
        for name,txt in [('graph',g),('text',t)]:
            n=len(tokenizer.encode(txt,add_special_tokens=False)) if txt else 0
            stats[name+'_evidence_tokens']+=n
            stats['max_'+name+'_evidence_tokens']=max(stats['max_'+name+'_evidence_tokens'],n)
    require(stats['changed']==(1732 if label=='train' else 312),'非空证据转换数量不符')
    return result,dict(stats,changed_by_kind=dict(by_kind))

def adapter_signature(p):
    return {k:digest_file(p/k) for k in ('adapter_config.json','adapter_model.safetensors')}
def eval_inputs():
    # Reconstruct the four previously frozen inputs without invoking cx.prepare()
    # because that function writes to the original experiment directory.
    sig=read(OLD/'protocol.json')
    plan=read(cx.SRC/'plan.json');cfg=read(cx.SRC/'qa_settings.json')
    media=read(cx.SRC/'verify_settings.json')['assets']['media']
    require(cfg==sig['source_qa'] and cfg['plan']==b.digest(plan) and cfg['fps']==.25 and
            sig['media']==b.digest(media) and cfg['seed']==b.SEED,'旧 QA 条件已改变')
    donors=read(OLD/'donors.json')
    byid={q['sample_id']:q for q in plan['questions']}
    require(len(byid)==len(plan['questions'])==874 and len({q['video'] for q in byid.values()})==100,
            '需要冻结的 874 题、100 个视频')
    require(set(donors)==set(donors.values())==set(byid),'打乱映射不完整')
    require(sig['arms']==list(ARMS) and sig['tokens']==32,'旧评测参数不同')
    examples=[]
    for sid,q in byid.items():
        donor=byid[donors[sid]]
        require(re.fullmatch(r'NExTQA_test_\d+',sid) and donor['video']!=q['video'],'打乱图错误')
        graph=cx.PREFIX+q['body']
        text,counts=cx.render_plaintext(graph)
        require(counts['claims']==len(q['keys']),'声明数不同')
        m=media[q['video']]
        require(Path(m['video']).is_file() and (not m['audio'] or Path(m['audio']).is_file()),'缺视频或音频 '+sid)
        require((OLD/'qa'/(sid+'.json')).is_file(),'缺少历史图模型结果 '+sid)
        examples.append(dict(sid=sid,video=q['video'],qtype=q['qtype'],donor=donors[sid],
                        graphs=dict(none='',text=text,shuffled=cx.PREFIX+donor['body'],matched=graph)))
    require(b.digest(examples)==sig['inputs'],'评测输入与 cross874 不一致')
    return examples,byid,media,cfg,sig

def prepare():
    y=y_module()
    src=y.validate_and_prepare(X)
    y.check_adapter(y.DEFAULT_TASK_ADAPTER)
    ref=read(ORIG/'summary.json')
    require(ref['status']=='PASS' and (ref['training_presentations'],ref['epochs'],ref['optimizer_steps'])==(2887,1,181),
            '原训练设置不一致')
    if (ORIG/'protocol.json').exists():
        original=read(ORIG/'protocol.json')
        require(all(original.get(k)==v for k,v in SETTINGS.items()),'原训练超参数不一致')
    require(y.s25.GRADIENT_ACCUMULATION_STEPS==16 and y.s25.SEED==42 and y.LR==1e-5 and
            y.s16.LORA_RANK==8 and y.s16.LORA_ALPHA==16 and y.s16.LORA_DROPOUT==.05,'LoRA/训练参数变化')
    require(len(src[4])==312 and Counter(r['sample_kind'] for r in src[3])==EXPECTED,'训练数据规模不一致')
    examples,byid,media,cfg,sig=eval_inputs()
    for k,p in [('base',y.DEFAULT_MODEL),('task',y.DEFAULT_TASK_ADAPTER)]:
        require(Path(cfg['weights'][k]).resolve()==p.resolve() and b.ready(k,str(p)),'训练/推理模型不一致 '+k)
    require(Path(cfg['weights']['joint']).resolve()==Path(ref['best_adapter']).resolve(),'旧对照不对应 S31Y')
    for p in [b.S20_PATH,b.S02_PATH,b.FROZEN/'nextqa_test_8564_answers.json']:
        require(p.is_file(),'缺少 '+str(p))
    from transformers import Qwen2_5OmniProcessor
    tokenizer=Qwen2_5OmniProcessor.from_pretrained(str(y.DEFAULT_MODEL),local_files_only=True).tokenizer
    stats={};products={};splits={}
    for name,f in [('train',src[1]),('development',src[2])]:
        raw=list(lines(f)); target,stats[name]=converted_rows(raw,name,tokenizer)
        # Check both versions using S31Y's actual prompt function before allocating a GPU.
        for source,rendered in zip(src[3 if name=='train' else 4],target):
            g=source['graph_text'];t=rendered['graph_text']
            if not g:continue
            a=y.joint_prompt(source,g)
            z=y.joint_prompt(dict(source,graph_text=t),t)
            require(g in a and a.replace(g,t,1)==z,'原提示模板发生截断或其他变化 '+source['sample_id'])
        splits[name]=target
        prod=DATA/f's31x_{name}.jsonl'
        products[name]=dict(path=str(prod),source_sha256=digest_file(f),
            sha256=hashlib.sha256(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in target).encode()).hexdigest())
        say(name,json.dumps(stats[name],ensure_ascii=False))
    protocol=dict(schema='text_sft_step_matched_v1',products=products,settings=SETTINGS,
        original_freeze=digest_file(src[0]),task=adapter_signature(y.DEFAULT_TASK_ADAPTER),
        evidence_conversion=stats,original_eval_inputs=sig['inputs'],arms=list(ARMS),
        estimand='S31Y graph-trained minus text-trained accuracy at identical matched graph input, pp',
        secondary='Same comparison at text, none and shuffled. Interaction = matched difference - text difference.',
        development_use='diagnostic only, one fixed epoch; Task-LoRA previously saw development QA',
        source={Path(p).name:digest_file(p) for p in [HERE,cx.__file__,b.__file__,y.__file__,
                y.s16.__file__,y.s25.__file__,y.s31l.__file__,b.S20_PATH,b.S02_PATH]})
    freeze(DATA/'control.json',protocol)
    for name,rows in splits.items():
        f=Path(products[name]['path']);save_rows(f,rows)
        require(digest_file(f)==products[name]['sha256'],'写入失败 '+str(f))
    say('PREPARE PASS | 2887 train / 312 dev | 1 epoch / 181 updates | 874 x 4')
    say('仅加载分词器，未加载模型权重或读取测试答案。训练和评测输出',OUT,EV)

def control():
    p=read(DATA/'control.json')
    require(p['source'][HERE.name]==digest_file(HERE),'脚本版本变化，请使用同一版本')
    return p

def run_dir(attempt,smoke):
    return OUT/'runs'/('run_%03d'%attempt)/('adapter_smoke' if smoke else 'adapter')

def validate_training(folder,smoke):
    summary=read(folder/'summary.json');p=read(folder/'protocol.json')
    n,dev,steps=(5,1,1) if smoke else (2887,312,181)
    require(summary['status']=='PASS' and summary['mode']==('smoke' if smoke else 'formal') and
        summary['epochs']==1 and summary['training_presentations']==n and summary['optimizer_steps']==steps and
        math.isfinite(summary['mean_training_loss']),'训练状态异常')
    expected=dict(SETTINGS,train_samples=n,development_samples=dev,expected_optimizer_steps_total=steps)
    require(all(p.get(k)==v for k,v in expected.items()),'原训练与文本训练参数不匹配')
    require(p['input_hashes']['s24_protocol']==digest_file(DATA/'control.json'),'训练数据版本不一致')
    adapter=folder/'best_adapter_epoch_01'
    require(Path(summary['best_adapter']).resolve()==adapter.resolve(),'训练输出路径不符')
    return dict(folder=str(folder),adapter=str(adapter),hashes=adapter_signature(adapter),
                control=digest_file(DATA/'control.json'))

def train(attempt,smoke,free):
    y=y_module();meta=control()
    require(adapter_signature(y.DEFAULT_TASK_ADAPTER)==meta['task'],'Task-LoRA 改变')
    original=y.validate_and_prepare
    def transformed(root):
        src=original(root)
        result=[];paths=[]
        for name,records in zip(('train','development'),src[3:]):
            item=meta['products'][name];f=Path(item['path'])
            require(digest_file(f)==item['sha256'],'文本数据变化')
            text_rows=list(lines(f))
            require(len(text_rows)==len(records),'样本数变化')
            prepared=[]
            for r,t in zip(records,text_rows):
                require(r['sample_id']==t['sample_id'] and t['graph_text']==convert(r['graph_text'])[0],
                        '文本映射不一致 '+r['sample_id'])
                prepared.append(dict(r,graph_text=t['graph_text']))
            result.append(prepared);paths.append(f)
        return (DATA/'control.json',*paths,*result)
    # In-memory substitutions within this short-lived training process.
    y.validate_and_prepare=transformed
    folder=run_dir(attempt,smoke)
    folder.parent.mkdir(parents=True,exist_ok=True)
    original_prompt=y.joint_prompt
    def checked_prompt(sample,graph_text):
        msg=original_prompt(sample,graph_text)
        if sample['graph_text']:
            require(graph_text==sample['graph_text'] and graph_text in msg,
                    '原编码器更改或截断了证据 '+sample['sample_id'])
        return msg
    y.joint_prompt=checked_prompt
    raw_encode=y.s16.encode_training_sample
    token_log=folder.parent/('smoke_tokens.jsonl' if smoke else 'train_tokens.jsonl')
    def measured(processor,sample,*a,**kw):
        res=raw_encode(processor,sample,*a,**kw)
        inputs,has_audio,nt=res
        n=int(inputs['input_ids'].shape[-1])
        require(n>0 and int(nt)>0,'空序列或没有监督 token')
        with token_log.open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(id=sample['sample_id'],kind=sample['sample_kind'],
                     tokens=n,supervised=int(nt),audio=bool(has_audio)))+'\n')
        return res
    y.s16.encode_training_sample=measured
    # S25's generic SFT metadata contains a fixed false flag that is incorrect
    # for mixed training QA. Document actual use in our own protocol.
    raw_atomic=y.s25.atomic_json
    def corrected(path,value):
        if Path(path).name in ('protocol.json','summary.json'):
            value=dict(value,condition='text_sft',benchmark_questions_answers_options_solutions_predictions_used=True,
                benchmark_gt_used=True,benchmark_usage='training QA and diagnostic dev only; no final test labels for training',
                supervision_change='Only graph_text serialization changed; original graph wording kept in prompts.')
        return raw_atomic(path,value)
    y.s25.atomic_json=corrected
    say('Text-SFT','smoke' if smoke else 'formal',folder)
    y.main(argparse.Namespace(task_adapter=y.DEFAULT_TASK_ADAPTER,model_path=y.DEFAULT_MODEL,
           data_root=X,output_dir=run_dir(attempt,False),minimum_free_gib=free,smoke=smoke,preflight_only=False))
    result=validate_training(folder,smoke)
    records=list(lines(token_log))
    require(len(records)==(6 if smoke else 3199),'训练或开发集编码计数不符')
    if not smoke:
        train_rows=[r for r in records if r['kind']!='task_qa_development']
        require(Counter(r['kind'] for r in train_rows)==EXPECTED and len({r['id'] for r in train_rows})==2887,
                '训练覆盖有误')
        save(folder/'token_stats.json',dict(total_training_tokens=sum(r['tokens'] for r in train_rows),
             max_train_sequence=max(r['tokens'] for r in train_rows),
             supervised_tokens=sum(r['supervised'] for r in train_rows),
             evidence=meta['evidence_conversion']))
    freeze(OUT/('smoke_ok.json' if smoke else 'formal_ok.json'),result)
    say('SMOKE PASS' if smoke else 'TRAIN PASS',result['adapter'])

def completed(smoke=False):
    p=OUT/('smoke_ok.json' if smoke else 'formal_ok.json')
    if not p.exists():return None
    r=read(p)
    require(r==validate_training(Path(r['folder']),smoke),'已保存训练结果不匹配')
    return r

def qa_file(sid):return EV/'qa'/(sid+'.json')
def eval_setup():
    result=completed()
    require(result,'请先完成正式训练')
    examples,byid,media,cfg,sig=eval_inputs()
    require(sig['inputs']==control()['original_eval_inputs'],'874 题输入有变化')
    freeze(EV/'eval_protocol.json',dict(control=result['control'],adapter=result['hashes'],
        inputs=sig['inputs'],original=cfg,arms=list(ARMS),new_tokens=32,decode='greedy',
        primary='graph-trained minus text-trained on the same matched graph, in percentage points'))
    return examples,byid,media,cfg,sig,result

def infer():
    examples,byid,media,cfg,sig,result=eval_setup()
    idx={x['sid']:x for x in examples}
    pilot=sig['pilot']
    order=pilot+[sid for sid in idx if sid not in pilot]
    require(len(order)==len(set(order))==874,'题目顺序错误')
    if all(qa_file(s).exists() for s in order):return
    import torch
    from transformers import Qwen2_5OmniProcessor
    from qwen_omni_utils import process_mm_info
    w=cfg['weights'];s20=b.module_at(b.S20_PATH)
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,'需要单张 GPU')
    torch.manual_seed(cfg['seed'])
    proc=Qwen2_5OmniProcessor.from_pretrained(w['base'],local_files_only=True)
    model=b.load_model('thg_matched_graph',w['base'],w['task'],result['adapter'])
    say('当前实际加载的第二阶段适配器为 Text-SFT',result['adapter'])
    for i,sid in enumerate(order,1):
        if not qa_file(sid).exists():
            x=idx[sid];q=byid[sid];m=media[x['video']];mm=None;answers={};lengths={}
            for arm in ARMS:
                g=x['graphs'][arm]
                content=b.chat_media(m,cfg['fps'])+[dict(type='text',text=b.build_user_text(s20,q,g))]
                msg=[dict(role='system',content=[dict(type='text',text=b.SYSTEM_PROMPT)]),
                     dict(role='user',content=content)]
                if mm is None:mm=process_mm_info(msg,use_audio_in_video=False)
                aud,imgs,vid=mm
                prompt=proc.apply_chat_template([msg],tokenize=False,add_generation_prompt=True)
                batch=proc(text=prompt,audio=aud,images=imgs,videos=vid,return_tensors='pt',padding=True,use_audio_in_video=False)
                batch=batch.to('cuda:0').to(model.dtype);lengths[arm]=int(batch.input_ids.shape[1])
                with torch.inference_mode():
                    ids=model.generate(**batch,do_sample=False,max_new_tokens=32,eos_token_id=151645,pad_token_id=151643)
                raw=proc.decode(ids[0,lengths[arm]:],skip_special_tokens=True).strip()
                answers[arm]=dict(raw=raw,prediction=b.extract_single_choice(s20,raw))
                del ids,batch
            save(qa_file(sid),dict(sid=sid,video=q['video'],answers=answers,tokens=lengths))
            if i<=6 or i%10==0 or i==874:say('Text-SFT QA',i,'/ 874',sid,[answers[k]['prediction'] for k in ARMS])
        if i==len(pilot):
            checks=[read(qa_file(s)) for s in pilot]
            require(all(any(row['answers'][k]['prediction'] is not None for row in checks) for k in ARMS),
                    '试跑有条件整组无法解析，请检查生成结果')
            say('6 题评测试跑通过')
    say('QA PASS')

def score():
    examples,byid,media,cfg,sig,result=eval_setup()
    missing=[x['sid'] for x in examples if not qa_file(x['sid']).exists()]
    require(not missing,'尚有 %d 题缺失，不评分'%len(missing))
    s02=b.module_at(b.S02_PATH)
    rows=s02.load_rows(b.FROZEN/'nextqa_test_8564_answers.json')
    gold={str(s02.sample_id(r)):r for r in rows}
    paired=[];invalid=Counter();length_diff=Counter()
    for x in examples:
        sid=x['sid'];new=read(qa_file(sid));old=read(OLD/'qa'/(sid+'.json'))
        require(old['sid']==new['sid']==sid and old['video']==new['video']==x['video'],'配对错误 '+sid)
        gt=s02.normalize_gold(gold[sid]);require(gt is not None,'无标准答案 '+sid)
        item=dict(sid=sid,qtype=x['qtype'],video=x['video'])
        for arm in ARMS:
            length_diff[arm]+=int(old['tokens'][arm]!=new['tokens'][arm])
            for name,answers in [('graph',old['answers']['joint']),('text',new['answers'])]:
                p=answers[arm]['prediction']
                norm=s02.normalize_prediction(p) if p is not None else None
                invalid[name+'_'+arm]+=int(norm is None)
                item[name+'_'+arm]=int(norm is not None and norm==gt)
        paired.append(item)
    def summary(rows):
        n=len(rows)
        if n==0:return None
        counts={s+'_'+k:sum(r[s+'_'+k] for r in rows) for s in ('graph','text') for k in ARMS}
        delta={}
        for k in ARMS:
            changes=[r['graph_'+k]-r['text_'+k] for r in rows]
            delta[k]=dict(pp=round(sum(changes)*100/n,4),graph_only_correct=changes.count(1),
                          text_only_correct=changes.count(-1))
        effect=(counts['graph_matched']-counts['text_matched'])-(counts['graph_text']-counts['text_text'])
        return dict(n=n,correct=counts,accuracy_pct={k:round(v*100/n,4) for k,v in counts.items()},
              graph_minus_text_training=delta,interaction_pp=round(effect*100/n,4))
    types={'Causal':('CH','CW'),'Temporal':('TC','TN','TP'),'Descriptive':('DC','DL','DO')}
    res=dict(overall=summary(paired),videos=len({r['video'] for r in paired}),
        primary='graph_minus_text_training.matched.pp; same matched evidence at test',
        definitions='First label = training format, second = input at inference. Interaction = matched gap minus text gap. Invalid predictions count as wrong.',
        invalid=dict(invalid),different_prompt_lengths=dict(length_diff),
        exploratory={k:summary([r for r in paired if r['qtype'] in g]) for k,g in types.items()},
        disclosure='Previously examined subset, one training seed, matched examples/steps, token totals may differ. No confidence intervals.')
    save(EV/'summary.json',res)
    say(json.dumps(res['overall'],indent=2));say('无法解析',dict(invalid),'输入长度不一致',dict(length_diff))
    if sum(length_diff.values()):say('警告：存在输入长度变化，请先检查再解释差值')
    say('SCORE PASS',EV/'summary.json')

def wait_gpu(gpu,gib):
    last=None
    while True:
        line=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid,memory.free,memory.total',
             '--format=csv,noheader,nounits'],text=True).strip()
        uid,free,total=[v.strip() for v in line.split(',')]
        require(int(total)>=gib*1024+512,'该设备总显存不足')
        if int(free)>=gib*1024+512:
            say('使用 GPU',gpu,'空闲 MiB',free);return uid
        if last is None or time.time()-last>=300:
            say('等待 GPU',gpu,'空闲 MiB',free,'要求',int(gib*1024)+512);last=time.time()
        time.sleep(45)

def child(phase,gpu=None,attempt=0,gib=35):
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=gpu or '',
             PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    subprocess.run([sys.executable,'-B','-u',str(HERE),'--inner',phase,'--attempt',str(attempt),
        '--min-free-gib',str(gib)],cwd=ROOT,env=env,check=True)

def work(a):
    if a.score:return child('score')
    child('prepare')
    if a.prepare:return
    for smoke in (True,False):
        if not completed(smoke):
            attempt=1
            while run_dir(attempt,smoke).parent.exists():attempt+=1
            gpu=wait_gpu(a.gpu,a.min_free_gib)
            say('启动独立训练进程',run_dir(attempt,smoke))
            child('smoke' if smoke else 'train',gpu,attempt,a.min_free_gib)
            require(completed(smoke),'训练未完整保存')
        else:say('已完成，跳过','试跑' if smoke else '正式训练')
        if smoke and a.smoke:return
    if a.train_only:return
    examples,*_=eval_inputs()
    if any(not qa_file(x['sid']).is_file() for x in examples):
        child('infer',wait_gpu(a.gpu,29))
    child('score')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    for name in ('prepare','smoke','train-only','run','score'):
        mode.add_argument('--'+name,action='store_true')
    mode.add_argument('--inner',choices=['prepare','smoke','train','infer','score'],help=argparse.SUPPRESS)
    p.add_argument('--attempt',type=int,default=0,help=argparse.SUPPRESS)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--min-free-gib',type=float,default=35.)
    p.add_argument('--foreground',action='store_true')
    a=p.parse_args()
    require(a.gpu>=0 and 31<=a.min_free_gib<=44,'GPU 编号或显存阈值无效')
    if a.inner:
        if a.inner=='prepare':prepare()
        elif a.inner in ('smoke','train'):train(a.attempt,a.inner=='smoke',a.min_free_gib)
        elif a.inner=='infer':infer()
        else:score()
        return
    OUT.mkdir(parents=True,exist_ok=True);log=OUT/'run.log'
    if not (a.prepare or a.score or a.foreground):
        require(shutil.which('tmux'),'未安装 tmux，可在现有终端用 --foreground')
        if subprocess.run(['tmux','has-session','-t','='+SESSION],capture_output=True).returncode==0:
            say('已有任务在运行',SESSION,log);return
        cmd=shlex.join([sys.executable,'-B','-u',str(HERE),*sys.argv[1:],'--foreground'])
        env=''.join('export '+key+'='+shlex.quote(os.environ[key])+'; ' for key in
                   ('PATH','CONDA_PREFIX','LD_LIBRARY_PATH') if key in os.environ)
        log.touch(exist_ok=True)
        run=env+cmd+' 2>&1 | tee -a '+shlex.quote(str(log))
        subprocess.run(['tmux','new-session','-d','-s',SESSION,'-c',str(ROOT),
            'bash -o pipefail -c '+shlex.quote(run)],check=True)
        say('已提交 tmux',SESSION,log);return
    with (OUT/'run.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:work(a)
        except Exception as exc:
            say('已停止，保留已有文件。',exc);raise

if __name__=='__main__':main()
