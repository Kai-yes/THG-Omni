#!/usr/bin/env python3
"""Paired THG-Omni test-time filter sensitivity on NExT-QA.
Run --prepare, --verify-smoke, --verify, --qa-smoke, --qa, --score.
All outputs under outputs/nextqa/thg_filter_pair_v1. No downloads.
Reuse S31G statements, system prompt and verdict validation, S06 graph input,
S15 graph control prompt / S20 option parser, S31Y adapter order and S02 scoring.
A separate diagnostic, not a rerun of the paper's main experiment.
"""
import thg_paths as _thg

import argparse, hashlib, importlib.util, importlib.metadata, json, os, random, re, sys
from collections import defaultdict, Counter
from pathlib import Path
for var in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE'):
    os.environ[var]='1'
R=Path.cwd()
N=R/'outputs/nextqa'
S04=N/'s04_positive_annotation_test_1000'
S20_PATH=R/'scripts/intentbench/S20_run_intentbench_matched_inference.py'
S02_PATH=R/'scripts/nextqa/S02_score_nextqa.py'
FROZEN=N/'s00_frozen_manifest'
TRAIN=R/'outputs/training/s31y_task_initialized_joint_graph_lora_v1'
OUT=N/'thg_filter_pair_v1'
SEED=20261222
HEADER='Predicted human-centric graph evidence:'
EMPTY='No positive semantic claim was retained.'
ARMS=['unfiltered','filtered','random']
FIELDS = ("visible_attributes", "emotion_segments", "action_segments", "interactions", "intent_hypotheses")
VERDICTS = {"supported", "unsupported", "uncertain"}

SYSTEM = """You are an independent multimodal evidence verifier. Use the complete video, its audio when available, and the labelled contact sheet. Judge every statement independently. Return supported only when visible or audible evidence directly supports the complete statement, including the referenced person, time interval, attribute/action/emotion/interaction/intent, and interaction arguments. Return unsupported when evidence contradicts it. Return uncertain when evidence is insufficient or ambiguous. Do not infer identity, emotion, interaction, or intent from proximity alone. Do not answer any benchmark question. Return exactly one JSON object inside <answer> tags."""

def load_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)

def extract_json(text):
    text = str(text or "").strip()
    tags = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.I | re.S)
    candidates = list(reversed(tags)) + [text]
    for candidate in candidates:
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate.strip(), flags=re.I)
        try:
            value = json.loads(candidate)
            if isinstance(value, dict): return value
        except Exception: pass
        start = candidate.find("{")
        if start < 0: continue
        depth = 0; quoted = False; escaped = False
        for i in range(start, len(candidate)):
            c = candidate[i]
            if quoted:
                if escaped: escaped = False
                elif c == "\\": escaped = True
                elif c == '"': quoted = False
            elif c == '"': quoted = True
            elif c == "{": depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(candidate[start:i+1])
                        if isinstance(value, dict): return value
                    except Exception: break
    return None
def ratio(x):
    try: return max(0.0, min(1.0, float(x)))
    except Exception: return None

def statement(kind, item):
    desc = str(item.get("free_description") or item.get("core_label") or "").strip()
    start, end = ratio(item.get("start_ratio")), ratio(item.get("end_ratio"))
    span = ""
    if start is not None and end is not None: span = f" during normalized time {start:.3f} to {end:.3f}"
    if kind == "visible_attributes": return f"The visible attribute of {item.get('node_id')} is: {desc}{span}."
    if kind == "emotion_segments": return f"The emotion of {item.get('node_id')}{span} is: {desc}."
    if kind == "action_segments": return f"The action of {item.get('node_id')}{span} is: {desc}."
    if kind == "interactions": return f"{item.get('subject_node_id')} interacts with {item.get('object_node_id')}{span} as follows: {desc}."
    return f"The observable intent of {item.get('node_id')}{span} is: {desc}."

def validate(value, codes):
    errors = []
    if not isinstance(value, dict): return ["root_not_object"], []
    judgments = value.get("judgments")
    if not isinstance(judgments, list): return ["judgments_not_list"], []
    normalized = []; seen = set()
    for i, item in enumerate(judgments):
        if not isinstance(item, dict): errors.append(f"judgment_{i}_not_object"); continue
        code = str(item.get("id", "")).strip().upper(); verdict = str(item.get("verdict", "")).strip().lower()
        reason = str(item.get("reason", "")).strip()
        if code not in codes: errors.append(f"judgment_{i}_unknown_id")
        if code in seen: errors.append(f"judgment_{i}_duplicate_id")
        if verdict not in VERDICTS: errors.append(f"judgment_{i}_invalid_verdict")
        seen.add(code); normalized.append({"id": code, "verdict": verdict, "reason": reason})
    if seen != set(codes): errors.append("judgment_id_set_mismatch")
    return sorted(set(errors)), normalized

def messages(unit, use_audio):
    lines = []
    for i, claim in enumerate(unit["claims"], 1): lines.append(f"C{i:02d}: {claim['statement']}")
    codes = [f"C{i:02d}" for i in range(1, len(lines)+1)]
    request = "Judge these statements:\n" + "\n".join(lines) + "\nReturn: <answer>{\"judgments\":[{\"id\":\"C01\",\"verdict\":\"supported|unsupported|uncertain\",\"reason\":\"brief evidence reason\"}]}</answer>. Include every ID exactly once."
    content = [{"type":"video", "video":unit["video_path"]}, {"type":"image", "image":unit["contact_sheet_path"]}, {"type":"text", "text":request}]
    return [{"role":"system", "content":SYSTEM}, {"role":"user", "content":content}], codes

FIELD_TO_TYPE = {
    "visible_attributes": "visible_attribute",
    "emotion_segments": "emotion_segment",
    "action_segments": "action_segment",
    "interactions": "interaction",
    "intent_hypotheses": "intent_hypothesis",
}
KINDS={v:k for k,v in FIELD_TO_TYPE.items()}
SYSTEM_PROMPT = """
You are a video understanding assistant.

Analyze the provided video, available audio, question and options carefully.
If auxiliary structured visual evidence is supplied, treat it as uncertain
supporting evidence. Prefer original video and audio when evidence conflicts.

Select exactly one correct option.
Return only one option letter from A to E.
Do not provide explanations.
""".strip()

def build_user_text(s20, sample, graph_text):
    return (
        "Question:\n"
        + sample["question"]
        + "\n\nOptions:\n"
        + s20.format_options(sample["options"])
        + ("\n\n" + graph_text if graph_text else "")
        + "\n\nSelect exactly one correct option. "
        + "Return only one option letter from A to E. "
        + "Do not provide explanations."
    )


def extract_single_choice(s20, raw_output):
    raw_output = str(raw_output or "").strip()
    if not raw_output:
        return None

    tagged = re.findall(
        r"<answer>\s*(.*?)\s*</answer>",
        raw_output,
        flags=re.I | re.S,
    )
    answer_text = tagged[-1].strip() if tagged else raw_output

    parsed = s20.extract_option_set(answer_text)
    if parsed is not None and len(parsed) == 1:
        return parsed[0]

    first = re.match(
        r"^\s*(?:answer\s*[:\-]?\s*)?([A-E])"
        r"(?:\s*[\.\):\-]|\s*$)",
        answer_text,
        flags=re.I,
    )
    if first:
        return first.group(1).upper()

    return None


def load_model(condition, model_path, task_adapter, joint_adapter):
    import torch
    from peft import PeftModel
    from transformers import (
        Qwen2_5OmniThinkerForConditionalGeneration,
    )

    base = (
        Qwen2_5OmniThinkerForConditionalGeneration
        .from_pretrained(
            str(model_path),
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
            local_files_only=True,
        )
    )

    if condition == "backbone":
        base = base.to("cuda:0").eval()
        print("Model loaded: Qwen2.5-Omni-7B backbone on cuda:0")
        return base

    task_model = PeftModel.from_pretrained(
        base,
        str(task_adapter),
        is_trainable=False,
    )
    merged = task_model.merge_and_unload(safe_merge=True)

    model = PeftModel.from_pretrained(
        merged,
        str(joint_adapter),
        is_trainable=False,
    )
    model = model.to("cuda:0").eval()

    print(
        "Model loaded on cuda:0: base -> merged Task-LoRA "
        "-> S31Y joint adapter"
    )
    return model



def check(cond,msg):
    if not cond: raise ValueError(msg)

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def lock(path,obj):
    if path.exists():
        check(read(path)==obj,'配置已改变，不能混用已有结果。请另指定 --out '+str(OUT)+'_new')
    else: atomic_json(path,obj)

def local(path):
    if not path: return None
    f=Path(path).expanduser()
    if f.exists(): return f.resolve()
    for name in ('outputs','checkpoints','scripts'):
        if name in f.parts:
            new=R.joinpath(*f.parts[f.parts.index(name):])
            if new.exists(): return new.resolve()
    return f.absolute()

def choices(a):
    def inferred(filename,key):
        f=TRAIN/filename
        return read(f).get(key) if f.exists() else None
    models=[base/name for base in (R/'checkpoints',R.parent/'models',R/'models',_thg.MODELS)
            for name in ('HumanOmniV2','HumanOmni-V2','HumanOmni/HumanOmniV2','HumanOmniV2-7B','HumanMLLM/HumanOmniV2')]
    for b in (R/'checkpoints',R.parent/'models',Path.home()/'.cache/huggingface/hub'):
        if b.is_dir():
            for pattern in ('*uman*mn*2*/config.json','*/*uman*mn*2*/config.json','*uman*mn*2*/snapshots/*/config.json'):
                models.extend(f.parent for f in sorted(b.glob(pattern)))
    ver=a.verifier or os.getenv('THG_VERIFIER') or next((p for p in models if (p/'config.json').is_file()),models[0])
    base=a.base or _thg.OMNI
    paths=dict(verifier=ver,base=base,task=a.task or inferred('task_initialization_provenance.json','task_adapter'),
               joint=a.joint or inferred('summary.json','best_adapter'))
    return {k:str(local(v)) if v else '' for k,v in paths.items()}

def ready(k,s):
    if not s: return False
    p=Path(s)
    if k in ('task','joint'):
        return (p/'adapter_config.json').is_file() and any((p/('adapter_model.'+ext)).is_file() for ext in ['safetensors','bin'])
    return (p/'config.json').is_file() and any(f.is_file() for patt in ['model*.safetensors','pytorch_model*.bin'] for f in p.glob(patt))

def parse_graph(sid):
    check(re.fullmatch(r'[\w.-]+',sid),sid)
    g=read(N/'s06_predicted_graph_test_8564/graphs'/(sid+'.json'))
    check(str(g.get('sample_id',sid))==sid,'sample ID mismatch '+sid)
    body=g['structured_evidence_text'].strip()
    pre,sep,tail=body.partition('\n'+HEADER)
    check(bool(pre),'empty graph '+sid)
    lines=[] if not sep or tail.strip() in ('',EMPTY) else tail.strip('\n').split('\n')
    if lines: check(body==pre+sep+'\n'+'\n'.join(lines),'unexpected serialization '+sid)
    check(int(g.get('semantic_claim_count',len(lines)))==len(lines),'S06 semantic count mismatch '+sid)
    return body,pre+sep,lines,str(g.get('semantic_annotation_job_id') or '')

def freeze(a):
    path=OUT/'plan.json'
    if path.exists():
        plan=read(path)
        check(a.videos in (None,plan['n_videos']),'已固定样本，改变数量请使用新 --out。')
        return plan
    data=read(FROZEN/'nextqa_test_8564.json')
    if isinstance(data,dict): data=next(data[k] for k in ('samples','rows','items','records') if isinstance(data.get(k),list))
    byvid=defaultdict(list)
    for row in data:
        v=str(row['video_id'])
        check(re.fullmatch(r'[\w.-]+',v) is not None,'invalid video_id')
        byvid[v].append(row)
    n=a.videos if a.videos is not None else 100
    check(0<n<=len(byvid),'视频数超出可用范围')
    chosen=sorted(random.Random(SEED).sample(sorted(byvid),n))
    qs=[]; claims={}; samples=set(); media={}
    for v in chosen:
        for row in sorted(byvid[v],key=lambda r:str(r['sample_id'])):
            sid=str(row['sample_id'])
            check(sid not in samples,'duplicate '+sid); samples.add(sid)
            body,prefix,lines,jid=parse_graph(sid)
            keys=[]
            for line in lines:
                item=json.loads(line); field=KINDS[item['claim_type']]; t=item['temporal_evidence']
                check(jid and isinstance(t,dict) and (t.get('free_description') or t.get('core_label')),'bad claim '+sid)
                key=digest([v,jid,line])
                claims[key]=dict(video=v,job=jid,statement=statement(field,t),line=line)
                keys.append(key)
            media.setdefault(v,str(row.get('video_path') or ''))
            qs.append(dict(sample_id=sid,video=v,question=str(row['question']).strip(),options=[str(x).strip() for x in row['options']],
                           qtype=row['question_type'],body=body,prefix=prefix,keys=keys))
    groups=defaultdict(list)
    for k,c in claims.items(): groups[(c['video'],c['job'])].append(k)
    units=[keys[i:i+2] for keys in groups.values() for i in range(0,len(keys),2)]
    plan=dict(seed=SEED,n_videos=n,media=media,questions=qs,claims=claims,units=units)
    atomic_json(path,plan)
    return plan

def locate(plan,a):
    folder=a.s04 or S04
    manifest=folder/'s04_nextqa_annotation_manifest.jsonl'
    jobs={str(x['annotation_job_id']):x for x in load_jsonl(manifest)} if manifest.exists() else {}
    media={}; sheets={}; lookup=None
    for v,src in plan['media'].items():
        mp=N/'s03_video_2fps_test_1000'/(v+'.mp4')
        if not mp.is_file() and src: mp=local(src)
        wav=N/'s00_audio_cache_16k_mono'/(v+'.wav')
        media[v]=dict(video=str(mp) if mp.is_file() else '',audio=str(wav) if wav.is_file() and wav.stat().st_size>44 else '')
    for c in plan['claims'].values():
        jid=c['job']
        if jid in sheets: continue
        job=jobs.get(jid,{})
        raw=job.get('contact_sheet_path')
        f=local(raw)
        if raw and (not f or not f.is_file()):
            if lookup is None:
                lookup=defaultdict(list)
                for x in folder.rglob('*'):
                    if x.suffix.lower() in ('.jpg','.png','.jpeg','.webp'):lookup[x.name].append(x)
            cand=lookup[Path(raw).name]
            if len(cand)==1: f=cand[0]
        sheets[jid]=str(f) if f and f.is_file() else ''
    return dict(media=media,sheets=sheets)

def info(plan,paths,assets,a):
    print('固定抽样 | 视频',plan['n_videos'],'问题',len(plan['questions']),'无语义行',sum(not q['keys'] for q in plan['questions']))
    print('语义行出现次数',sum(len(q['keys']) for q in plan['questions']),'去重后',len(plan['claims']),'核验批次',len(plan['units']))
    print('缺视频',sum(not x['video'] for x in assets['media'].values()),'无独立音频',sum(not x['audio'] for x in assets['media'].values()),
          '缺标号检查图',sum(not s for s in assets['sheets'].values()),'/',len(assets['sheets']))
    if not all(assets['sheets'].values()):print('检查图清单', (a.s04 or S04)/'s04_nextqa_annotation_manifest.jsonl','缺失示例',[k for k,s in assets['sheets'].items() if not s][:3])
    for k,v in paths.items(): print(k,'OK' if ready(k,v) else '未找到',v or '请传 --'+k)
    if not ready('verifier',paths['verifier']):
        print('未定位 HumanOmniV2。以下为可选的本地目录线索，不自动替换模型。')
        for base in (R/'checkpoints',R.parent/'models',R/'models',_thg.MODELS):
            if base.is_dir():
                hits=[str(f) for patt in ('*','*/*') for f in base.glob(patt) if f.is_dir() and 'omni' in f.name.lower()]
                if hits:print('  ', *sorted(hits)[:10])
    for p in (S20_PATH,S02_PATH): print(p.name,'OK' if p.is_file() else '未找到')
    for pkg in ['torch','transformers','peft','qwen-omni-utils']:
        try:print(pkg,importlib.metadata.version(pkg))
        except importlib.metadata.PackageNotFoundError:print(pkg,'未检测到')
    print('输出目录',OUT)


def module_at(path):
    spec=importlib.util.spec_from_file_location('pair_'+path.stem,path)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return m

def engine(paths,ver):
    import torch
    from transformers import Qwen2_5OmniProcessor,Qwen2_5OmniThinkerForConditionalGeneration
    from qwen_omni_utils import process_mm_info
    check(torch.cuda.is_available(),'未找到可用 CUDA 设备。')
    torch.manual_seed(SEED)
    print('GPU',torch.cuda.get_device_name(0),'空闲 GiB',round(torch.cuda.mem_get_info()[0]/2**30,1))
    path=paths['verifier' if ver else 'base']
    proc=Qwen2_5OmniProcessor.from_pretrained(path,local_files_only=True)
    if ver:
        model=Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            path,torch_dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa',local_files_only=True).eval()
    else: model=load_model('thg_matched_graph',path,paths['task'],paths['joint'])
    def generate(msg,mm=None):
        if mm is None: mm=process_mm_info(msg,use_audio_in_video=False)
        aud,imgs,vid=mm
        prompt=proc.apply_chat_template(msg if ver else [msg],tokenize=False,add_generation_prompt=True)
        batch=proc(text=prompt,audio=aud,images=imgs,videos=vid,return_tensors='pt',padding=True,use_audio_in_video=False)
        batch=batch.to('cuda:0').to(model.dtype)
        kw=dict(max_new_tokens=768,use_audio_in_video=False) if ver else dict(max_new_tokens=32,eos_token_id=151645,pad_token_id=151643)
        with torch.inference_mode(): ids=model.generate(**batch,do_sample=False,**kw)
        return proc.decode(ids[0,batch.input_ids.shape[1]:],skip_special_tokens=True).strip(),mm
    return generate

def chat_media(m,fps):
    content=[dict(type='video',video=m['video'],fps=fps,min_pixels=784,max_pixels=38416)]
    if m['audio']:content.append(dict(type='audio',audio=m['audio']))
    return content

def run_verify(plan,paths,assets,smoke):
    check(ready('verifier',paths['verifier']),'请指定本地 HumanOmniV2 权重目录 --verifier。')
    check(all(assets['sheets'].values()),'检查图不齐，先指定正确的 --s04 目录，不按可用性重抽。')
    lock(OUT/'verify_settings.json',dict(plan=digest(plan),assets=assets,model=paths['verifier'],fps=1.0,chunk=2,format=1))
    gen=None
    def ask(keys):
        first=plan['claims'][keys[0]]
        m=assets['media'][first['video']]
        unit=dict(video_path=m['video'],contact_sheet_path=assets['sheets'][first['job']],
                  claims=[dict(statement=plan['claims'][k]['statement']) for k in keys])
        msg,codes=messages(unit,False)
        msg[1]['content']=chat_media(m,1.0)+msg[1]['content'][1:]
        raw,_=gen(msg)
        errors,items=validate(extract_json(raw),codes)
        if errors:
            atomic_json(OUT/'parse_errors'/(digest([keys,raw])+'.json'),dict(keys=keys,raw=raw,errors=errors))
            if len(keys)>1:
                print('该批解析失败，逐条重试',errors)
                return {k:ask([k])[k] for k in keys}
            raise ValueError('单条核验仍无法解析，未计入判定。见 parse_errors/ '+str(errors))
        bycode={z['id']:z for z in items}
        return {k:dict(verdict=bycode[code]['verdict'],reason=bycode[code]['reason'],raw=raw)
                for k,code in zip(keys,codes)}
    units=plan['units']
    order=sorted(range(len(units)),key=lambda i:-len(units[i])) if smoke else range(len(units))
    for i in order:
        keys=units[i]; f=OUT/'verdicts'/(digest(keys)+'.json')
        if f.exists(): continue
        if gen is None:gen=engine(paths,True)
        print('核验',i+1,'/',len(units),plan['claims'][keys[0]]['video'],flush=True)
        results=ask(keys)
        atomic_json(f,results)
        print(dict(Counter(x['verdict'] for x in results.values())))
        if smoke:
            print('试跑已保存。--verify 会接着运行。');return
    print('核验完成。')
    variants(plan)

def variants(plan):
    labels={}
    for keys in plan['units']:
        f=OUT/'verdicts'/(digest(keys)+'.json')
        check(f.exists(),'尚未完成全部核验，请先运行 --verify。')
        rows=read(f)
        check(set(rows)==set(keys) and all(x['verdict'] in VERDICTS for x in rows.values()),'invalid verdict unit '+str(f))
        labels.update({k:x['verdict'] for k,x in rows.items()})
    check(set(labels)==set(plan['claims']),'核验未覆盖全部声明')
    results={}; retained=total=changed=different=0
    for q in plan['questions']:
        sid=q['sample_id'];keys=q['keys']
        keep=[i for i,k in enumerate(keys) if labels[k]=='supported']
        # Condition on the exact number of lines remaining in each graph.
        rnd=sorted(random.Random(str(SEED)+'/'+sid).sample(range(len(keys)),len(keep)))
        def render(indices):
            if len(indices)==len(keys): return q['body']
            lines=[plan['claims'][keys[i]]['line'] for i in indices]
            return q['prefix']+'\n'+'\n'.join(lines or [EMPTY])
        raw=q['body']; filt=render(keep); ctrl=render(rnd)
        results[sid]=dict(unfiltered=raw,filtered=filt,random=ctrl)
        total+=len(keys);retained+=len(keep);changed+=raw!=filt;different+=filt!=ctrl
    summary=dict(unique_verdicts=dict(Counter(labels.values())),input_lines=total,retained_lines=retained,
                 questions=len(results),changed_questions=changed,filtered_differs_from_random=different,
                 distinct_qa_inputs=sum(len(set(x.values())) for x in results.values()))
    atomic_json(OUT/'filter_counts.json',summary);print('筛选统计',summary)
    if not changed:print('没有输入发生变化，无法检验筛选效果。不启动 QA。')
    return results,summary

def question_path(q):
    return OUT/'qa'/(q['sample_id']+'.json')

def run_qa(plan,paths,assets,smoke):
    graphs,stats=variants(plan)
    if not stats['changed_questions']:return
    cfg=read(OUT/'verify_settings.json')
    check(cfg['assets']['media']==assets['media'],'请使用核验时相同的视频与音频')
    weights={k:paths[k] for k in ('base','task','joint')}
    for k,v in weights.items():check(ready(k,v),'缺少 --'+k+' 权重 '+str(v))
    s20=module_at(S20_PATH)
    lock(OUT/'qa_settings.json',dict(weights=weights,plan=digest(plan),graphs=digest(graphs),fps=0.25,seed=SEED))
    gen=None
    queue=plan['questions']
    if smoke:queue=sorted(queue,key=lambda q:-len(set(graphs[q['sample_id']].values())))
    for i,q in enumerate(queue,1):
        f=question_path(q)
        if f.exists():continue
        sid=q['sample_id']; m=assets['media'][q['video']]
        if gen is None:gen=engine(paths,False)
        cache={};answers={};mm=None
        for arm in ARMS:
            body=graphs[sid][arm]
            if body not in cache:
                graph='Auxiliary structured visual evidence:\n'+body
                content=chat_media(m,0.25)+[dict(type='text',text=build_user_text(s20,q,graph))]
                msg=[dict(role='system',content=[dict(type='text',text=SYSTEM_PROMPT)]),
                     dict(role='user',content=content)]
                raw,mm=gen(msg,mm)
                cache[body]=dict(raw=raw,prediction=extract_single_choice(s20,raw))
            answers[arm]=cache[body]
        atomic_json(f,dict(sample_id=sid,video=q['video'],answers=answers))
        print('QA',i,'/',len(queue),sid,{k:v['prediction'] for k,v in answers.items()},flush=True)
        if smoke:
            print('试跑已保存。--qa 会接着运行。');return
    print('全部问答完成。运行 --score 读取答案并评分。')

def paired(rows,left,right):
    by=defaultdict(list); fixes=regress=0
    for row in rows:
        d=int(row[left])-int(row[right]);by[row['video']].append(d)
        fixes+=d>0;regress+=d<0
    blocks=[(sum(x),len(x)) for x in by.values()]
    ci=None
    if len(blocks)>1:
        rng=random.Random(SEED);boot=[]
        for _ in range(5000):
            sample=rng.choices(blocks,k=len(blocks))
            boot.append(100*sum(x[0] for x in sample)/sum(x[1] for x in sample))
        boot.sort(); ci=[round(boot[j],4) for j in (125,4874)]
    return dict(delta_pp=round(100*(fixes-regress)/len(rows),4),fixes=fixes,regressions=regress,
                video_bootstrap95_pp=ci)

def score(plan):
    graphs,counts=variants(plan)
    if not counts['changed_questions']:return
    check(read(OUT/'qa_settings.json')['graphs']==digest(graphs),'QA 条件发生变化')
    questions=plan['questions']
    pending=sum(not question_path(q).exists() for q in questions)
    check(not pending,'仍有 '+str(pending)+' 个问题未完成，不能提前计分。')
    s02=module_at(S02_PATH)
    gold={str(s02.sample_id(r)):r for r in s02.load_rows(FROZEN/'nextqa_test_8564_answers.json')}
    rows=[];invalid=Counter()
    for q in questions:
        sid=q['sample_id'];r=read(question_path(q))
        check(r['sample_id']==sid and set(r['answers'])==set(ARMS),'缺少配对输出 '+sid)
        truth=s02.normalize_gold(gold[sid])
        check(truth is not None,'missing answer '+sid)
        x=dict(video=q['video'],sample_id=sid,changed=graphs[sid]['filtered']!=graphs[sid]['unfiltered'])
        for arm in ARMS:
            pred=s02.normalize_prediction(r['answers'][arm]['prediction'])
            invalid[arm]+=pred is None
            x[arm]=pred is not None and pred==truth
        rows.append(x)
    def metrics(rs):
        return dict(questions=len(rs),videos=len({r['video'] for r in rs}),
                    accuracy_pct={arm:round(100*sum(x[arm] for x in rs)/len(rs),4) for arm in ARMS},
                    filtered_minus_unfiltered=paired(rs,'filtered','unfiltered'),
                    filtered_minus_random=paired(rs,'filtered','random'),
                    random_minus_unfiltered=paired(rs,'random','unfiltered'))
    summary=dict(filter_counts=counts,invalid_counted_wrong=dict(invalid),
                 primary_all=metrics(rows),secondary_changed_only=metrics([x for x in rows if x['changed']]),
                 bootstrap='5000 video clusters draws, paired, question-weighted',random_seed=SEED)
    atomic_json(OUT/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2));print(OUT/'summary.json')

def main():
    global OUT
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    for flag in ('prepare','verify-smoke','verify','qa-smoke','qa','score'):g.add_argument('--'+flag,action='store_true')
    for key in ('base','task','joint','verifier','s04','out'):p.add_argument('--'+key,type=Path)
    p.add_argument('--videos',type=int,help='首次固定抽样视频数，默认 100')
    a=p.parse_args()
    if a.out:OUT=a.out.resolve()
    check((FROZEN/'nextqa_test_8564.json').is_file() or (OUT/'plan.json').is_file(),'请在 THG-Omni 项目根目录运行。未找到 '+str(FROZEN/'nextqa_test_8564.json'))
    if not a.prepare:check((OUT/'plan.json').is_file(),'先执行 --prepare')
    plan=freeze(a)
    if a.score:return score(plan)
    paths=choices(a);assets=locate(plan,a)
    if a.prepare:
        info(plan,paths,assets,a)
        print('CPU 准备结束，未加载模型，未读取测试答案。');return
    check(all(x['video'] for x in assets['media'].values()),'视频不全，请补齐缓存。')
    if a.verify or a.verify_smoke:run_verify(plan,paths,assets,a.verify_smoke)
    else:run_qa(plan,paths,assets,a.qa_smoke)

if __name__=='__main__':main()
