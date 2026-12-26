"""Paired NExT-QA time-example probe. Run from THG-Omni.
python thg_time_probe.py
CUDA_VISIBLE_DEVICES=... python -u thg_time_probe.py --model /local/... --run
python thg_time_probe.py --score
No downloads, no edits to the frozen study. Test with one visible GPU.
"""
import argparse, copy, csv, hashlib, json, os, re, statistics
from pathlib import Path
from collections import Counter
import importlib.metadata, subprocess
ROOT = Path.cwd()
N = ROOT/'outputs/nextqa'
D = N/'s17_traceability_review_v1/audit'
R = N/'human_traceability_review_50_v1/review_50.csv'
OUT = N/'temporal_prompt_probe_v1'
SEED = 'thg_human_review_50_v1'
BOTH = {'05207_claim_002','07537_claim_004','04699_claim_005','02723_claim_000'}
EX = {'A':[0.0,0.2], 'B':[0.6,0.8], 'C':None}
SYS = ('You localize a frozen claim in a silent video. Use only visible evidence. '
       'Video progress ranges from 0.0 at the beginning to 1.0 at the end. '
       'Return exactly one JSON object without markdown.')
TASK = ('Estimate the shortest continuous interval that covers the clearest occurrence of the claim. '
        'Use the actual video, not example values. Use numeric start_ratio, end_ratio and '
        'evidence_ratios (one to three numeric positions). If not visually localizable, '
        'return {"status":"uncertain"}.')
def require(ok, msg):
    if not ok: raise SystemExit(str(msg))
def digest(b): return hashlib.sha256(b).hexdigest()
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def encode(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)
def save(p,x):
    payload=encode(x)+'\n'
    if p.exists():
        require(p.read_text()==payload, f'Existing file differs: {p}. Keep runs separate.')
        return
    tmp=p.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(payload, encoding='utf-8')
    try: os.link(tmp,p)
    finally: tmp.unlink(missing_ok=True)
def inputs(d,r):
    u=load(d/'predicted_claims.json')
    require(len(u)==134 and len({z['unit_id'] for z in u})==134,'Expected 134 unique claims')
    select={}
    for typ in sorted({z['claim']['claim_type'] for z in u}):
        block=[z for z in u if z['claim']['claim_type']==typ]
        for z in sorted(block,key=lambda q:digest((SEED+q['unit_id']).encode()))[:10]:
            select[z['unit_id']]=z
    with r.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    require(len(rows)==len(select)==50 and {x['unit_id'] for x in rows}==set(select),'Review subset mismatch')
    packets={}; videos={}
    for x in rows:
        uid=x['unit_id']; z=select[uid]; claim=z['claim']; te=claim['temporal_evidence']
        require(x['sample_id']==z['sample_id'] and x['description'].strip()==te['free_description'].strip()
                and x['claim_type']==claim['claim_type'],uid)
        people=[{k:y.get(k) for k in ('role','semantic_id','source_visual_description')}
                for y in json.loads(x['participant_context'])]
        require({y['role']:y['semantic_id'] for y in people}==
                {k:te[k] for k in ('node_id','subject_node_id','object_node_id') if k in te},uid)
        val={'claim_type':claim['claim_type'],'claim':te['free_description'],'participants':people}
        packets[uid]=val
        v=str(z['video_id']); require(v.isdigit(),v)
        videos[uid]=N/'s03_video_2fps_test_1000'/(v+'.mp4')
    require(len(set(videos.values()))==32,'Expected 32 videos')
    return packets,videos,select,rows
def prompt(data,g):
    p={'task':TASK,'input':data}
    if EX[g]:
        a,b=EX[g]
        p['format_example']=dict(start_ratio=a,end_ratio=b,evidence_ratios=[a])
    return encode(p)
def reference(x,dur):
    if x['human_content_support'].strip()!='supported': return []
    s=x['human_time_status'].strip()
    if s=='localizable':
        parts=[(float(x['human_start_seconds']),float(x['human_end_seconds']))]
    elif s=='multiple_intervals':
        parts=[(float(t['start_seconds']),float(t['end_seconds'])) for t in json.loads(x['human_time_segments'])]
        require(parts and all(0<=l<h<=dur+1e-6 for l,h in parts),x['unit_id'])
        if x['unit_id'].removeprefix('NExTQA_test_') in BOTH:
            parts=[(max(l for l,h in parts),min(h for l,h in parts))]
    elif s=='partially_localizable':return []
    else: raise ValueError((x['unit_id'],s))
    merged=[]
    for l,h in sorted(parts):
        require(0<=l<h<=dur+1e-6,x['unit_id'])
        if merged and l<=merged[-1][1]: merged[-1][1]=max(h,merged[-1][1])
        else: merged.append([l,h])
    return [(l/dur,h/dur) for l,h in merged]
def iou(p,gold):
    l,h=p
    inter=sum(max(0,min(h,b)-max(l,a)) for a,b in gold)
    return inter/(h-l+sum(b-a for a,b in gold)-inter)
def describe(vals):
    return {'n':len(vals),'mean':round(statistics.mean(vals),6) if vals else None,
            'median':round(statistics.median(vals),6) if vals else None,'zeros':vals.count(0)}
def parse(raw):
    try:
        s=re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$','',raw.strip(),flags=re.I)
        obj=json.loads(s)
        if not isinstance(obj,dict):return 'invalid',None
        if obj.get('status')=='uncertain':return 'uncertain',None
        a,b=obj['start_ratio'],obj['end_ratio']
        if type(a) in (float,int) and type(b) in (float,int) and 0<=a<b<=1:
            return 'valid',[a,b]
    except (ValueError,TypeError,KeyError): pass
    return 'invalid',None
def compare(outputs,gold):
    valid={g:{u:v[1] for u,v in m.items() if v[0]=='valid'} for g,m in outputs.items()}
    ab=sorted(set(valid['A']) & set(valid['B']))
    common=sorted(set(gold).intersection(*[set(t) for t in valid.values()]))
    result={}
    for g,pr in valid.items():
        result[g]=dict(status=dict(Counter(v[0] for v in outputs[g].values())),
           mean_width=round(statistics.mean(h-l for l,h in pr.values()),6) if pr else None,
           exact_early=sum(v==EX['A'] for v in pr.values()),exact_late=sum(v==EX['B'] for v in pr.values()),
           valid_timed=describe([iou(pr[u],gold[u]) for u in gold if u in pr]),
           paired_timed=describe([iou(pr[u],gold[u]) for u in common]),
           mean_iou_all_43_failures_zero=round(sum(iou(pr[u],gold[u]) for u in gold if u in pr)/len(gold),6))
    shifts=[round((sum(valid['B'][u])-sum(valid['A'][u]))/2,10) for u in ab]
    result['B_minus_A']={'paired_valid':len(ab),'mean_midpoint_shift':statistics.mean(shifts) if shifts else None,
       'shift_later':sum(x>0 for x in shifts),'same_midpoint':shifts.count(0),
       'shift_earlier':sum(x<0 for x in shifts),'exact_early_to_late':sum(valid['A'][u]==EX['A'] and valid['B'][u]==EX['B'] for u in ab)}
    return result
def video_info(path):
    import cv2
    require(not path.is_symlink() and path.is_file(),f'Missing local video: {path}')
    c=cv2.VideoCapture(str(path))
    try:
        fps=c.get(cv2.CAP_PROP_FPS); n=c.get(cv2.CAP_PROP_FRAME_COUNT)
        require(c.read()[0] and n>0 and abs(fps-2)<1e-5, f'Bad video: {path}')
        return n/fps
    finally: c.release()
def run(model,packets,videos,paths):
    require(not str(model.absolute()).startswith('/share/'),'Use a local checkpoint')
    cfg=load(model/'config.json')
    require(cfg.get('model_type')=='qwen3_vl' and cfg.get('text_config',{}).get('hidden_size')==4096,
            'Expected Qwen3-VL-8B-Instruct. Check model type and size.')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    import torch, transformers, qwen_vl_utils
    from transformers import Qwen3VLForConditionalGeneration,Qwen3VLProcessor
    require(torch.cuda.device_count()==1,'Set CUDA_VISIBLE_DEVICES to one available GPU')
    print('GPU:',torch.cuda.get_device_name(0),'free GiB:',round(torch.cuda.mem_get_info()[0]/2**30,1))
    save(OUT/'model.json',dict(model=str(model.absolute()),config_sha=digest(encode(cfg).encode()),
          torch=str(torch.__version__),transformers=transformers.__version__,dtype='bfloat16',attention='sdpa'))
    processor=Qwen3VLProcessor.from_pretrained(str(model),local_files_only=True)
    net=Qwen3VLForConditionalGeneration.from_pretrained(str(model),local_files_only=True,
        dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    torch.manual_seed(0)
    order=sorted(packets,key=lambda u:(videos[u].name,u))
    done=sum(p.exists() for p in paths.values())
    last=None
    for j,u in enumerate(order):
        for g in 'D':
            p=paths[u,g]
            if p.exists():continue
            msg=[{'role':'system','content':[{'type':'text','text':SYS}]},
                 {'role':'user','content':[{'type':'video','video':str(videos[u]),'fps':2.0},
                                           {'type':'text','text':bins_prompt(packets[u])}]}]
            if last!=videos[u]:
                _,pairs,kw=qwen_vl_utils.process_vision_info(msg,return_video_kwargs=True,
                                     return_video_metadata=True,image_patch_size=16)
                frames,md=pairs[0]; last=videos[u]
                kw['video_metadata']=[md]
            text=processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
            batch=processor(text=[text],videos=[frames],return_tensors='pt',padding=True,**copy.deepcopy(kw)).to(net.device)
            with torch.inference_mode():
                tokens=net.generate(**batch,do_sample=False,max_new_tokens=144,use_cache=True)
            raw=processor.batch_decode(tokens[:,batch.input_ids.shape[1]:],skip_special_tokens=True,
                        clean_up_tokenization_spaces=False)[0].strip()
            del tokens,batch
            status,_=labels(raw)
            save(p,dict(unit_id=u,arm=g,raw=raw))
            done+=1
            print(f'{done}/50 {u} {g} {status}',flush=True)
            if done==3 and all(labels(load(paths[k,'D'])['raw'])[0]=='invalid' for k in order[:3]):
                raise SystemExit('Pilot returned three invalid JSON outputs. Inspect raw responses before proceeding.')
def bins_main(args,packets,videos,select,gold):
    global OUT
    prev=OUT
    prior=load(prev/'protocol.json')

    require(prior['review_sha']==digest(R.read_bytes()),'CSV changed')
    require(prior['video_sha']=={str(p):digest(p.read_bytes()) for p in set(videos.values())},'Video changed')

    old={g:{u:parse(load(prev/(u+'_'+g+'.json'))['raw']) for u in packets} for g in EX}
    require(compare(old,gold)==load(prev/'summary.json'),'A/B/C mismatch')

    OUT=N/'temporal_bins10_v1'
    folder=OUT/'responses'
    folder.mkdir(exist_ok=True,parents=True)

    save(OUT/'bins_protocol.json',dict(
        system=SYS,
        fps=2,
        source=digest(Path(__file__).read_bytes()),
        prior=digest((prev/'protocol.json').read_bytes()),
        requests={u:bins_prompt(v) for u,v in packets.items()}
    ))

    paths={(u,'D'):folder/(u+'_D.json') for u in packets}
    left=sum(not p.exists() for p in paths.values())

    print('PREPARE PASS. Remaining:',left,'/ 50')

    if not args.run and not args.score:
        return

    if left and args.run:
        run(args.model,packets,videos,paths)

    require(all(p.is_file() for p in paths.values()),'Incomplete')

    import itertools, numpy as np

    pred={u:labels(load(p)['raw']) for (u,g),p in paths.items()}
    rows=[]

    for u,t in sorted(gold.items()):
        idx=pred[u][1]
        h=sum(b-a for a,b in t)

        def score(ids):
            z=sum(max(0,min(b,(i+1)/10)-max(a,i/10)) for i in ids for a,b in t)
            return z/(h+len(ids)/10-z)

        rand=statistics.mean(
            score(c) for c in itertools.combinations(range(10),len(idx))
        )

        rot=statistics.mean(
            score([(i+j)%10 for i in idx]) for j in range(10)
        )

        a,b=select[u]['predicted_interval']
        w=b-a

        null=statistics.mean(
            iou((x,x+w),t)
            for x in ((j+.5)*(1-w)/4096 for j in range(4096))
        )

        c=old['C'][u][1]

        rows.append(dict(
            unit=u,
            video=str(select[u]['video_id']),
            bins=score(idx),
            width=len(idx)/10,
            random_bins=rand,
            rotation=rot,
            S05=iou((a,b),t),
            S05_random=null,
            early=iou((0,.2),t),
            whole=h,
            C=iou(c,t) if c else 0
        ))

    vids,ix=np.unique(
        [r['video'] for r in rows],
        return_inverse=True
    )

    draw=np.random.default_rng(20261212).integers(
        len(vids),size=(5000,len(vids))
    )

    def delta(k,j):
        d=np.array([r[k]-r[j] for r in rows])
        v=np.bincount(ix,weights=d)[draw].sum(1)/np.bincount(ix)[draw].sum(1)
        return [round(float(x),6) for x in (d.mean(),*np.quantile(v,[.025,.975]))]

    out=dict(
        status50=dict(Counter(a for a,b in pred.values())),
        timed=len(rows),
        means={k:round(statistics.mean(r[k] for r in rows),6)
               for k in list(rows[0])[2:]},
        zero_iou=sum(r['bins']==0 for r in rows),
        bins_minus_random=delta('bins','random_bins'),
        bins_minus_rotation=delta('bins','rotation'),
        bins_minus_C=delta('bins','C')
    )

    save(OUT/'per_claim.json',rows)
    save(OUT/'summary.json',out)

    print(json.dumps(out,indent=2))

def bins_prompt(v):
    return encode(dict(
        input=v,
        task="Divide the full video into ten equal chronological sections. For each, judge visible support for this claim with the specified participants. Include all occurrences, exclude gaps. Require joint presence for simultaneous actions. Return only a JSON object with key bins containing exactly ten strings in chronological order: yes for visible support during any part, no for none, uncertain for ambiguous evidence."
    ))

def labels(raw):
    try:
        a=json.loads(raw.strip().removeprefix('```json').strip('` '))['bins']

        if not isinstance(a,list) or len(a)!=10:
            return 'invalid',[]

        a=[x.strip().lower() for x in a]

        if not set(a)<={'yes','no','uncertain'}:
            return 'invalid',[]

        idx=[i for i,x in enumerate(a) if x=='yes']

        return ('positive' if idx else 'uncertain' if 'uncertain' in a else 'negative'),idx

    except (ValueError,TypeError,KeyError,AttributeError):
        return 'invalid',[]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--score',action='store_true')
    ap.add_argument('--model',type=Path,default=ROOT/'checkpoints/Qwen3-VL-8B-Instruct')
    ap.add_argument('--bins',action='store_true')
    args=ap.parse_args()
    packets,videos,select,rows=inputs(D,R)
    prompts={u:{g:prompt(p,g) for g in EX} for u,p in packets.items()}
    require(len(prompts)==50 and all(len(set(x.values()))==3 for x in prompts.values()),'prompt count')
    durations={p:video_info(p) for p in sorted(set(videos.values()))}
    gold={}
    for r in rows:
        uid=r['unit_id']; y=reference(r,durations[videos[uid]])
        if y:gold[uid]=y
    require(len(gold)==43,'Expected 43 timed claims')
    print('32 videos | 50 frozen claims | 43 timed | 50 bin requests')
    base={}
    for name,pair in [('S05',None),('early',EX['A']),('late',EX['B']),('entire',[0,1])]:
        base[name]=describe([iou(pair if pair else select[u]['predicted_interval'],v) for u,v in gold.items()])
    print('Reference checks:',base)
    require(abs(base['S05']['mean']-.202712)<.000002 and base['S05']['zeros']==16,'Check time alignment')
    bins_main(args,packets,videos,select,gold)
if __name__=='__main__':
    import sys, runpy
    if '--bins' in sys.argv:
        main()
    else:
        runpy.run_path(__file__+'.orig',run_name='__main__')
