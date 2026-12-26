#!/usr/bin/env python3
"""THG-Omni | Independent NExT-QA review. Run from THG-Omni.
python -B thg_review150.py                     # prepare once + local server
python -B thg_review150.py --prepare           # freeze selection only
python -B thg_review150.py --export            # CSV + JSON, no GPU
python -B thg_review150.py --predict           # optional, uses adjacent thg_local_seconds.py
python -B thg_review150.py --score             # after all reviews and predictions
This program writes only under outputs/nextqa/human_traceability_review_150_v1.
"""
import os, sys, re, json, csv, math, random, sqlite3, argparse, secrets, io
import subprocess, shutil, tempfile, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from contextlib import closing
from urllib.parse import urlsplit
from collections import Counter, defaultdict
from fractions import Fraction

BASE=Path.cwd()/'outputs/nextqa'
OUT=BASE/'human_traceability_review_150_v1'
FROZEN=OUT/'sample.json'
DB=OUT/'review.sqlite3'
G=BASE/'s06_predicted_graph_test_8564/graphs'
S=BASE/'s03_scene_graph_test_8564/grounding'
OLD=BASE/'s17_traceability_review_v1/audit'
TYPES=['visible_attribute','action_segment','emotion_segment','interaction','intent_hypothesis']
ROLES=['node_id','subject_node_id','object_node_id']
SEED=20261219
QUOTA=30
REVIEWS=['correct','mostly_correct','incorrect','uncertain','unresolved']
JUDGMENTS=['supported','unsupported','uncertain']
def check(ok,why):
    if not ok:raise ValueError(why)

def read(p):
    with p.open(encoding='utf-8-sig') as f:return json.load(f)

def js(o):
    return json.dumps(o,ensure_ascii=False,allow_nan=False,separators=(',',':'))

def atomic(path,content,new=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        f.write(content if isinstance(content,bytes) else (js(content)+'\n').encode())
        f.flush();os.fsync(f.fileno())
    try:
        if new:os.link(tmp,path)
        else:os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)

def uidkey(v):
    v=str(v)
    check(re.fullmatch(r'[A-Za-z0-9_.-]+',v) and v not in ('.','..'),'无法识别的标识符 '+v)
    return v

def video(v):
    return BASE/'s03_video_2fps_test_1000'/(uidkey(v)+'.mp4')

def audio(v):
    return BASE/'s00_audio_cache_16k_mono'/(uidkey(v)+'.wav')

def as_list(data):
    if isinstance(data,list):return data
    for k in ('samples','rows','items','answers','records'):
        if isinstance(data.get(k),list):return data[k]
    raise ValueError('无法读取数据列表')

def parse_graph(sid):
    g=read(G/(uidkey(sid)+'.json'))
    check(str(g.get('sample_id',sid))==sid,'图文件与样本不符 '+sid)
    cs=[json.loads(line) for line in g['structured_evidence_text'].splitlines() if line.strip().startswith('{')]
    return g,cs

def boxes(g):
    task=g.get('grounding_task_id')
    src=S/(uidkey(task)+'.json') if task else None
    gr=read(src) if src and src.is_file() else {}
    tracks=gr.get('tracks') or []
    freq=Counter(str(t.get('track_name')) for t in tracks)
    pts=defaultdict(list)
    valid=set()
    for t in tracks:
        name=str(t.get('track_name') or '')
        if not name:continue
        for pt in t.get('objects') or []:
            try:
                frame=int(pt['frame']);x,y,X,Y=map(float,pt['bbox'])
                if not (0<=frame and X>x and Y>y and all(map(math.isfinite,[x,y,X,Y]))):continue
            except (ValueError,TypeError,KeyError):continue
            pts[str(frame)].append([name,x,y,X,Y])
            if freq[name]==1:valid.add(name)
    meta=gr.get('video_meta') or {}
    return dict(pts),valid,{k:meta.get(k) for k in ('width','height','fps','total_frames')},bool(gr)

def annotations():
    root=BASE/'s05_qwen3vl_annotation_test_1000'
    files=[root/'full_1000/s05_qwen3vl_annotations.json',root/'s05_qwen3vl_annotations.json']
    p=next((f for f in files if f.is_file()),None)
    if not p:
        choices=list(root.glob('*/s05_qwen3vl_annotations.json'))
        if len(choices)==1:p=choices[0]
    check(p,'找不到 S05 人物外观信息，请在有原图缓存的项目目录运行。')
    out={}
    for job in as_list(read(p)):
        people=(job.get('annotation') or {}).get('people',[]) if isinstance(job.get('annotation'),dict) else []
        if isinstance(people,dict):people=[dict(person_id=k,visual_description=v) if isinstance(v,str) else dict(v,person_id=k) for k,v in people.items()]
        persons={}
        for person in people or []:
            if not isinstance(person,dict):continue
            k=next((person.get(s) for s in ('node_id','person_id','id','semantic_id') if person.get(s)),None)
            val=next((person.get(s) for s in ('visual_description','appearance','description','visual_attributes') if person.get(s)),'')
            if k and val:persons[str(k)]=str(val)
        out[str(job['annotation_job_id'])]=persons
    return out

def prepare():
    if FROZEN.exists():return read(FROZEN)
    check(not DB.exists() and not (OUT/'predictions').exists(),'已有标注或预测，缺少 sample.json。请先恢复抽样文件。')
    man=as_list(read(BASE/'s00_frozen_manifest/nextqa_test_8564.json'))
    old=read(OLD/'predicted_claims.json')
    excluded={str(r['video_id']) for r in old}
    if (OLD/'sample_design.json').is_file():
        excluded.update(str(v['video_id']) for v in read(OLD/'sample_design.json').get('videos',[]))
    with (BASE/'human_traceability_review_50_v1/review_50.csv').open(encoding='utf-8-sig',newline='') as f:
        prev={x['sample_id'] for x in csv.DictReader(f)}
    byvid=defaultdict(list);found=set()
    for m in man:
        sid=str(m.get('sample_id',m.get('id',m.get('qid',''))))
        v=str(m['video_id'])
        if sid in prev:excluded.add(v);found.add(sid)
        byvid[v].append(sid)
    check(prev and found==prev,'旧人工样本与当前抽样清单不能完整对应，未抽样。')
    rng=random.Random(SEED)
    pools={k:{} for k in TYPES}
    print('正在从新视频各随机选一个问题视图，读取保留的声明…',flush=True)
    vids=sorted(set(byvid)-excluded)
    for v in vids:
        sid=rng.choice(sorted(byvid[v]))
        g,cs=parse_graph(sid)
        for j,c in enumerate(cs):
            k=c.get('claim_type')
            if k in pools:pools[k].setdefault(v,[]).append((sid,j))
    sizes={k:len(pools[k]) for k in TYPES}
    print('每类候选视频数',sizes)
    # Reproducible bipartite matching. One video per slot, even when pools overlap.
    slots=[k for k in sorted(TYPES,key=sizes.get) for _ in range(QUOTA)]
    options=[sorted(pools[k]) for k in slots]
    for o in options:rng.shuffle(o)
    taken={}
    def match(i,seen):
        for busy in (False,True):
            for v in options[i]:
                if v in seen or (v in taken)!=busy:continue
                seen.add(v)
                if not busy or match(taken[v],seen):
                    taken[v]=i;return True
        return False
    for i,k in enumerate(slots):
        check(match(i,set()),'独立视频无法满足每类 30 条，未降配或重复抽样。候选数 '+str(sizes))
    ann=annotations()
    records=[]
    for v,i in sorted(taken.items()):
        k=slots[i]
        sid,j=rng.choice(pools[k][v])
        g,cs=parse_graph(sid);c=cs[j];te=c['temporal_evidence']
        uid=f'{sid}_claim_{j:03d}'
        caption=te.get('free_description') or te.get('core_label')
        check(caption,'缺少声明文本 '+uid)
        pts,valid,meta,available=boxes(g)
        view={str(z['node_id']) for z in g['scene_graph']['nodes'] if z.get('node_type')=='person'}
        people=ann.get(str(g.get('semantic_annotation_job_id')),{})
        who=[]
        for role in ROLES:
            refs=te.get(role)
            for ref in refs if isinstance(refs,list) else [refs]:
                if ref is None or not str(ref).strip():continue
                name=str(ref).strip()
                route=('question_view' if name in view else 'full_cache_added') if name in valid else 'unresolved'
                who.append(dict(role=role,semantic_id=name,source_visual_description=people.get(name,''),
                    graph_node_id=name if name in valid else None,resolution=route,in_view=name in view))
        try:
            a,b=float(te['start_ratio']),float(te['end_ratio'])
            pred=[a,b] if 0<=a<b<=1 else None
        except (ValueError,KeyError,TypeError):pred=None
        records.append(dict(unit_id=uid,sample_id=sid,video_id=v,claim_type=k,description=caption,
            people=who,boxes=pts,meta=meta,grounding_available=available,predicted_interval=pred))
    rng.shuffle(records)
    check(any(p['source_visual_description'] for r in records for p in r['people']),
          '未读到人物外观，请提供 S05 annotation.people 的字段名。未生成抽样文件。')
    frozen=dict(seed=SEED,quota=QUOTA,excluded_videos=sorted(excluded),candidate_video_counts=sizes,
        policy='One seeded uniform question view per new video. Match unique videos to balanced type slots, scarce types first. Uniform retained claim in assigned type. No QA scores, model intervals, media availability or human outcomes used in selection.',
        binding='Exact unique ID with saved boxes, question view then full cache. No inferred cross-ID aliases. An unresolved reference may have a human candidate.',
        timing='Seconds on 2fps preview. Simultaneous predicates: intersection. Sequential or repeated events: union of visible segments. No bridging gaps. Only fully localizable supported claims enter temporal scoring.',
        records=records)
    atomic(FROZEN,frozen,new=True)
    return frozen

def report(frozen):
    rec=frozen['records']
    print('已锁定',len(rec),'条 /',len({r['video_id'] for r in rec}),'个视频，排除旧视频',len(frozen['excluded_videos']))
    print('各类',dict(Counter(r['claim_type'] for r in rec)))
    print('无视频 / 无独立音频 / 无候选框 / 缺外观引用',
          sum(not video(r['video_id']).is_file() for r in rec),sum(not audio(r['video_id']).is_file() for r in rec),
          sum(not r['boxes'] for r in rec),sum(not p['source_visual_description'] for r in rec for p in r['people']))
    print('仅写入',OUT,flush=True)

def stream_info(v):
    p=video(v)
    check(p.is_file(),'缺少视频 '+str(p))
    probe=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=width,height,avg_frame_rate,nb_frames,duration,codec_name,pix_fmt','-of','json',str(p)],
        capture_output=True,check=True,timeout=45)
    st=json.loads(probe.stdout)['streams'][0]
    fps=float(Fraction(st['avg_frame_rate']))
    check(abs(fps-2)<1e-4,'视频不是 2 FPS '+v)
    frames=int(st['nb_frames']) if str(st.get('nb_frames','')).isdigit() else round(float(st['duration'])*fps)
    check(frames>0,'视频无帧 '+v)
    return st,frames

def get_clip(v):
    target=OUT/'media'/(uidkey(v)+'.mp4')
    if target.is_file():return target
    st,n=stream_info(v)
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.'+secrets.token_hex(6)+'.mp4')
    cmd=['ffmpeg','-v','error','-nostdin','-threads','2','-i',str(video(v))]
    if audio(v).is_file():cmd+=['-i',str(audio(v)),'-map','0:v:0','-map','1:a:0']
    else:cmd+=['-map','0:v:0','-map','0:a:0?']
    if st['codec_name']=='h264' and st.get('pix_fmt')=='yuv420p':cmd+=['-c:v','copy']
    else:cmd+=['-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-c:v','libx264','-threads','2','-preset','veryfast','-crf','15','-pix_fmt','yuv420p']
    cmd+=['-c:a','aac','-b:a','96k','-t',str(n/2),'-movflags','+faststart',str(tmp)]
    try:
        p=subprocess.run(cmd,capture_output=True,timeout=240)
        check(p.returncode==0,'视频转换失败 '+p.stderr.decode(errors='replace')[-500:])
        os.replace(tmp,target)
    finally:tmp.unlink(missing_ok=True)
    return target

def public(r):
    v=r['video_id']
    item={k:r[k] for k in ('unit_id','claim_type','description','people','boxes')}
    st,n=stream_info(v)
    meta=r['meta'];warn=[]
    item.update(duration=n/2,has_wav=audio(v).is_file(),frames=n)
    if not r['grounding_available']:warn.append('未找到轨迹缓存，无法核实人物框。')
    elif not r['boxes']:warn.append('未保存候选框。')
    if (meta.get('fps') and abs(float(meta['fps'])-2)>0.001) or (meta.get('total_frames') and int(meta['total_frames'])!=n):
        warn.append('轨迹帧号与视频不匹配，已隐藏框。')
        item['boxes']={}
    item['width']=float(meta.get('width') or st['width'])
    item['height']=float(meta.get('height') or st['height'])
    if any(not p['source_visual_description'] for p in item['people']):warn.append('部分人物缺少外观描述，无法辨认时请选择不确定。')
    item['warning']=' '.join(warn)
    return item

def initdb():
    with closing(sqlite3.connect(DB)) as c,c:
        c.execute("CREATE TABLE IF NOT EXISTS edits (uid TEXT, rev INTEGER, done INTEGER, payload TEXT, stamp TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(uid,rev))")

def current(c,uid):
    z=c.execute("SELECT rev,done,payload FROM edits WHERE uid=? ORDER BY rev DESC LIMIT 1",(uid,)).fetchone()
    return dict(rev=z[0],done=bool(z[1]),form=json.loads(z[2])) if z else dict(rev=0,done=False,form={})

def snapshot(records):
    with closing(sqlite3.connect(DB)) as c:
        c.execute('BEGIN')
        return {r['unit_id']:current(c,r['unit_id']) for r in records}

def validate(f,r,duration):
    check(isinstance(f,dict),'缺少标注')
    check(f.get('reviewer','').strip(),'请填标注人代号')
    check(f.get('support') in JUDGMENTS,'请选择内容判断')
    check(len(f.get('actors',[]))==len(r['people']),'需要逐人判断')
    for a,p in zip(f['actors'],r['people']):
        check(a.get('visible') in ('yes','no','uncertain'),'请选择人物是否出现')
        check(a.get('binding') in REVIEWS,'请逐一判断人物框')
        if not p['graph_node_id']:check(a['binding']=='unresolved','无稳定关联的引用保留未解析，候选 ID 另填')
        else:check(a['binding']!='unresolved','已有框时请选择正确、错误、大部分正确或不确定')
        if a['binding'] in ('correct','mostly_correct'):check(a['visible']=='yes','确认框正确时，人物须可见')
    if f['support']=='supported':
        check(f.get('time') in ('full','partial','uncertain'),'请选择时间可定位程度')
        if f['time']=='full':check(f.get('spans'),'请至少添加一个支持区间')
    else:check(not f.get('spans'),'其他人物或替代动作时间请填备注，清除支持区间后再提交')
    if f.get('time')=='uncertain' and f['support']=='supported':check(not f.get('spans'),'已有部分区间时请选择部分可定位')
    last=-1
    for x in f.get('spans',[]):
        try:a,b=float(x[0]),float(x[1])
        except (IndexError,ValueError,TypeError):raise ValueError('请填写时间起止值')
        check(0<=a<b<=duration,'需满足 0 ≤ 起点 < 终点 ≤ 视频时长')
        check(a>=last,'请按时间排序并合并重叠区间')
        last=b
    if r['claim_type']=='intent_hypothesis' or f['support']!='supported' or f.get('time')!='full':
        check(f.get('notes','').strip(),'请在备注中填写行为依据或不确定原因')

def save_edit(r,body,duration):
    uid=r['unit_id'];done=body.get('done') is True;f=body['form']
    if done:validate(f,r,duration)
    with closing(sqlite3.connect(DB,timeout=8)) as c,c:
        c.execute('BEGIN IMMEDIATE')
        old=current(c,uid)
        check(body['rev']==old['rev'],'另一页面已更新本条，请先复制未保存内容，再刷新页面。')
        rev=old['rev']+1
        c.execute('INSERT INTO edits(uid,rev,done,payload) VALUES(?,?,?,?)',(uid,rev,int(done),js(f)))
    return dict(rev=rev,done=done)

def intervals(f):
    return [(float(x[0]),float(x[1])) for x in f.get('spans',[])]

def export(records,states):
    rows=[];bindings=Counter();support=Counter();ok=loose=timed=0
    for r in records:
        u=r['unit_id'];e=states[u]
        if not e['done']:continue
        f=e['form'];s=f['support'];support[s]+=1
        people=[dict(p,**a) for p,a in zip(r['people'],f['actors'])]
        b=[p['binding'] for p in people];bindings.update(b)
        if b and s=='supported':
            ok+=int(all(t=='correct' for t in b))
            loose+=int(all(t in ('correct','mostly_correct') for t in b))
        ints=intervals(f)
        if s!='supported':status='uncertain' if s=='uncertain' else 'not_applicable_unsupported'
        elif f['time']=='full':status='localizable' if len(ints)==1 else 'multiple_intervals';timed+=1
        else:status='partially_localizable' if f['time']=='partial' else 'uncertain'
        vals={p['role']:p['binding'] for p in people}
        one=bool(status=='localizable')
        row={k:r[k] for k in ('unit_id','sample_id','video_id','claim_type','description')}
        row.update(participant_context=js(r['people']),human_node_binding=vals.get('node_id',''),
            human_subject_binding=vals.get('subject_node_id',''),human_object_binding=vals.get('object_node_id',''),
            human_content_support=s,human_time_status=status,human_start_seconds=ints[0][0] if one else '',
            human_end_seconds=ints[0][1] if one else '',
            human_time_segments=js([dict(event='claim_evidence',start_seconds=a,end_seconds=b) for a,b in ints]),
            human_participants=js(people),reviewer_id=f['reviewer'],notes=f.get('notes',''),revision=e['rev'])
        rows.append(row)
    buf=io.StringIO(newline='')
    if rows:
        w=csv.DictWriter(buf,fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k:("'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v) for k,v in row.items()})
    summary=dict(submitted=len(rows),total=len(records),support=dict(support),references=sum(bindings.values()),
        bindings=dict(bindings),strict_joint=ok,relaxed_joint=loose,timed=timed)
    return buf.getvalue().encode('utf-8-sig'),dict(summary=summary,submitted=rows,drafts_and_submissions=states)

def predict(records):
    import thg_local_seconds as t
    model=Path.cwd()/'checkpoints/Qwen3-VL-8B-Instruct'
    root=OUT/'predictions';root.mkdir(exist_ok=True)
    t.save(root/'protocol.json',dict(system=t.SYS,question=t.QUESTION,window_frames=2,context=2,model=model.name,
         rule='Longest Yes run, earliest tie. Union as secondary. Other/No/Unsure excluded.'))
    infer=None
    for i,r in enumerate(records):
        u=r['unit_id'];v=r['video_id'];path=root/(u+'.json')
        if path.exists():continue
        if infer is None:infer=t.engine(model)
        packet=dict(type=r['claim_type'],claim=r['description'],people=[
            {k:p[k] for k in ('role','semantic_id','source_visual_description')} for p in r['people']])
        frames=t.load_frames(v)
        decisions=[infer(packet,frames,a,b) for a,b in t.windows(len(frames))]
        check(not all(z['label']=='Other' for z in decisions),'输出无法识别 '+u)
        t.save(path,dict(unit_id=u,video_id=v,frame_count=len(frames),decisions=decisions))
        print(i+1,'/',len(records),'已保存预测',flush=True)
    print('独立集推理完成。')

def score(records,states):
    import thg_local_seconds as t
    check(all(s['done'] for s in states.values()),'请先完成全部人工判断，避免中途查看分数影响标注。')
    parts=[];excluded=Counter()
    for r in records:
        u=r['unit_id'];f=states[u]['form']
        if f['support']!='supported' or f['time']!='full':
            excluded[f['support'] if f['support']!='supported' else f['time']]+=1;continue
        rec=read(OUT/'predictions'/(u+'.json'))
        n=rec['frame_count'];m=[False]*n
        check(len(rec['decisions'])==len(list(t.windows(n))),u)
        for (i,j),z in zip(t.windows(n),rec['decisions']):m[i:j]=[z['label']=='Yes']*(j-i)
        gold=[(a*2/n,b*2/n) for a,b in intervals(f)]
        check(all(0<=a<b<=1 for a,b in gold),'时间轴与视频不符 '+u)
        orig=r['predicted_interval']
        e=t.evaluate(m,gold,orig or (0.,1.))
        if not orig:e.update(original=0.,original_excess=0.,original_null=0.)
        e.update(unit_id=u,video_id=r['video_id'],claim_type=r['claim_type'],original_missing=not bool(orig))
        parts.append(e)
    def stats(data):
        if not data:return {'n':0}
        metrics=['original','single','single_null','multi','multi_rotation','whole','multi_width','single_width']
        return dict(n=len(data),means={k:t.avg(x[k] for x in data) for k in metrics},
            zeros={k:sum(x[k]==0 for x in data) for k in ['original','single','multi']},
            original_missing_counted_zero=sum(x['original_missing'] for x in data))
    report=dict(excluded=dict(excluded),all_timed=stats(parts),
        per_type={k:stats([x for x in parts if x['claim_type']==k]) for k in TYPES},
        paired={a+'_vs_'+b:t.cluster_delta(parts,a,b) for a,b in [('single','original'),('single','single_null'),('multi','original'),('multi','multi_rotation'),('multi','whole')]})
    atomic(OUT/'scored_claims.json',parts);atomic(OUT/'summary.json',report)
    print(js(report))

PAGE=r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>THG · 人工复核</title><style>
*{box-sizing:border-box}body{margin:0;color:#18333d;background:#f2f5f6;font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif}
header,.row,.head,nav,.buttons{display:flex;align-items:center;gap:11px;flex-wrap:wrap}header{background:#122d36;color:white;padding:14px 3%}
header b{font-size:18px}header a{color:#bceadf;text-decoration:none}.push{margin-left:auto}header input{width:110px;background:#28444e;color:white;border:1px solid #49616b}
progress{width:120px;accent-color:#55d6ab}main{max-width:1670px;margin:0 auto;padding:15px 2.4%}
nav{margin-bottom:14px}nav select{max-width:310px}button,select,input,textarea{border:1px solid #ccd7dc;background:white;color:inherit;padding:8px 11px;font:inherit;border-radius:7px}
button,select{cursor:pointer}button:hover{border-color:#0e967d;color:#0d7d6c}button:disabled{opacity:.4;cursor:default}
.primary{color:#fff;background:#00796b;font-weight:600;border-color:#00796b}.primary:hover{color:#fff;background:#086456}
.grid{display:grid;grid-template-columns:minmax(0,1.34fr) minmax(400px,1fr);gap:18px;align-items:start}
section{border:1px solid #dce4e7;border-radius:13px;background:#fff;padding:16px;box-shadow:0 2px 5px #18333d04;margin-bottom:14px}
h3{font-size:15px;margin:0 0 9px}h2{font-size:20px;line-height:1.38;margin:12px 0;overflow-wrap:anywhere}small,.tip{font-size:12.5px;color:#57717a}
.tag{padding:3px 9px;background:#dcf5ee;color:#006f60;border-radius:5px;font-weight:600}
.stage{position:relative;background:#08191f;border-radius:8px;overflow:hidden;line-height:0}
video{width:100%;max-height:51vh;display:block;object-fit:contain}canvas{position:absolute;pointer-events:none;top:0;left:0;width:100%;height:100%}
.row{margin-top:9px;gap:7px}.clock{font:600 15px monospace;color:#00796b}.alert{color:#a34a05;font-weight:600}
.actor{border-top:1px solid #e2e9ec;padding:10px 0 3px}.actor p{font-size:14px;margin:4px 0}.actor input{width:100%}
select{padding:7px}.choices{display:flex;gap:7px}.choices label{flex:1;text-align:center;border-radius:7px;background:#f2f6f7;padding:8px;cursor:pointer;border:1px solid transparent}
.choices label:has(:checked){background:#dff5ee;color:#006450;border-color:#42af98;font-weight:bold}
input[type=radio],input[type=checkbox]{accent-color:#00796b}input[type=number]{width:83px}
textarea{width:100%;resize:vertical}summary{cursor:pointer}#msg{max-width:100%;overflow-wrap:anywhere}#track{max-width:175px}
#history{font-size:13px;color:#14735d}.buttons{margin-top:13px}.buttons button{flex:1}.muted{color:#65818a}
#seek{width:100%;accent-color:#008674;margin:10px 0 0;padding:0}.marks{height:6px;background:#e9eff1;position:relative}.marks i{position:absolute;background:#009a7c;height:100%}
@media(min-width:1000px){.viewer{position:sticky;top:12px}}
@media(max-width:999px){.grid{grid-template-columns:1fr}header{gap:7px}.push{margin-left:0}section{padding:12px}h2{font-size:17px}}
</style></head><body>
<header><b>THG <span style="color:#68dabe">/</span> 人工复核</b> <span id="count"></span><progress id="bar"></progress>
<span class="push"></span><label>标注人 <input id="reviewer" placeholder="填写代号" maxlength="48"></label>
<a href="export.csv" download="review_150.csv">导出 CSV</a><a href="export.json" download="review_150.json">备份 JSON</a></header>
<main><nav><button id="prev">← 上一条</button><select id="list"></select><button id="next">下一条 →</button>
<button id="pending">下一条未完成</button><span class="push" id="history"></span></nav>
<div id="msg" role="alert" class="alert"></div>
<div class="grid"><div class="viewer"><section>
<div class="head"><span class="tag" id="type"></span><small id="uid"></small></div>
<h2 id="claim">载入中…</h2>
<div class="stage"><video id="v" playsinline preload="auto"></video><canvas id="overlay"></canvas></div>
<input type="range" id="seek" min="0" max="1" step="0.01" value="0"><div class="marks" id="marks"></div>
<div class="row"><button id="play">播放</button><button id="back">− 帧</button><button id="forward">+ 帧</button>
<span id="clock" class="clock"></span><select id="speed"><option>0.5×</option><option selected>1×</option><option>1.5×</option><option>2×</option></select><button id="mute">静音</button></div>
<div class="row"><label><input type="checkbox" id="show" checked>显示人物框</label><select id="track"></select><button id="jump">下个有框帧</button><small id="frame"></small></div>
<p class="tip" id="audio"></p><div class="alert" id="warning"></div>
<details class="tip"><summary>操作说明和判断规则</summary>
<p>空格播放或暂停，左右键逐帧，I 标起点，O 标终点，B 切换框。绿色是本条关联，蓝色是候选。框只出现在有保存记录的帧，同一 ID 可能换人。用下拉框单独查看重叠轨迹。</p>
<p>先根据视频和声音判断语义，再独立判断引用。无稳定关联可填写候选 ID。只在部分帧错位可选大部分正确并注明帧号。其他人物做了该动作时，在备注记录，不能将其时间作为目标证据。</p>
<p>意图只判断是否有行为依据。支持且能完整定位时，填所有可见区间。多条件同时发生取共同时间，分步或重复事件保留多段。镜头切走时断开。边界不清可选部分或无法定位。切换前自动保存草稿，只有提交计入完成。重新编辑会将该条退回草稿。</p></details>
</section></div>
<div id="forms"><section><h3>1　人物与轨迹</h3><div id="actors"></div></section>
<section><h3>2　视频是否支持声明？</h3>
<div class="choices" id="support"><label><input type="radio" name="support" value="supported">支持</label><label><input type="radio" name="support" value="unsupported">不支持</label><label><input type="radio" name="support" value="uncertain">不确定</label></div>
<div id="timing" hidden><div class="row"><b>3　支持区间</b><select id="time"><option value="full">完整可定位</option><option value="partial">部分可定位</option><option value="uncertain">无法定位</option></select></div>
<div class="tip">单位为秒。并发条件取交集，重复事件分段填。终点为该段结束时刻。</div>
<div id="spans"></div><div class="row"><button id="add">＋ 区间</button><button id="whole">全片</button><button id="start">标起点 I</button><button id="end">标终点 O</button></div></div>
<div class="row" id="clearrow"><button id="clear">清空时间</button><span class="tip">不支持或不确定时请清空支持区间</span></div>
<p style="margin-bottom:5px"><b>依据与备注</b></p><textarea id="notes" rows="3" placeholder="意图的行为依据、ID 切换帧、其他人物的动作或判断困难原因"></textarea>
<div class="buttons"><button id="draft">存草稿</button><button class="primary" id="submit">提交并继续 ↵</button></div>
<div class="tip">Ctrl + Enter 提交。草稿与历史版本保存在服务器。</div></section></div></div></main>
<script>
(()=>{
'use strict';
const $=id=>document.getElementById(id),v=$('v'),cv=$('overlay'),ctx=cv.getContext('2d');
let items=[],pos=-1,r=null,rev=0,dirty=false,busy=false,timer=null,write=Promise.resolve(),version=0,active=0;
const names={visible_attribute:'人物属性',interaction:'交互',emotion_segment:'情绪',action_segment:'动作',intent_hypothesis:'意图'};
const role={node_id:'人物',subject_node_id:'主体',object_node_id:'客体'};
const warn=x=>$('msg').textContent=x;
function el(parent,tag,txt,cls){let e=document.createElement(tag);if(txt!=null)e.textContent=txt;if(cls)e.className=cls;parent.append(e);return e}
function select(par,options,value){let s=el(par,'select');for(let [k,v] of options)s.add(new Option(v,k));s.value=value||'';return s}
async function api(path,form){
 let res=await fetch(path,form?{method:'POST',headers:{'Content-Type':'application/json','X-THG':'review'},body:JSON.stringify(form)}:{});
 let obj=await res.json();if(!res.ok)throw Error(obj.error||res.status);return obj
}
function refreshQueue(){let n=items.filter(x=>x.done).length;$('count').textContent=n+' / '+items.length+' 已完成';$('bar').max=items.length;$('bar').value=n;
 $('list').replaceChildren();items.forEach((x,i)=>$('list').add(new Option((x.done?'✓ ':x.rev?'◐ ':'○ ')+(i+1)+' · '+names[x.type]+' · '+x.uid.replace('NExTQA_test_',''),i)));$('list').value=pos;
 $('prev').disabled=pos<=0;$('next').disabled=pos>=items.length-1}
function actor(p,a){
 let box=el($('actors'),'div',null,'actor');el(box,'b',role[p.role]+' · '+p.semantic_id);
 let route={question_view:'问题图',full_cache_added:'全缓存',unresolved:'无唯一关联框'};
 el(box,'small','　'+route[p.resolution]);el(box,'p',p.source_visual_description||'无独立外观描述');
 let row=el(box,'div',null,'row'),visible=select(row,[['','是否出现'],['yes','出现'],['no','未出现'],['uncertain','不确定']],a.visible),
 binding=select(row,p.graph_node_id?[['','判断关联框'],['correct','正确'],['mostly_correct','大部分正确'],['incorrect','错误'],['uncertain','不确定']]:[['unresolved','未解析']],p.graph_node_id?a.binding:'unresolved');
 binding.disabled=!p.graph_node_id;
 let candidate=el(el(box,'div',null,'row'),'input');candidate.placeholder='候选 ID 或实际对应 ID（可选）';candidate.value=a.candidate||'';
 box.collect=()=>({visible:visible.value,binding:binding.value,candidate:candidate.value.trim()})
}
function readSpans(){return [...$('spans').children].map(row=>[...row.querySelectorAll('input')].map(x=>x.value))}
function form(){
 return {reviewer:$('reviewer').value.trim(),support:document.querySelector('input[name=support]:checked')?.value||'',
 time:$('time').value,notes:$('notes').value,spans:readSpans(),actors:[...$('actors').querySelectorAll('.actor')].map(x=>x.collect())}
}
function marks(){
 $('marks').replaceChildren();$('clearrow').style.display=$('spans').children.length?'flex':'none';
 for(let [a,b] of readSpans()){if(a!==''&&+b>+a&&+b<=r.duration&&+a>=0){let z=el($('marks'),'i');z.style.left=100*a/r.duration+'%';z.style.width=100*(b-a)/r.duration+'%'}}
}
function addSpan(pair=['','']){
 let row=el($('spans'),'div',null,'row');
 for(let j=0;j<2;j++){if(j)el(row,'span','—');let input=el(row,'input');input.type='number';input.step='0.1';input.min=0;input.max=r.duration;input.placeholder=j?'终点':'起点';input.value=pair[j];input.onfocus=()=>active=[...$('spans').children].indexOf(row)}
 let go=el(row,'button','定位');go.onclick=()=>seek(+row.querySelector('input').value);
 let del=el(row,'button','删除');del.onclick=()=>{row.remove();active=Math.max(0,$('spans').children.length-1);edit()};
 active=$('spans').children.length-1;marks();return row
}
function sync(){ $('timing').hidden=!document.querySelector('input[value=supported]').checked;marks() }
function edit(){
 if(!r||busy)return;version++;dirty=true;warn('');sync();$('history').textContent='待保存…';clearTimeout(timer);timer=setTimeout(()=>persist(false).catch(e=>warn(e.message)),750)
}
function persist(done){
 clearTimeout(timer);
 write=write.catch(()=>{}).then(async()=>{
  if(!r||(!done&&!dirty))return;
  let at=version, x=pos;let data=await api('save/'+x,{rev,done,form:form()});rev=data.rev;Object.assign(items[x],data);
  if(at===version){dirty=false;$('history').textContent=done?'已提交 ✓':'已存草稿';warn('')}
  refreshQueue()
 });return write
}
function lock(flag){busy=flag;$('forms').inert=flag;$('reviewer').disabled=flag;$('list').disabled=flag}
function findNext(){for(let k=1;k<=items.length;k++){let i=(pos+k)%items.length;if(!items[i].done)return i}return -1}
async function openRow(j,submit=false){
 if(busy)return;lock(true);v.pause();warn('');
 try{
  await persist(submit);
  if(submit)j=findNext();
  if(j<0){$('history').textContent='全部完成，可导出 ✓';return}
  let res=await api('row/'+j);
  pos=j;r=res.item;rev=res.state.rev;let f=res.state.form;items[j].done=res.state.done;items[j].rev=rev;
  refreshQueue();$('history').textContent=items[j].done?'已提交 ✓':rev?'已存草稿':'尚未标注';
  $('type').textContent=names[r.claim_type];$('uid').textContent=r.unit_id;$('claim').textContent=r.description;
  $('warning').textContent=r.warning;$('audio').textContent=(r.has_wav?'已合入缓存音频':'无独立音频缓存')+' · 绿色为关联框，蓝色为候选。无保存框不代表人物缺席。';
  $('actors').replaceChildren();r.people.forEach((p,i)=>actor(p,f.actors?.[i]||{}));if(!r.people.length)el($('actors'),'small','此声明无人物引用。');
  $('reviewer').value=f.reviewer||localStorage.getItem('thg150Reviewer')||'';
  document.querySelectorAll('[name=support]').forEach(x=>x.checked=x.value===f.support);
  $('time').value=f.time||'full';$('notes').value=f.notes||'';$('spans').replaceChildren();active=0;(f.spans||[]).forEach(addSpan);sync();
  $('track').replaceChildren(new Option('全部轨迹',''));
  [...new Set(Object.values(r.boxes).flat().map(x=>x[0]))].sort().forEach(z=>$('track').add(new Option(z,z)));
  $('seek').max=r.duration;v.src='clip/'+j;v.load();v.playbackRate=parseFloat($('speed').value);draw();window.scrollTo(0,0);
 }catch(e){warn(e.message);$('list').value=pos;$('msg').scrollIntoView({block:'nearest'})}finally{lock(false)}
}
function frame(){return Math.min(r.frames-1,Math.max(0,Math.floor(v.currentTime*2+0.00001)))}
function draw(){
 if(!r)return;
 let f=frame(),W=v.clientWidth,H=v.clientHeight,sel=$('track').value;
 $('clock').textContent=v.currentTime.toFixed(2)+' / '+r.duration.toFixed(1)+' s';$('seek').value=v.currentTime;
 let pts=(r.boxes[f]||[]).filter(b=>!sel||b[0]===sel);
 $('frame').textContent='帧 '+f+' · '+(pts.length?pts.length+' 框':sel?'此轨迹无框':'无保存框');
 if(cv.width!==W||cv.height!==H){cv.width=W;cv.height=H}
 ctx.clearRect(0,0,W,H);
 if(!$('show').checked||!v.videoWidth||!W)return;
 let fit=Math.min(W/v.videoWidth,H/v.videoHeight),w=v.videoWidth*fit,h=v.videoHeight*fit,dx=(W-w)/2,dy=(H-h)/2;
 let used=[];ctx.font='bold 13px system-ui';ctx.lineWidth=2;
 for(let [id,x,y,X,Y] of pts){
  let color=r.people.some(p=>p.graph_node_id===id)?'#43f590':'#61beff';
  if(Math.max(X,Y)<=1.001){x*=r.width;X*=r.width;y*=r.height;Y*=r.height}
  let l=dx+w*x/r.width,t=dy+h*y/r.height,ww=w*(X-x)/r.width,hh=h*(Y-y)/r.height;
  ctx.strokeStyle=color;ctx.strokeRect(l,t,ww,hh);
  let tw=ctx.measureText(id).width+10,tx=Math.max(0,Math.min(W-tw,l)),ty=Math.max(0,t-21);
  while(ty+40<H&&used.some(([a,b,c])=>Math.abs(ty-b)<20&&tx<a+c&&a<tx+tw))ty+=20;
  used.push([tx,ty,tw]);ctx.fillStyle=color;ctx.fillRect(tx,ty,tw,20);ctx.fillStyle='#0b2731';ctx.fillText(id,tx+5,ty+15)
 }
}
function seek(sec){if(!r||!v.readyState)return;v.pause();v.currentTime=Math.min(r.duration,Math.max(0,sec));draw()}
function stamp(j){
 if(!r||busy||!v.readyState)return;if($('timing').hidden){warn('请先判断内容是否支持。');return}
 let row=$('spans').children[active];if(!row||(!j&&[...row.querySelectorAll('input')].every(x=>x.value!=='')))row=addSpan();
 row.querySelectorAll('input')[j].value=Number(v.currentTime.toFixed(2));edit()
}
$('start').onclick=()=>stamp(0);$('end').onclick=()=>stamp(1);$('add').onclick=()=>{addSpan();edit()};
$('whole').onclick=()=>{if(readSpans().length&&!confirm('将已有区间改为全片？'))return;$('spans').replaceChildren();addSpan([0,r.duration]);edit()};
$('clear').onclick=()=>{$('spans').replaceChildren();edit()};
$('forms').addEventListener('input',edit);$('reviewer').oninput=()=>{localStorage.setItem('thg150Reviewer',$('reviewer').value);edit()};
$('list').onchange=()=>openRow(+$('list').value);$('pending').onclick=()=>openRow(findNext());
$('prev').onclick=()=>openRow(pos-1);$('next').onclick=()=>openRow(pos+1);
$('submit').onclick=()=>openRow(-1,true);$('draft').onclick=()=>persist(false).catch(e=>warn(e.message));
$('play').onclick=()=>{if(v.paused)v.play().catch(e=>warn(e.message));else v.pause()};v.onclick=$('play').onclick;
$('speed').onchange=()=>v.playbackRate=parseFloat($('speed').value);$('seek').oninput=()=>seek(+$('seek').value);
$('back').onclick=()=>seek((frame()-1)/2);$('forward').onclick=()=>seek((frame()+1)/2);
$('mute').onclick=()=>{$('mute').textContent=(v.muted=!v.muted)?'开声音':'静音'};
$('show').onchange=draw;$('track').onchange=draw;
$('jump').onclick=()=>{let a=Object.keys(r.boxes).map(Number).filter(k=>r.boxes[k].some(b=>!$('track').value||b[0]===$('track').value)).sort((a,b)=>a-b);
 if(a.length){$('show').checked=true;seek((a.find(x=>x>frame())??a[0])/2)}else warn('暂无保存框')};
v.onpause=()=>$('play').textContent='播放';v.onplay=()=>$('play').textContent='暂停';v.onloadedmetadata=()=>{v.playbackRate=parseFloat($('speed').value);draw()};
v.onerror=()=>{if(r)warn('视频加载失败，请查看服务器输出。可先跳过此条。')};
v.ontimeupdate=draw;v.onseeked=draw;window.onresize=draw;
window.onkeydown=e=>{
 if(busy||!r)return;
 if(e.ctrlKey&&e.key==='Enter'){e.preventDefault();$('submit').click();return}
 if(e.ctrlKey||e.metaKey||e.altKey||['TEXTAREA','SELECT'].includes(e.target.tagName)||(e.target.tagName==='INPUT'&&['number','text'].includes(e.target.type)))return;
 let id=({' ':'play','arrowleft':'back','arrowright':'forward','i':'start','o':'end','b':'show'})[e.key.toLowerCase()];
 if(id){e.preventDefault();$(id).click()}
};
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=''}};
api('index').then(x=>{items=x;refreshQueue();return openRow(Math.max(0,findNext()))}).catch(e=>warn(e.message));
})();
</script></body></html>'''

def serve(records,port):
    prefix='/'+secrets.token_urlsafe(16)+'/'
    opened={};guard=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def headers_out(self,status,kind,n,extra=None):
            self.send_response(status)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(n))
            self.send_header('Cache-Control','private, no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            for k,v in (extra or {}).items():self.send_header(k,v)
            self.end_headers()
        def send(self,data,status=200,kind='application/json; charset=utf-8'):
            if not isinstance(data,bytes):data=js(data).encode()
            self.headers_out(status,kind,len(data));self.wfile.write(data)
        def media(self,v):
            with guard:path=get_clip(v)
            size=path.stat().st_size;lo=0;hi=size-1
            hdr=self.headers.get('Range')
            extra={'Accept-Ranges':'bytes'}
            if hdr:
                m=re.fullmatch(r'bytes=(\d*)-(\d*)',hdr)
                if not m or (not m[1] and not m[2]):return self.headers_out(416,'video/mp4',0,{'Content-Range':f'bytes */{size}'})
                if m[1]:
                    lo=int(m[1])
                    if m[2]:hi=min(hi,int(m[2]))
                else:lo=max(0,size-int(m[2]))
                if lo>hi:return self.headers_out(416,'video/mp4',0,{'Content-Range':f'bytes */{size}'})
                extra['Content-Range']=f'bytes {lo}-{hi}/{size}'
            self.headers_out(206 if hdr else 200,'video/mp4',hi-lo+1,extra)
            with path.open('rb') as f:
                f.seek(lo);left=hi-lo+1
                while left:
                    buf=f.read(min(262144,left))
                    if not buf:break
                    self.wfile.write(buf);left-=len(buf)
        def dispatch(self):
            path=urlsplit(self.path).path
            if not path.startswith(prefix):return self.send(dict(error='请使用终端打印的完整地址'),404)
            path=path[len(prefix):]
            if self.command=='GET':
                if path=='':return self.send(PAGE.encode(),kind='text/html; charset=utf-8')
                if path=='index':
                    states=snapshot(records)
                    return self.send([dict(uid=r['unit_id'],type=r['claim_type'],rev=states[r['unit_id']]['rev'],done=states[r['unit_id']]['done']) for r in records])
                if path in ('export.csv','export.json'):
                    csvdata,obj=export(records,snapshot(records))
                    if path.endswith('csv'):return self.send(csvdata,kind='text/csv; charset=utf-8')
                    return self.send(obj)
            m=re.fullmatch(r'(row|clip|save)/(\d+)',path)
            if not m or int(m[2])>=len(records):return self.send(dict(error='地址无效'),404)
            i=int(m[2]);r=records[i]
            if self.command=='POST':
                check(m[1]=='save' and self.headers.get('X-THG')=='review','无效请求')
                n=int(self.headers.get('Content-Length','0'))
                check(0<n<256000,'请求大小异常')
                return self.send(save_edit(r,json.loads(self.rfile.read(n)),opened[i]['duration']))
            if m[1]=='clip':return self.media(r['video_id'])
            if m[1]=='row':
                if i not in opened:
                    try:opened[i]=public(r)
                    except (ValueError, OSError, subprocess.SubprocessError) as e:
                        return self.send(dict(error='第 '+str(i+1)+' 条视频无法打开，可从下拉框切换到其他条目。'+str(e)),400)
                with closing(sqlite3.connect(DB)) as c:state=current(c,r['unit_id'])
                return self.send(dict(item=opened[i],state=state))
            self.send(dict(error='请求无效'),404)
        def do_GET(self):
            try:self.dispatch()
            except (BrokenPipeError,ConnectionResetError):pass
            except Exception as e:
                print('提示',str(e),flush=True)
                self.send(dict(error=str(e)),400)
        do_POST=do_GET
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print('VS Code 端口转发',server.server_port,'。在本机使用以下完整网址，重启后网址会改变。',flush=True)
    print(f'http://127.0.0.1:{server.server_port}{prefix}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:print('服务已关闭。已保存的进度下次继续。')
    finally:server.server_close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    for cmd in ['prepare','export','predict','score']:mode.add_argument('--'+cmd,action='store_true')
    p.add_argument('--port',type=int,default=8765)
    args=p.parse_args()
    if not BASE.is_dir():sys.exit('请切换至 THG-Omni 项目根目录')
    os.umask(0o077)
    frozen=prepare();records=frozen['records']
    report(frozen)
    if args.prepare:return
    if args.predict:return predict(records)
    initdb()
    if args.export or args.score:
        states=snapshot(records)
        csvdata,obj=export(records,states)
        atomic(OUT/'review_150.csv',csvdata);atomic(OUT/'review_150.json',obj)
        print(js(obj['summary']))
        if args.score:score(records,states)
        return
    for name in ('ffmpeg','ffprobe'):
        check(shutil.which(name),name+' 不在 PATH 中。请在 sam3 环境下运行。')
    serve(records,args.port)

if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError,ImportError,subprocess.SubprocessError) as e:
        sys.exit('停止运行，保留已有进度。'+str(e))
