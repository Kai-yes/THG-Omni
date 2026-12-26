#!/usr/bin/env python3
"""Run in THG-Omni: python -B thg_table9_recall.py
Post-hoc coverage diagnostic. CPU only. No changes to prior scores, labels or QA.
Reads the same human reference sets as the local/holdout scripts. No per-case
selection of methods, gap filling, tolerance, or changes to annotation policy.
"""
import csv, json, math, sys, statistics, tempfile
from pathlib import Path
sys.dont_write_bytecode = True
N=Path('outputs/nextqa')
A=N/'thg_local_seconds_v1'
B=N/'thg_holdout100_v1'
METHODS=['Graph','All positive windows','Full clip']
TYPES=['visible_attribute','action_segment','emotion_segment','interaction','intent_hypothesis']

def check(ok,msg):
    if not ok: raise ValueError(msg)

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def keyed(items):
    out={x['unit_id']:x for x in items}
    check(len(items)==len(out),'Duplicate unit ID')
    return out

def union(spans):
    out=[]
    for a,b in sorted((float(a),float(b)) for a,b in spans):
        check(0<=a<=b<=1.0000001,'Invalid normalized interval '+str((a,b)))
        b=min(b,1.)
        if a>=b:continue
        if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
        else:out.append([a,b])
    return out

def measure(pred,gold):
    p,g=union(pred),union(gold)
    w=math.fsum(b-a for a,b in p)
    h=math.fsum(b-a for a,b in g)
    check(h>0,'Empty human interval')
    i=math.fsum(max(0,min(b,d)-max(a,c)) for a,b in p for c,d in g)
    return dict(recall=i/h,tiou=i/(w+h-i),share=w,reference_share=h,
                overlap_seconds_fraction=i,zero=int(i==0))

def group(rows):
    return dict(n=len(rows),zero=sum(x['zero'] for x in rows),
                **{k:statistics.fmean(x[k] for x in rows) for k in ('recall','tiou','share','reference_share')})

def process():
    import thg_local_seconds as t
    with (N/'human_traceability_review_50_v1/review_50.csv').open(encoding='utf-8-sig',newline='') as f:
        human=keyed(list(csv.DictReader(f)))
    first=keyed(read(N/'s17_traceability_review_v1/audit/predicted_claims.json'))
    lock=read(B/'submitted100.json')
    second=keyed(lock['records'])
    check(len(human)==50 and len(second)==100 and not set(human)&set(second),'Unexpected review sample')
    ids1={u for u,r in human.items() if r['human_content_support'].strip()=='supported'
          and r['human_time_status'].strip() in ('localizable','multiple_intervals')}
    ids2={u for u in second if lock['states'][u]['form']['support']=='supported'
          and lock['states'][u]['form']['time']=='full'}
    rows=[]
    for roundno,folder,ids,nexpected in [(1,A,ids1,43),(2,B,ids2,98)]:
        saved=keyed(read(folder/'scored_claims.json'))
        check(set(saved)==ids and len(ids)==nexpected,'Unexpected timed IDs in '+str(folder))
        for u in sorted(ids):
            check(Path(u).name==u,u)
            old=saved[u]
            rec=read(folder/('responses' if roundno==1 else 'predictions')/(u+'.json'))
            n=rec['frame_count']
            check(rec['unit_id']==u and str(old['video_id'])==str(rec['video_id']) and n>0,u)
            labels=[d['label'] for d in rec['decisions']]
            check(len(labels)==(n+1)//2 and set(labels)<={'Yes','No','Unsure','Other'},'Bad labels '+u)
            positive=[[2*i/n,min(2*i+2,n)/n] for i,label in enumerate(labels) if label=='Yes']
            if roundno==1:
                gold=t.reference(human[u],n/2)
                orig=first[u]['predicted_interval']
            else:
                gold=[(float(a)*2/n,float(b)*2/n) for a,b in lock['states'][u]['form']['spans']]
                orig=second[u]['predicted_interval']
            check(old['claim_type'] in TYPES,u)
            for method,pred,key in zip(METHODS,[[orig] if orig else [],positive,[[0.,1.]]],['original','multi','whole']):
                result=measure(pred,gold)
                check(math.isclose(result['tiou'],old[key],abs_tol=1e-6),'Cached tIoU mismatch '+u+' '+key)
                rows.append(dict(round=roundno,unit_id=u,video_id=rec['video_id'],claim_type=old['claim_type'],
                                 method=method,**result))
    return rows

def main():
    rows=process()
    stats={}
    for k in (1,2):
        stats[str(k)]={}
        print('第',k,'轮       n    时间召回率   tIoU   视频选取占比   零重叠数')
        for typ in ['Overall']+TYPES:
            sub=[x for x in rows if x['round']==k and (typ=='Overall' or x['claim_type']==typ)]
            if not sub:continue
            d={m:group([x for x in sub if x['method']==m]) for m in METHODS}
            stats[str(k)][typ]=d
            if typ=='Overall':
                for m,x in d.items():
                    print(f"{m:21s} {x['n']:2d}  {x['recall']:7.2%}   {x['tiou']:.4f}   {x['share']:7.2%}     {x['zero']}")
    path=Path(tempfile.mkdtemp(prefix='thg_recall_ix_',dir=N))
    (path/'summary.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    with (path/'claims.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print("Per-claim CSV",path.resolve()/"claims.csv")

if __name__=='__main__':
    try:main()
    except (FileNotFoundError,ModuleNotFoundError,ValueError,KeyError) as e:
        raise SystemExit('评分中止，请在原实验项目根目录检查缓存和依赖：'+str(e))
