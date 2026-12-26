#!/usr/bin/env python3
"""Score the 100 submitted reviews without changing the 150-item review project.
Run from THG-Omni with the previous two .py files beside this one.
--prepare freezes the submitted subset without GPU. --run prepares, predicts
(resumable), and scores. --score uses cached decisions only.
"""
import argparse
import contextlib
import io
import os
import sys
import csv
import json
from collections import Counter

sys.dont_write_bytecode = True
import thg_review150 as review
import thg_local_seconds as local

SOURCE = review.OUT
OUT = review.BASE / 'thg_holdout100_v1'
LOCK = OUT / 'submitted100.json'
PRED = OUT / 'predictions'
check, read, atomic = review.check, review.read, review.atomic

def freeze():
    if LOCK.exists():
        return read(LOCK)
    export_path = SOURCE / 'review_150.json'
    check(export_path.is_file(), '缺少 review_150.json。请先运行 python -B thg_review150.py --export')
    package = read(export_path)
    states = package['drafts_and_submissions']
    selected = {u: s for u,s in states.items() if s.get('done') is True}
    check(len(selected) == 100, f'导出文件中实际提交了 {len(selected)} 条，预期为 100。未自动截取或补样。')
    frozen = read(SOURCE / 'sample.json')
    records,positions = [],[]
    for position, r in enumerate(frozen['records'],1):
        if r['unit_id'] not in selected:
            continue
        review.uidkey(r['unit_id'])
        review.uidkey(r['video_id'])
        records.append({k:r[k] for k in ('unit_id','sample_id','video_id','claim_type',
                                           'description','people','predicted_interval')})
        positions.append(position)
    check(len(records)==100 and set(selected)=={r['unit_id'] for r in records},
          '已提交条目与抽样文件无法按 unit_id 一一匹配。')
    obj = dict(records=records, states=selected, original_positions=positions,
               first_100_in_queue=positions==list(range(1,101)),
               sampled=len(frozen['records']), seed=frozen.get('seed'),
               scope='All submitted records in the round-2 export at freeze time. No development cases.',
               primary='Longest contiguous Yes run. Earliest tie. Empty predictions score zero.',
               secondary='All Yes runs, union IoU. Rotation control, whole-video baseline.',
               eligibility='Supported and fully localizable intervals only. No identity-based exclusions.')
    atomic(LOCK,obj,new=True)
    return obj

def describe(pack):
    rows,states = pack['records'],pack['states']
    csvdata,details = review.export(rows,states)
    summary = details['summary']
    summary.update(videos=len({r['video_id'] for r in rows}), queue_first_100=pack['first_100_in_queue'],
                   sampled=pack['sampled'], time_status=dict(Counter(x['human_time_status'] for x in details['submitted'])))
    by_type = {}
    for typ in review.TYPES:
        group = [r for r in rows if r['claim_type']==typ]
        by_type[typ] = review.export(group,states)[1]['summary']
    counts = {}
    for r in rows:
        f = states[r['unit_id']]['form']
        for p,a in zip(r['people'],f['actors']):
            counts.setdefault(p['resolution'],Counter())[a['binding']]+=1
    atomic(OUT/'submitted100.csv',csvdata)
    atomic(OUT/'human_summary.json',dict(all=summary,per_type=by_type,by_route=counts))
    print('已固定第二轮',len(rows),'条，视频',summary['videos'],'条，可评价时间',summary['timed'],'条')
    print('是否恰为打乱队列的前 100 条',pack['first_100_in_queue'])
    print('类别                         已提交  可计时')
    for k,s in by_type.items():print(f"{k:26} {s['submitted']:5} {s['timed']:7}")
    print('输出目录',OUT,flush=True)

def path_for(r):
    return PRED/(r['unit_id']+'.json')

def compatible(record, obj):
    if obj.get('unit_id')!=record['unit_id'] or str(obj.get('video_id'))!=str(record['video_id']):
        return False
    n=obj.get('frame_count')
    guesses=obj.get('decisions',[])
    return (isinstance(n,int) and n>0 and len(guesses)==(n+1)//2
            and all(d.get('label') in ('Yes','No','Unsure','Other') for d in guesses)
            and any(d.get('label')!='Other' for d in guesses))

def prediction_cache(records):
    # The previous review script may have already cached some of these exact units.
    previous=SOURCE/'predictions'
    protocol=dict(system=local.SYS,question=local.QUESTION,window_frames=2,context=2,
        model='Qwen3-VL-8B-Instruct',
        rule='Longest Yes run, earliest tie. Union as secondary. Other/No/Unsure excluded.')
    PRED.mkdir(parents=True,exist_ok=True)
    local.save(PRED/'protocol.json',protocol)
    old_ok=(previous/'protocol.json').is_file() and read(previous/'protocol.json')==protocol
    imported=0
    for r in records:
        dst=path_for(r)
        if not dst.exists() and old_ok and (previous/dst.name).is_file():
            old=read(previous/dst.name)
            if compatible(r,old):
                local.save(dst,old)
                imported+=1
        if dst.exists():
            check(compatible(r,read(dst)), '已有预测不完整，请单独保留并移出 '+str(dst))
    pending=[r for r in records if not path_for(r).is_file()]
    print(f'复用旧缓存 {imported}，目前完成 {len(records)-len(pending)}/{len(records)}，待推理 {len(pending)}',flush=True)
    return pending

def summarize(records,states):
    # Call the original evaluator for the same definitions and the same bootstrap.
    with contextlib.redirect_stdout(io.StringIO()):
        review.score(records,states)
    summary=read(OUT/'summary.json')
    scored=read(OUT/'scored_claims.json')
    check(len(scored)==sum(s['form']['support']=='supported' and s['form'].get('time')=='full'
                           for s in states.values()),'评分分母错误')
    eligibility={s['unit_id'] for s in scored}
    raw_out=io.StringIO(newline='')
    writer=csv.writer(raw_out)
    writer.writerow(['unit_id','video_id','claim_type','included_in_tiou','single_seconds','multi_seconds',
                     'original_iou','single_iou','multi_iou','same_width_control','rotation_control','whole_video'])
    index={s['unit_id']:s for s in scored}
    for r in records:
        uid=r['unit_id']
        rec=read(path_for(r))
        n=rec['frame_count']
        mask=[False]*n
        for (a,b),d in zip(local.windows(n),rec['decisions']):
            mask[a:b]=[d['label']=='Yes']*(b-a)
        seq=local.runs(mask)
        longest=sorted(seq,key=lambda x:(x[0]-x[1],x[0]))[:1]
        def secs(x):return json.dumps([[a/2,b/2] for a,b in x])
        row=index.get(uid,{})
        writer.writerow([uid,r['video_id'],r['claim_type'],int(uid in eligibility),secs(longest),secs(seq)]
                        +[row.get(m,'') for m in ['original','single','multi','single_null','multi_rotation','whole']])
    atomic(OUT/'time_predictions.csv',raw_out.getvalue().encode('utf-8-sig'))
    print('\n第二轮时间结果，单段为主分析，多段为补充分析')
    print('类别                       n    原始    单段  等宽随机    多段   平移   全片   零重叠(原/单/多)')
    for k,stats in [('Overall',summary['all_timed']),*summary['per_type'].items()]:
        if not stats['n']:continue
        m=stats['means'];z=stats['zeros']
        print(f"{k:22s} {stats['n']:4d}",' '.join(f"{m[s]:7.4f}" for s in
              ('original','single','single_null','multi','multi_rotation','whole')),
              '  ', '/'.join(str(z[s]) for s in ('original','single','multi')))
    print('配对均值差及按视频重采样的 95% 区间')
    for name,d in summary['paired'].items():
        if d:print(f"{name:30s} {d['mean']:+.6f}",d['bootstrap_95'])
    print('未计入时间评价',summary['excluded'])
    print('原始区间缺失按零计',summary['all_timed'].get('original_missing_counted_zero',0))
    print('结果文件',OUT/'summary.json')

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group()
    for opt in ['prepare','run','score','smoke']:
        group.add_argument('--'+opt,action='store_true')
    args=cli.parse_args()
    os.umask(0o077)
    pack=freeze()
    describe(pack)
    # review.OUT is a process-local variable. No changes to either source script or the web DB.
    review.OUT=OUT
    rows=pack['records']
    missing=prediction_cache(rows)
    if args.prepare or not any((args.run,args.score,args.smoke)):
        print('准备完成，无需 GPU。正式运行加 --run。')
        return
    if args.score and missing:
        raise ValueError('尚缺 '+str(len(missing))+' 条，请用 --run 续跑。')
    if missing:
        # Do not pass human labels, notes, boxes, or any predicted timestamps to inference.
        jobs=[{k:r[k] for k in ('unit_id','video_id','claim_type','description','people')} for r in rows]
        if args.smoke:
            jobs=[next(r for r in jobs if r['unit_id']==missing[0]['unit_id'])]
        review.predict(jobs)
    if args.smoke:
        print('单条试运行完成，可用 --run 续跑。')
        return
    for r in rows:check(compatible(r,read(path_for(r))),r['unit_id']+' 输出异常')
    summarize(rows,pack['states'])

if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError,ImportError) as exc:
        sys.exit('停止执行，保留已有结果。'+str(exc))
