#!/usr/bin/env python3
"""CPU only. Read the unrounded per-claim CSV from thg_table9_recall.py.
python -B thg_coverage_groups.py path/to/claims.csv
The output directory is new on every invocation. No source files are modified.
"""
import csv, sys, math, statistics, tempfile
from pathlib import Path


METHODS = ("Graph", "All positive windows", "Full clip")
LABELS = ("Original graph", "Positive windows", "Full clip")
GROUPS = ("None","Partial","Full")
EPS = 1e-12  # floating-point roundoff only, not a boundary allowance

def require(test, msg):
    if not test:
        raise ValueError(msg)

def classify(r):
    if r==0: return 'None'
    if abs(1-r)<=EPS: return 'Full'
    return 'Partial'

def load(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    keys=set()
    for x in rows:
        u=x['unit_id']
        k=int(x['round'])
        m=x['method']
        require(m in METHODS and k in (1,2) and u and (k,m,u) not in keys, 'Unexpected or duplicate: '+str((k,m,u)))
        keys.add((k,m,u))
        x['round']=k
        for col in ['recall','tiou','share','reference_share','overlap_seconds_fraction']:
            val=float(x[col])
            require(0<=val<=1+EPS and math.isfinite(val),u+' invalid '+col)
            x[col]=val
        inter=x['overlap_seconds_fraction']
        p=x['share']
        h=x['reference_share']
        require(h>0 and inter<=min(h,p)+EPS and p+h-inter>0,u+' invalid durations')
        require(abs(inter/h-x['recall'])<=EPS and abs(inter/(p+h-inter)-x['tiou'])<=EPS,u+' inconsistent per-claim scores')
        x['coverage_group']=classify(x['recall'])
        require(int(x['zero'])==int(inter==0),u+' zero flag mismatch')
    for k,n in ((1,43),(2,98)):
        base={x['unit_id']:x for x in rows if x['round']==k and x['method']=='Graph'}
        require(len(base)==n,'Unexpected sample size in round '+str(k))
        for m in METHODS[1:]:
            d={x['unit_id']:x for x in rows if x['round']==k and x['method']==m}
            require(d.keys()==base.keys(),'Nonmatching samples '+m)
            for u,x in d.items():
                require(abs(x['reference_share']-base[u]['reference_share'])<=EPS and x['video_id']==base[u]['video_id'],u+' inconsistent reference')
                if m=='Full clip':
                    require(x['coverage_group']=='Full' and abs(x['share']-1)<=EPS,u+' full clip mismatch')
    return rows

def summarize(rows):
    out=[]
    for k in [1,2]:
        for m in METHODS:
            items=[x for x in rows if x['round']==k and x['method']==m]
            for g in (*GROUPS,'Any overlap','Overall'):
                part=[x for x in items if g=='Overall' or (g=='Any overlap' and x['coverage_group']!='None') or x['coverage_group']==g]
                result=dict(round=k,method=m,group=g,n=len(part),total=len(items),pct=100*len(part)/len(items))
                for col in ('recall','tiou','share'):
                    result[col]=statistics.fmean(x[col] for x in part) if part else None
                out.append(result)
    return out

def val(d):
    return f"{d['tiou']:.4f}" if d['n'] else '--'

def writecsv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    if len(sys.argv)!=2:sys.exit('Usage: python thg_coverage_groups.py path/to/claims.csv')
    path=Path(sys.argv[1])
    rows=load(path)
    stats=summarize(rows)
    dst=Path(tempfile.mkdtemp(prefix='coverage_groups_',dir=path.parent))
    writecsv(dst/'grouped_claims.csv',rows)
    writecsv(dst/'summary.csv',stats)
    for x in stats:
        if x['group']=='None':
            print(f"\n第{x['round']}轮  {x['method']}  n={x['total']}")
            print('组别                  条数     占比     平均tIoU')
        name={'None':'完全不覆盖','Partial':'部分覆盖','Full':'全覆盖','Overall':'总体（含零分）','Any overlap':'部分或全覆盖（小计）'}[x['group']]
        print(name+' '*(22-2*len(name))+f"{x['n']:4d}   {x['pct']:6.2f}%   {val(x):>7}")
    print('\n输出目录', dst.resolve())
    print('小计不是第四组。无样本显示 --。Full clip 仅作对照。')
if __name__=='__main__':
    try:main()
    except (OSError,ValueError,KeyError) as err:sys.exit('未完成，请检查原逐条结果：'+str(err))
