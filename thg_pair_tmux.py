#!/usr/bin/env python3
"""Launch the existing thg_filter_pair.py inside a detached tmux session."""
import thg_paths as _thg

import argparse, json, os, shlex, shutil, subprocess, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/nextqa/thg_filter_pair_v1'
SCRIPT=ROOT/'thg_filter_pair.py'
LOG=OUT/'tmux.log'
SESSION='thg_pair'
DEST=ROOT/'checkpoints/iic/humanomniv2'
def read(f):
    return json.loads(f.read_text(encoding='utf-8-sig'))
def say(*args):
    print(time.strftime('%F %T'),*args,flush=True)

def complete(p):
    try:
        cfg=read(p/'config.json')
        if 'Qwen2_5OmniThinkerForConditionalGeneration' not in cfg.get('architectures',[]):return False
        if not (p/'preprocessor_config.json').is_file():return False
        if not any((p/f).is_file() for f in ['tokenizer.json','vocab.json']):return False
        idx=p/'model.safetensors.index.json'
        files=set(read(idx)['weight_map'].values()) if idx.is_file() else {'model.safetensors'}
        return bool(files) and all((p/f).is_file() and (p/f).stat().st_size>0 for f in files)
    except (ValueError,KeyError,OSError,TypeError):return False

def candidates():
    home=Path.home()
    yield DEST
    yield _thg.HUMAN
    for b in [ROOT/'checkpoints',ROOT/'models',ROOT.parent/'models',ROOT.parent/'checkpoints',
              Path(os.getenv('MODELSCOPE_CACHE',home/'.cache/modelscope/hub')),home/'.cache/modelscope/hub',
              Path(os.getenv('HF_HUB_CACHE',Path(os.getenv('HF_HOME',home/'.cache/huggingface'))/'hub')),
              home/'.cache/huggingface/hub']:
        if not b.is_dir():continue
        for patt in ['HumanOmniV2','humanomniv2','HumanOmni-V2','*/HumanOmniV2','*/humanomniv2',
                     'models/*/humanomniv2','models/*/HumanOmniV2','models--PhilipC--HumanOmniV2/snapshots/*']:
            yield from sorted(b.glob(patt))

def verifier(a):
    settings=OUT/'verify_settings.json'
    locked=Path(read(settings)['model']) if settings.exists() else None
    if a.verifier and locked and a.verifier.resolve()!=locked.resolve():
        raise RuntimeError('已有核验配置锁定了另一权重目录 '+str(locked))
    chosen=locked or a.verifier
    if chosen and complete(chosen):return chosen.resolve()
    if chosen and chosen.resolve()!=DEST.resolve():raise RuntimeError('指定或已固定的权重不完整 '+str(chosen))
    if not chosen:
        for p in candidates():
            if complete(p):return p.resolve()
    if not a.download:raise RuntimeError('未找到完整 HumanOmniV2。可加 --verifier 本地目录 或 --download。')
    DEST.mkdir(parents=True,exist_ok=True)
    free=shutil.disk_usage(DEST).free/2**30
    say('目标分区剩余 GiB',round(free,1))
    if free<22:raise RuntimeError('下载预留空间不足。可用 --verifier 指向已有权重。')
    for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','MODELSCOPE_OFFLINE'):os.environ.pop(k,None)
    say('下载 iic/humanomniv2 至',DEST)
    from modelscope import snapshot_download
    snapshot_download('iic/humanomniv2',local_dir=str(DEST))
    if not complete(DEST):raise RuntimeError('模型文件不完整或架构不匹配，未进入核验。')
    return DEST.resolve()

def wait_gpu(a):
    while True:
        s=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
        free=int(s.strip())
        say('GPU',a.gpu,'空闲 MiB',free)
        if free>=a.min_free:return
        say('低于启动阈值',a.min_free,'MiB，60 秒后重查。')
        time.sleep(60)

def worker(a):
    import fcntl
    fd=(OUT/'tmux.lock').open('a')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']
    os.environ['CONDA_PREFIX']=sys.prefix
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    plan=read(OUT/'plan.json')
    say('Python',sys.executable,'固定视频',plan['n_videos'],'问题',len(plan['questions']),'核验批次',len(plan['units']))
    def run(flag,gpu=True,model=None):
        if gpu:wait_gpu(a)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu) if gpu else '',TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1')
        cmd=[sys.executable,'-B','-u',str(SCRIPT),flag]
        if model:cmd+=['--verifier',str(model)]
        say('开始',flag)
        subprocess.run(cmd,check=True,env=env,cwd=ROOT)
        say('完成',flag)
    def count(name):return len(list((OUT/name).glob('*.json')))
    if count('verdicts')<len(plan['units']):
        model=verifier(a)
        say('HumanOmniV2',model)
        if count('verdicts')==0:run('--verify-smoke',model=model)
        run('--verify',model=model)
    else:
        # Rebuild the counts after an interruption immediately after the last unit.
        import thg_filter_pair as pair
        pair.variants(plan)
    counts=read(OUT/'filter_counts.json')
    if counts['changed_questions']==0:
        say('没有问题的图发生改变，跳过 QA。');return
    if count('qa')==0:run('--qa-smoke')
    if count('qa')<len(plan['questions']):run('--qa')
    run('--score',gpu=False)
    say('全部完成',OUT/'summary.json')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--min-free',type=int,default=28672,help='GPU start threshold in MiB')
    p.add_argument('--download',action='store_true',help='fetch iic/humanomniv2 only when missing')
    p.add_argument('--verifier',type=Path)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.verifier:a.verifier=a.verifier.expanduser().resolve()
    os.chdir(ROOT)
    if not SCRIPT.is_file() or not (OUT/'plan.json').is_file():p.error('请与 thg_filter_pair.py 放在同一目录，需已有 --prepare 生成的 plan.json。')
    if a.worker:
        try:worker(a)
        except Exception as e:
            say('运行中止，已完成的记录保留。',e);raise
        return
    if not shutil.which('tmux'):p.error('此终端未找到 tmux')
    if subprocess.run(['tmux','has-session','-t','='+SESSION],capture_output=True).returncode==0:
        say('同名会话正在运行，未重复启动。');return
    cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker','--gpu',str(a.gpu),'--min-free',str(a.min_free)]
    if a.download:cmd.append('--download')
    if a.verifier:cmd+=['--verifier',str(a.verifier)]
    LOG.touch(exist_ok=True)
    pipeline=shlex.join(cmd)+' 2>&1 | tee -a '+shlex.quote(str(LOG))
    subprocess.run(['tmux','new-session','-d','-s',SESSION,'-c',str(ROOT),'bash -o pipefail -c '+shlex.quote(pipeline)],check=True)
    say('已创建 tmux 会话',SESSION,'GPU',a.gpu)
    print('tail -n 40 -f '+shlex.quote(str(LOG)))
if __name__=='__main__':main()
