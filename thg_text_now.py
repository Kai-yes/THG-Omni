#!/usr/bin/env python3
"""Launch the unchanged thg_text_sft experiment without polling VRAM.
Place alongside thg_text_sft.py; run python -B thg_text_now.py --gpu 7.
Does not stop any process. Only CUDA itself determines memory availability.
"""
import argparse
import fcntl
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import thg_text_sft as base


def device(index):
    query = ['nvidia-smi', '-i', str(index), '--query-gpu=uuid,memory.free',
             '--format=csv,noheader,nounits']
    result = subprocess.check_output(query, text=True).strip()
    uuid, free = (s.strip() for s in result.split(','))
    if not uuid.startswith('GPU-'):
        raise RuntimeError('无法确认显卡编号')
    base.say('GPU', index, '当前空闲 MiB', free, '不等待显存，直接尝试。')
    return uuid


def train(index, smoke):
    if base.completed(smoke):
        base.say('跳过已完成的', '试跑' if smoke else '正式训练')
        return
    attempt = 1
    while base.run_dir(attempt, smoke).parent.exists():
        attempt += 1
    phase = 'smoke' if smoke else 'train'
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CUDA_VISIBLE_DEVICES=device(index),
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    # Invoke the original training function in its own process, keeping all
    # training settings, data checks, output locations and completion markers.
    subprocess.run([sys.executable, '-B', '-u', str(Path(__file__).resolve()),
                    '--stage', phase, '--attempt', str(attempt)],
                   cwd=base.ROOT, env=env, check=True)
    if not base.completed(smoke):
        raise RuntimeError('训练未完整保存')


def worker(index):
    base.say('即时启动模式，GPU', index, '不设空闲显存阈值。')
    base.child('prepare')
    train(index, True)
    train(index, False)
    examples, *_ = base.eval_inputs()
    if any(not base.qa_file(x['sid']).exists() for x in examples):
        base.child('infer', device(index))
    base.child('score')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--foreground', action='store_true')
    parser.add_argument('--stage', choices=('smoke', 'train'), help=argparse.SUPPRESS)
    parser.add_argument('--attempt', type=int, help=argparse.SUPPRESS)
    a = parser.parse_args()
    if a.stage:
        if not a.attempt or a.attempt < 1:
            parser.error('缺少训练目录编号')
        base.train(a.attempt, a.stage == 'smoke', 0.0)
        return
    if a.gpu < 0:
        parser.error('GPU 编号应当非负')
    base.OUT.mkdir(parents=True, exist_ok=True)
    log = base.OUT / 'run.log'
    if not a.foreground:
        if not shutil.which('tmux'):
            parser.error('未找到 tmux，可加 --foreground')
        if subprocess.run(['tmux','has-session','-t','='+base.SESSION],capture_output=True).returncode == 0:
            raise SystemExit('原 tmux 会话仍在，不会重复启动或终止任务。请先确认原任务是否仍在等待。')
        log.touch(exist_ok=True)
        argv = [sys.executable,'-B','-u',str(Path(__file__).resolve()),'--gpu',str(a.gpu),'--foreground']
        exports = ''.join('export '+k+'='+shlex.quote(os.environ[k])+'; ' for k in
                          ('PATH','CONDA_PREFIX','LD_LIBRARY_PATH') if k in os.environ)
        command = exports + shlex.join(argv) + ' 2>&1 | tee -a ' + shlex.quote(str(log))
        subprocess.run(['tmux','new-session','-d','-s',base.SESSION,'-c',str(base.ROOT),
                        'bash -o pipefail -c '+shlex.quote(command)], check=True)
        base.say('已提交 tmux',base.SESSION,log)
        return
    with (base.OUT/'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('实验仍在运行，不会重复启动。')
        worker(a.gpu)


if __name__ == '__main__':
    main()
