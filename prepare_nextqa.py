"""Adapt a local NExT-QA CSV to the test runners. Works offline with Python 3.12."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_thg_nextqa_identity_temporal import EXPECTED_TYPE_COUNTS
from collections import Counter

GROUPS = {'C': 'Causal', 'D': 'Descriptive', 'T': 'Temporal'}
OUT = ROOT / 'outputs/nextqa'
def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def convert(rows, video_dir, index):
    if len(rows) != len(index):
        raise ValueError('CSV length differs from the question index')
    samples, answers, videos, seen = [], [], {}, set()
    for position, row in enumerate(rows):
        sid = row.get('sample_id') or f'NExTQA_test_{position:05d}'
        if sid in seen or sid not in index:
            raise ValueError(f'Unexpected or duplicate ID {sid}')
        seen.add(sid)
        q = row['question'].strip()
        if hashlib.sha256(q.encode()).hexdigest() != index[sid]['question_sha256']:
            raise ValueError(f'Question text/order differs at {sid}. Use the original split and row order.')
        vid = row['video'].strip()
        kind = row['type'].strip()
        if kind not in EXPECTED_TYPE_COUNTS or not vid or Path(vid).name != vid:
            raise ValueError(f'Invalid type or video ID for {sid}')
        video = video_dir / (vid + '.mp4')
        if not video.is_file():
            raise FileNotFoundError(video)
        options = [row[f'a{i}'].strip() for i in range(5)]
        if not all(options) or not row['qid'].strip():
            raise ValueError(f'Missing answer option or question ID at {sid}')
        videos[vid] = video.resolve()
        samples.append(dict(sample_id=sid, video_id=vid, video_path=str(videos[vid]),
                            question_id=row['qid'], question=q, options=options, question_type=kind,
                            task_group=GROUPS[kind[0]], source='nextqa', dataset='NExT-QA'))
        if row.get('answer','').strip():
            answer = row['answer'].strip()
            if answer not in list('01234'):
                raise ValueError('Expected zero-based answer indices')
            answers.append(dict(sample_id=sid, answer_index=int(answer)))
    if answers and len(answers) != len(samples):
        raise ValueError('Partially labeled CSV')
    return samples, answers, videos

def preview(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        new = Path(tmp)/'video.mp4'
        subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(source),'-an',
                        '-vf','fps=2','-c:v','libx264','-crf','18',str(new)],check=True)
        os.link(new,target)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--videos',type=Path,required=True)
    p.add_argument('--previews',action='store_true',help='Create local 2 FPS S04 inputs only')
    args = p.parse_args()
    index = {r['sample_id']:r for r in read_csv(ROOT/'metadata/nextqa_groups.csv')}
    rows, gold, videos = convert(read_csv(args.csv),args.videos,index)
    if len(rows)!=8564 or len(videos)!=1000 or Counter(s['question_type'] for s in rows)!=EXPECTED_TYPE_COUNTS:
        raise ValueError('Unexpected question count, video count or question types')
    if args.previews:
        target = OUT/'s03_video_2fps_test_1000'
        for vid, src in videos.items():
            preview(src,target/(vid+'.mp4'))
        print('Created previews:',len(videos))
        return
    folder = OUT/'s00_frozen_manifest'
    smoke = [next(row for row in rows if row['question_type']==kind) for kind in EXPECTED_TYPE_COUNTS]
    data = {'nextqa_test_8564.json': rows, 'nextqa_smoke_8types.json':smoke}
    if gold:
        data['nextqa_test_8564_answers.json'] = gold
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.glob('nextqa_test_8564*.json')) or (folder/'nextqa_smoke_8types.json').exists():
        raise FileExistsError('Keep existing manifests separate. Refusing to overwrite.')
    for name, content in data.items():
        with (folder/name).open('x',encoding='utf-8') as f:
            json.dump(content,f,ensure_ascii=False,indent=2)
        print(name, len(content))

if __name__=='__main__':
    main()
