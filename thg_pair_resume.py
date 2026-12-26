#!/usr/bin/env python3
"""Resume a prepared THG filter pair run. Keep the two original scripts next to this one.
Run: python -B thg_pair_resume.py --gpu 3
No downloads, no resampling. The original QA and scoring code is unchanged.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from collections import Counter, defaultdict

HERE = Path(__file__).resolve()
if __name__ == "__main__":
    os.chdir(HERE.parent)
import thg_filter_pair as pair
import thg_pair_tmux as launch

OUT = pair.OUT
TAG = "single_verdict_prefix_v1"
PREFILL = '<answer>{"judgments":[{"id":"C01","verdict":"'
SESSION = 'thg_pair'
LOG = OUT / 'resume.log'


class InvalidChoice(Exception):
    """A generated sequence did not yield one of the three legal verdicts."""


def label_paths(tokenizer):
    paths = {}
    for name in sorted(pair.VERDICTS):
        ids = tuple(tokenizer.encode(name, add_special_tokens=False))
        if not ids or tokenizer.decode(list(ids), skip_special_tokens=True).strip() != name or ids in paths:
            raise RuntimeError("Cannot encode distinct verifier verdicts with this tokenizer")
        paths[ids] = name
    for seq in paths:
        if any(seq[:j] in paths for j in range(1, len(seq))):
            raise RuntimeError("An entire verdict is the prefix of another verdict")
    return paths


def next_ids(paths, prefix, eos):
    if prefix in paths:
        return [eos]
    choices = sorted({ids[len(prefix)] for ids in paths if ids[:len(prefix)] == prefix and len(ids)>len(prefix)})
    if not choices:
        raise InvalidChoice("invalid generated token prefix")
    return choices


def verifier_engine(path):
    import torch
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
    from qwen_omni_utils import process_mm_info
    pair.check(torch.cuda.is_available(), '未找到 CUDA')
    torch.manual_seed(pair.SEED)
    proc = Qwen2_5OmniProcessor.from_pretrained(path, local_files_only=True)
    paths = label_paths(proc.tokenizer)
    eos = proc.tokenizer.eos_token_id
    pair.check(isinstance(eos, int) and not any(eos in seq for seq in paths), 'EOS token 配置不兼容')
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa',
        local_files_only=True).eval()

    @torch.inference_mode()
    def generate(msg, mm=None, constrained=False):
        if mm is None:
            mm = process_mm_info(msg, use_audio_in_video=False)
        aud, imgs, vid = mm
        prompt = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        if constrained:
            prompt += PREFILL
        batch = proc(text=prompt, audio=aud, images=imgs, videos=vid, return_tensors='pt',
                     padding=True, use_audio_in_video=False).to('cuda:0').to(model.dtype)
        n = batch.input_ids.shape[1]
        if not constrained:
            ids = model.generate(**batch, max_new_tokens=768, do_sample=False, use_audio_in_video=False)
            return proc.decode(ids[0,n:], skip_special_tokens=True).strip(), mm

        # Keep the same single-claim input and template. Only the JSON prefix is
        # supplied. The model selects a path through the three verdict token sequences.
        def allowed(batch_index, ids):
            return next_ids(paths, tuple(ids[n:].tolist()), eos)
        out = model.generate(**batch, max_new_tokens=max(map(len, paths)), num_beams=1,
                             do_sample=False, use_audio_in_video=False, eos_token_id=eos,
                             pad_token_id=eos, forced_eos_token_id=None,
                             prefix_allowed_tokens_fn=allowed, return_dict_in_generate=True, output_scores=True)
        seq = tuple(out.sequences[0,n:].tolist())
        if seq and seq[-1] == eos:
            seq = seq[:-1]
        if seq not in paths or len(out.scores) < len(seq):
            raise InvalidChoice("no complete allowed verdict: " + repr(seq))
        for pos, token in enumerate(seq):
            if not torch.isfinite(out.scores[pos][0,token]).item():
                raise InvalidChoice("non-finite score for selected token")
        return paths[seq], mm
    return generate


def make_message(plan, assets, keys):
    first = plan['claims'][keys[0]]
    media = assets['media'][first['video']]
    unit = dict(video_path=media['video'], contact_sheet_path=assets['sheets'][first['job']],
                claims=[dict(statement=plan['claims'][k]['statement']) for k in keys])
    msg, codes = pair.messages(unit, False)
    msg[1]['content'] = pair.chat_media(media, 1.0) + msg[1]['content'][1:]
    return msg, codes


def ask(gen, plan, assets, keys, split=False, media=None):
    msg,codes = make_message(plan, assets, keys)
    raw,media = gen(msg, media)
    errors,items = pair.validate(pair.extract_json(raw), codes)
    if not errors:
        by_id = {z['id']:z for z in items}
        return {k:dict(verdict=by_id[c]['verdict'], reason=by_id[c]['reason'], raw=raw,
                       route='single_retry_json' if split else 'original_json') for k,c in zip(keys,codes)}
    # The original parse_errors/ directory and previously accepted units stay intact.
    errid = pair.digest([keys,raw])
    pair.atomic_json(OUT/'resume_parse_errors'/(errid+'.json'),dict(keys=keys,raw=raw,errors=errors))
    if len(keys)>1:
        print('批次格式异常，拆分核验',errors,flush=True)
        return {k:ask(gen,plan,assets,[k],True,media)[k] for k in keys}
    print('单条格式异常，限定输出为三个候选结论之一',errors,flush=True)
    verdict,_ = gen(msg, media, constrained=True)
    if verdict not in pair.VERDICTS:
        raise InvalidChoice(repr(verdict))
    print('限定输出结果', verdict, flush=True)
    return {keys[0]:dict(verdict=verdict, raw=verdict, reason='', route=TAG,
                         previous_error=errid, prefix=PREFILL)}


def recovery_report(plan, pending):
    routes = defaultdict(Counter)
    for keys in plan['units']:
        f=OUT/'verdicts'/(pair.digest(keys)+'.json')
        if not f.is_file():
            continue
        rows=pair.read(f)
        pair.check(set(rows)==set(keys), '缓存键不匹配 '+str(f))
        for row in rows.values():
            pair.check(row['verdict'] in pair.VERDICTS,'缓存判定无效 '+str(f))
            routes[row.get('route','previously_completed')][row['verdict']]+=1
    total=sum(sum(z.values()) for z in routes.values())
    stats=dict(version=TAG, total_claims=len(plan['claims']), completed_claims=total,
               counts_by_route={k:dict(v) for k,v in routes.items()}, pending_units=pending)
    pair.atomic_json(OUT/'recovery_summary.json',stats)
    print('核验记录',json.dumps(stats,ensure_ascii=False)[:1200],flush=True)
    return stats


def run_verify(plan,paths,assets,smoke):
    pair.check(pair.ready('verifier',paths['verifier']),'HumanOmniV2 权重未找到')
    pair.check(all(assets['sheets'].values()),'检查图不齐，保留原抽样')
    pair.lock(OUT/'verify_settings.json',dict(plan=pair.digest(plan),assets=assets,
              model=paths['verifier'],fps=1.0,chunk=2,format=1))
    pair.lock(OUT/'recovery_protocol.json',dict(version=TAG,plan=pair.digest(plan),
              original='S31G JSON then single JSON retry',prefix=PREFILL,
              labels=sorted(pair.VERDICTS),decode='greedy token prefix constraint on failed single only'))
    gen=None
    units=plan['units']
    pending=[]
    print('断点续跑，已保存批次',sum((OUT/'verdicts'/(pair.digest(k)+'.json')).exists() for k in units),'/',len(units),flush=True)
    for i,keys in enumerate(units,1):
        dest=OUT/'verdicts'/(pair.digest(keys)+'.json')
        if dest.exists():
            continue
        if gen is None:
            gen=verifier_engine(paths['verifier'])
        print('核验',i,'/',len(units),plan['claims'][keys[0]]['video'],flush=True)
        try:
            rows=ask(gen,plan,assets,keys)
        except InvalidChoice as exc:
            pending.append(dict(unit=i,keys=keys,error=str(exc)))
            print('本批保留待处理，不计入任何结论',str(exc),flush=True)
            continue
        pair.check(set(rows)==set(keys) and all(x['verdict'] in pair.VERDICTS for x in rows.values()),'判定不完整')
        pair.atomic_json(dest,rows)
        print('已保存',i,dict(Counter(x['verdict'] for x in rows.values())),flush=True)
        if smoke:
            return
    stats=recovery_report(plan,pending)
    pair.check(not pending and stats['completed_claims']==len(plan['claims']),'仍有未判定项，暂停 QA，见 recovery_summary.json')
    pair.variants(plan)


def main():
    # launch.worker starts this file once per stage with separate GPU processes.
    flags={'--verify','--verify-smoke','--qa','--qa-smoke','--score'}
    if flags.intersection(sys.argv[1:]):
        pair.run_verify=run_verify
        return pair.main()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--min-free',type=int,default=28672)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=parser.parse_args()
    a.download=False
    a.verifier=None
    if not (OUT/'plan.json').is_file() or not (OUT/'verify_settings.json').is_file():
        parser.error('找不到原实验 plan.json 或 verify_settings.json，请将文件放在两个原脚本旁边。')
    if a.worker:
        launch.SCRIPT=HERE
        launch.say('使用断点恢复版',TAG,'，不下载、不重新抽样')
        try:
            launch.worker(a)
        except Exception as exc:
            launch.say('中止，已完成的记录保留。',str(exc))
            raise
        return
    if not shutil.which('tmux'):
        parser.error('未找到 tmux')
    if subprocess.run(['tmux','has-session','-t','='+SESSION],capture_output=True).returncode==0:
        print('会话 thg_pair 已经存在，未重复启动。')
        return
    cmd=[sys.executable,'-B','-u',str(HERE),'--worker','--gpu',str(a.gpu),'--min-free',str(a.min_free)]
    pipeline=shlex.join(cmd)+' 2>&1 | tee -a '+shlex.quote(str(LOG))
    LOG.touch(exist_ok=True)
    subprocess.run(['tmux','new-session','-d','-s',SESSION,'-c',str(HERE.parent),
                    'bash -o pipefail -c '+shlex.quote(pipeline)],check=True)
    print('已创建 thg_pair 会话，查看新日志：')
    print('tail -n 35 -f '+shlex.quote(str(LOG)))

if __name__=='__main__':
    main()
