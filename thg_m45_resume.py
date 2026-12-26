#!/usr/bin/env python3
"""Resume MiniCPM-o 4.5 in the existing .venv_thg_m45. Run from the THG project root in sam3.
--prepare (read inputs), --setup --pilot (separate env + AV pilots),
--run (resumes pilots, validates and scores), --score (CPU only).
Uses the previous MiniCPM-o 2.6 question sets/media policy; no graphs or tuning.
"""
import thg_paths as _thg

import argparse, fcntl, hashlib, importlib.util, json, math, os, re, shlex
import shutil, sqlite3, subprocess, sys, time, wave
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).absolute().parent
OUT=ROOT/'outputs'/'thg_minicpmo45_v1'
I=ROOT/'outputs/intentbench'
N=ROOT/'outputs/nextqa'
S20_PATH=ROOT/'scripts/intentbench/S20_run_intentbench_matched_inference.py'
S09_PATH=ROOT/'scripts/nextqa/S09_run_nextqa_model_comparison.py'
S02_PATH=ROOT/'scripts/nextqa/S02_score_nextqa.py'
INTENT=I/'minicpmo26_baseline/intentbench_2688_inputs.json'
NEXTP=N/'minicpmo26_baseline/prepared_inputs.json'
MANIFEST=N/'s00_frozen_manifest/nextqa_test_8564.json'
ANSWERS=N/'s00_frozen_manifest/nextqa_test_8564_answers.json'
S18=I/'s18_frozen_manifest/intentbench_s18_inference_safe_2689.json'
ENV=ROOT/'.venv_thg_m45'
PY=ENV/'bin/python'
REPO='OpenBMB/MiniCPM-o-4_5'
MODEL=ROOT/'checkpoints'/REPO
NAME='MiniCPM-o 4.5'
CONDITION='minicpmo45_no_graph'
SESSION='thg_m45'
FRAME_SIZE=224
MAX_FRAMES=64
MAX_NEW_TOKENS=32
AUDIO_RATE=16000
DATASET_COUNTS={'Socialiq':2356,'EMER':133,'MDPE':199}
SIZES={'intent':2688,'nextqa':8564}

def say(*args):print(time.strftime('%F %T'),*args,flush=True)
def check(cond,msg):
    if not cond:raise ValueError(str(msg))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(data):return hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def launch(cmd,env=None):
    subprocess.run([str(v) for v in cmd],check=True,env=env,cwd=ROOT)
def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def import_script(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def intent_pilot(rows):
    selected = []
    for dataset in DATASET_COUNTS:
        unique = {}
        for row in rows:
            if row["dataset"] == dataset:
                unique.setdefault(row["video_path"], row)
        videos = sorted(unique.values(), key=lambda row: row["duration_s"])
        selected.extend((videos[len(videos) // 2], videos[-1]))
    return selected

def next_pilot(rows):
    groups = (("CH", "CW"), ("TC", "TN", "TP"), ("DC", "DL", "DO"))
    selected = []
    for members in groups:
        unique = {}
        for row in rows:
            if row["question_type"] in members and row["has_audio"]:
                unique.setdefault(row["video_id"], row)
        videos = sorted(unique.values(), key=lambda row: (row["duration_s"], row["sample_id"]))
        if len(videos) < 2:
            raise RuntimeError("Each coarse question group needs two audio-video pilot candidates")
        selected.extend((videos[len(videos) // 2], videos[-1]))
    silent = next((row for row in rows if not row["has_audio"]), None)
    if silent is None:
        raise RuntimeError("Expected the seven source videos without audio")
    group_index = next(i for i, members in enumerate(groups) if silent["question_type"] in members)
    selected[group_index * 2] = silent
    if len({row["sample_id"] for row in selected}) != 6:
        raise RuntimeError("Pilot contains duplicate questions")
    return selected

def question_prompt(row):
    prompt = row["prompt"]
    if row["task_format"] != "social_single_choice":
        return prompt
    question, marker, _ = prompt.rpartition("\n\nSelect all correct options.")
    if not marker:
        raise ValueError(f'Unexpected Social-IQ prompt for {row["sample_id"]}')
    return question + "\n\nChoose exactly one option. Return only its letter. Do not provide explanations."

def av_units(video, seconds):
    import numpy as np
    from PIL import Image

    ffmpeg = ["ffmpeg", "-v", "error", "-nostdin", "-t", str(seconds), "-i", video]
    size = FRAME_SIZE
    video_filter = (
        f"fps=1:start_time=0:round=up,scale={size}:{size}:force_original_aspect_ratio=decrease,"
        f"pad={size}:{size}:(ow-iw)/2:(oh-ih)/2"
    )
    pixels = subprocess.check_output(ffmpeg + [
        "-map", "0:v:0", "-vf", video_filter, "-frames:v", str(seconds),
        "-an", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ])
    samples = subprocess.check_output(ffmpeg + [
        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(AUDIO_RATE),
        "-f", "f32le", "pipe:1",
    ])
    frames = np.frombuffer(pixels, dtype=np.uint8).reshape(-1, size, size, 3)
    audio = np.frombuffer(samples, dtype="<f4")
    units = []
    for i, frame in enumerate(frames):
        chunk = audio[i * AUDIO_RATE:(i + 1) * AUDIO_RATE]
        if not len(chunk):
            break
        units.extend(("<unit>", Image.fromarray(frame), chunk.copy()))
    if not units:
        raise ValueError(f"No aligned frame and audio were decoded from {video}")
    return units

def uniform_indices(length, limit=MAX_FRAMES):
    if length <= 0 or limit <= 0:
        raise ValueError("Empty video or invalid frame limit")
    if length <= limit:
        return list(range(length))
    if limit == 1:
        return [length // 2]
    return [i * (length - 1) // (limit - 1) for i in range(limit)]


def prepare_minicpm_media(row):
    import numpy as np
    from PIL import Image

    size = FRAME_SIZE
    video_filter = (
        f"fps=1:start_time=0:round=up,scale={size}:{size}:force_original_aspect_ratio=decrease,"
        f"pad={size}:{size}:(ow-iw)/2:(oh-ih)/2"
    )
    pixels = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", row["video_path"],
        "-map", "0:v:0", "-vf", video_filter, "-an", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ])
    if not pixels or len(pixels) % (size * size * 3):
        raise ValueError(f"Invalid decoded video: {row['video_path']}")
    frames = np.frombuffer(pixels, dtype=np.uint8).reshape(-1, size, size, 3)
    indices = uniform_indices(len(frames))
    images = {index: Image.fromarray(frames[index].copy()) for index in indices}
    chunks = []
    audio_samples = 0
    if row["has_audio"]:
        with wave.open(row["audio_path"], "rb") as stream:
            if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (1, AUDIO_RATE, 2):
                raise ValueError("Expected 16 kHz mono PCM16 audio")
            audio = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768
        audio_samples = len(audio)
        if not audio_samples:
            raise ValueError("Empty cached audio")
        chunks = [audio[i:i + AUDIO_RATE].copy() for i in range(0, len(audio), AUDIO_RATE)]
        # Maintain original 1-second temporal units. At most 64 units contain
        # a frame; every available audio chunk remains in temporal order.
        content = []
        for second in range(max(len(frames), len(chunks))):
            unit = []
            if second in images:
                unit.append(images[second])
            if second < len(chunks):
                unit.append(chunks[second])
            if unit:
                content.extend(["<unit>", *unit])
        units = sum(isinstance(item, str) and item == "<unit>" for item in content)
    else:
        # Official video-only chat input: images followed by the question.
        content = [images[index] for index in indices]
        units = len(images)
    return dict(content=content, has_audio=row["has_audio"], video_frames=len(images),
                audio_chunks=len(chunks), av_units=units, audio_samples=audio_samples,
                frame_timestamps_s=indices)

def normalize_letters(value):
    if isinstance(value, list):
        raw = value
    else:
        raw = re.findall(r"(?<![A-Za-z])([A-F])(?![A-Za-z])", str(value).upper())
    result = sorted({str(x).strip().upper() for x in raw if str(x).strip().upper() in "ABCDEF"})
    if not result:
        raise RuntimeError("Empty or invalid option-set label encountered.")
    return tuple(result)


def normalize_yes_no(value):
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int) and not isinstance(value, bool) and value in {0, 1}:
        return "yes" if value == 1 else "no"
    text = str(value).strip().lower()
    mapping = {"yes": "yes", "no": "no", "true": "yes", "false": "no", "1": "yes", "0": "no"}
    if text not in mapping:
        raise RuntimeError("Invalid MDPE yes/no label encountered.")
    return mapping[text]


def f1_set(pred, gold):
    pred, gold = set(pred), set(gold)
    denom = len(pred) + len(gold)
    return 0.0 if denom == 0 else 2.0 * len(pred & gold) / denom


def groups(a):return ('intent','nextqa') if a.dataset=='both' else (a.dataset,)
def pilot(ds,rows):return (intent_pilot if ds=='intent' else next_pilot)(rows)
def resolve_media(old,ds,a):
    p=Path(old)
    if p.is_file():return str(p.resolve())
    roots=[a.video_root] if a.video_root else []
    if ds=='intent':roots.append(_thg.INTENT / 'videos')
    else:roots.extend([_thg.ROOT / 'datasets/NExT-QA/videos',ROOT.parent/'nextqa/videos'])
    for b in roots:
        for n in (3,2,1):
            if len(p.parts)<=n:continue
            q=b.joinpath(*p.parts[-n:])
            if q.is_file():return str(q.resolve())
    return None

def get_s20():
    return import_script(S20_PATH,'m45_s20')

def load_inputs(ds,a):
    missing=[]; rows=[]; locations={}
    if ds=='intent':
        data=read(INTENT)
        check(Counter(x['dataset'] for x in data)==DATASET_COUNTS,'IntentBench 类型数不符')
        check(S18.is_file(), 'Missing S18 inference manifest')
        check(all(r['has_audio'] and 0<float(r['duration_s'])<=86 for r in data),'旧版视频范围不符')
    else:
        frozen=read(MANIFEST)
        check(len(frozen)==8564 and len({str(r['video_id']) for r in frozen})==1000,'需完整 NExT-QA test 清单')
        lookup={str(r['sample_id']):r for r in frozen}
        check(S02_PATH.is_file(),S02_PATH)
        if NEXTP.is_file():
            obj=read(NEXTP);data=obj['samples'];system=obj['protocol']['system_prompt']
            check({str(x['sample_id']) for x in data}==set(lookup),'旧版 NExT-QA 清单不一致')
        else:
            s09=import_script(S09_PATH,'m45_s09')
            s20=get_s20();system=s09.SYSTEM_PROMPT;data=[];durations={}
            for raw in frozen:
                x=dict(raw)
                v=str(x['video_id'])
                wav=N/'s00_audio_cache_16k_mono'/(v+'.wav')
                if v not in durations:
                    if wav.is_file():
                        with wave.open(str(wav)) as f:durations[v]=f.getnframes()/f.getframerate()
                    else:
                        q=resolve_media(x['video_path'],ds,a)
                        if not q:raise FileNotFoundError(x['video_path'])
                        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_type:format=duration','-of','json',q],timeout=40))
                        check(not any(y.get('codec_type')=='audio' for y in info['streams']),'缺失音频 '+str(wav))
                        durations[v]=float(info['format']['duration'])
                x.update(prompt=s09.build_user_text(s20,x,''),duration_s=durations[v],has_audio=wav.is_file(),
                         audio_path=str(wav) if wav.is_file() else None)
                data.append(x)
    banned={'answer','answers','ground_truth','gold','target','prediction','correctness','answer_index','answer_letter'}
    for x in data:
        sid=str(x['sample_id']);src=x['video_path']
        check(not banned.intersection(x),'输入含答案字段 '+sid)
        if src not in locations:locations[src]=resolve_media(src,ds,a)
        if not locations[src]:missing.append(str(src));continue
        row=dict(sample_id=sid,video_path=locations[src],has_audio=bool(x['has_audio']),duration_s=float(x['duration_s']))
        if ds=='intent':
            row.update(dataset=x['dataset'],task_format=x['task_format'],prompt=question_prompt(x),system='')
        else:
            orig=lookup[sid];v=str(orig['video_id'])
            check(v==str(x['video_id']) and orig['question_type']==x['question_type'],'NExT-QA 类型不匹配 '+sid)
            audio=None
            if x['has_audio']:
                audio=Path(x['audio_path'])
                if not audio.is_file():audio=N/'s00_audio_cache_16k_mono'/(v+'.wav')
                if not audio.is_file():missing.append(str(audio));continue
            row.update(dataset='NExT-QA',split='test',video_id=v,question_id=str(orig['question_id']),
                       question_type=x['question_type'],task_group=orig['task_group'],prompt=x['prompt'],
                       audio_path=str(audio) if audio else None,system=system)
        rows.append(row)
    check(not missing,'缺媒体 '+str(len(set(missing)))+' 个，部分路径 '+str(sorted(set(missing))[:3])+'。可用 --video-root 指定原视频目录。')
    check(len(rows)==len({r['sample_id'] for r in rows})==SIZES[ds],'清单重复或不完整')
    nvid=len(set(locations))
    if ds=='intent':check(not any(r['sample_id']=='IntentBench_002675' for r in rows),'发现旧实验已排除的 MDPE 样本，请使用原版冻结输入。')
    if ds=='nextqa':check(nvid==1000 and len({r['video_id'] for r in rows if r['has_audio']})==993,'音视频数量不符')
    else:check(nvid==632,'IntentBench 预期 632 个视频，实际 '+str(nvid))
    check(len(pilot(ds,rows))==6,'试跑数量错误')
    say(ds,len(rows),'题',nvid,'视频。试跑编号',[r['sample_id'] for r in pilot(ds,rows)])
    return rows

def parse(ds,raw):
    s20=get_s20()
    if ds=='nextqa':
        if S09_PATH.is_file():extract=import_script(S09_PATH,'m45_extract').extract_single_choice
        else:extract=import_script(ROOT/'thg_filter_pair.py','m45_extract').extract_single_choice
    for row in raw:
        answer=row['raw_output']
        if ds=='nextqa':
            pred=extract(s20,answer)
            row['prediction']=pred if pred in tuple('ABCDE') else None
            continue
        tagged=re.findall(r'<answer>\s*(.*?)\s*</answer>',answer,flags=re.I|re.S)
        if tagged:answer=tagged[-1].strip()
        if row['task_format']=='mdpe_yes_no':
            row['prediction']=s20.extract_yes_no(answer);row['prediction_set']=None
        else:
            opts=s20.extract_option_set(answer)
            if row['task_format']=='social_single_choice' and opts and len(opts)!=1:opts=None
            row.update(prediction=','.join(opts) if opts else None,prediction_set=opts)
    return raw

def score_intent(rows,a):
    obj=read(S18)
    if isinstance(obj,dict):obj=next(obj[k] for k in ('samples','rows','data','inference_safe','manifest') if isinstance(obj.get(k),list))
    order={str(r.get('sample_id',r.get('id'))):r['original_row_index'] for r in obj}
    ref=read(a.qa)
    check(len(ref)==2689 and len(set(order[r['id']] for r in rows))==2688,'S18 映射错误')
    hits=Counter();exact=0
    for x in rows:
        y=ref[order[x['id']]];ds=x['dataset']
        check(y['source']==ds,'数据集错位')
        if x['prediction'] is None:continue
        if ds=='MDPE':hits[ds]+=int(normalize_yes_no(y['answer'])==normalize_yes_no(x['prediction']))
        else:
            t=normalize_letters(y['answer']);pred=normalize_letters(x['prediction_set'])
            hits[ds]+=f1_set(pred,t) if ds=='EMER' else int(pred==t)
            if ds=='EMER':exact+=int(pred==t)
    return dict(accuracy_or_sample_f1_pct={d:100*hits[d]/n for d,n in DATASET_COUNTS.items()},
                emer_exact_pct=100*exact/133,overall_pct=100*sum(hits.values())/len(rows))

def score_next(rows):
    s02=import_script(S02_PATH,'m45_s02')
    refs=s02.load_rows(ANSWERS)
    gold={str(s02.sample_id(r)):s02.normalize_gold(r) for r in refs}
    check(len(refs)==len(gold)==8564 and set(gold)=={r['sample_id'] for r in rows},'NExT-QA 编号不符')
    def one(types):
        sub=[r for r in rows if r['question_type'] in types]
        n=len(sub);hits=sum(r['prediction'] is not None and s02.normalize_prediction(r['prediction'])==gold[r['sample_id']] for r in sub)
        return dict(n=n,correct=hits,accuracy_pct=100*hits/n)
    return dict(overall=one(s02.TYPE_ORDER),groups={k:one(v) for k,v in s02.GROUPS.items()},
                by_type={k:one([k]) for k in s02.TYPE_ORDER})

def finish(ds,a,small):
    folder=OUT/ds
    stem='pilot' if small else 'full'
    rows=parse(ds,read(folder/(stem+'_raw.json')))
    ids=[r['sample_id'] for r in rows]
    expected=read(folder/'selection.json')
    check(ids==expected[stem] and len(set(ids))==len(ids)==(6 if small else SIZES[ds]),'推理尚未完成或编号异常')
    pred=folder/(stem+'_predictions.json');save_json(pred,rows)
    invalid=sum(r['prediction'] is None for r in rows)
    say(ds,'可解析',len(rows)-invalid,'/',len(rows))
    if small:
        for r in rows:say(r['sample_id'],repr(r['raw_output'][:120]),'=>',r['prediction'],'输入长度',r['tokens'])
        check(invalid==0,'试跑出现不可解析答案。请保留日志，暂缓全量运行。')
        return
    if ds=='nextqa':result=score_next(rows)
    # The HumanOmniV2 scorer rejects MiniCPM condition IDs.
    else:result=score_intent(rows,a)
    result.update(model=NAME,dataset=ds,condition=CONDITION,num_samples=len(rows),unparsed_counted_wrong=invalid)
    save_json(folder/'metrics.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    say('保存',folder/'metrics.json')


def locate_model(args):
    candidates=[MODEL,ROOT.parent/'model_weights/MiniCPM-o-4_5',ROOT/'checkpoints/MiniCPM-o-4_5',
                ROOT.parent/'models/OpenBMB/MiniCPM-o-4_5',Path.home()/'.cache/modelscope/hub/models/OpenBMB/MiniCPM-o-4_5']
    if args.model:candidates=[args.model.absolute()]
    def ok(p):
        try:
            for name in ('config.json','modeling_minicpmo.py','preprocessor_config.json','tokenizer.json','processing_minicpmo.py'):
                if not (p/name).is_file():return False
            idx=p/'model.safetensors.index.json'
            files=set(read(idx)['weight_map'].values()) if idx.is_file() else {'model.safetensors'}
            return 'minicpmo' in str(read(p/'config.json').get('model_type','')).lower() and bool(files) and all((p/x).stat().st_size>0 for x in files)
        except (OSError,KeyError,ValueError):return False
    for p in candidates:
        if ok(p):return p.resolve()
    return None

def old_failure():
    log=OUT/'run.log'
    if not log.is_file():return
    from collections import deque
    hits=deque(maxlen=16)
    with log.open(errors='replace') as f:
        for line in f:
            if re.search(r"ERROR:|depends on |ResolutionImpossible|The user requested|No space left|SSL[A-Za-z]*Error|ReadTimeoutError|ProxyError|Could not fetch URL|^error:",line,re.I):
                hits.append(line.strip()[:420])
    if hits:
        say('旧日志错误摘录开始，仅供诊断')
        for line in hits:print('OLD |',line,flush=True)
        say('旧日志错误摘录结束，下面为本次运行')

PROBE = """
import sys,torch,torchvision,torchaudio,transformers,numpy,accelerate
from transformers import Qwen3ForCausalLM,AutoConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from PIL import Image
path=sys.argv[1]
assert torch.version.cuda and transformers.__version__=='4.51.0'
config=AutoConfig.from_pretrained(path,trust_remote_code=True,local_files_only=True)
cls=get_class_from_dynamic_module(config.auto_map['AutoModel'],path,local_files_only=True)
processor=vars(sys.modules[cls.__module__]).get('MiniCPMOProcessor')
if processor is not None:
    processor.from_pretrained(path,trust_remote_code=True,local_files_only=True)
print('IMPORT PASS',cls.__name__,'torch',torch.__version__,'CUDA build',torch.version.cuda,'transformers',transformers.__version__,'numpy',numpy.__version__)
"""

def setup_env(path):
    old_failure()
    check(PY.is_file() and (ENV/'pyvenv.cfg').is_file(),'找不到上次建立的 .venv_thg_m45。本脚本只续跑，不重装 PyTorch。')
    env=dict(os.environ,PYTHONNOUSERSITE='1',TMPDIR=str(ENV),CUDA_VISIBLE_DEVICES='',
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_MODULES_CACHE=str(OUT/'hf_modules'),
             TOKENIZERS_PARALLELISM='false',PIP_CONFIG_FILE=os.devnull)
    for k in ('PYTHONPATH','PYTHONHOME'):env.pop(k,None)
    def sub(*args):
        return subprocess.run([str(PY),'-B',*map(str,args)],env=env,cwd=ROOT,text=True,
                              errors='replace',stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    def installed():
        r=sub('-c',"import sys,json,importlib.metadata as m; print(json.dumps([sys.prefix,{d.name.lower().replace('_','-'):d.version for d in m.distributions() if d.name}]))")
        check(r.returncode==0,r.stdout[-1800:])
        prefix,pkgs=json.loads(r.stdout.strip().splitlines()[-1])
        check(Path(prefix).resolve()==ENV.resolve(),'解释器路径不符，已停止以保护 sam3')
        return pkgs
    pkgs=installed()
    trio={'torch':'2.8.0','torchvision':'0.23.0','torchaudio':'2.8.0'}
    for k,v in trio.items():
        check(pkgs.get(k,'').split('+')[0]==v,f'{k} 期望 {v}，现有 {pkgs.get(k)}。未重装。')
    say('复用',PY,{k:pkgs[k] for k in trio},'numpy',pkgs.get('numpy'))
    pins=OUT/'resume_constraints.txt'
    pins.write_text(''.join(f'{k}=={pkgs[k]}\n' for k in trio)+'transformers==4.51.0\naccelerate==1.10.1\nnumpy<2.3\n',encoding='utf8')
    pip=['-m','pip','--isolated','install','--disable-pip-version-check','--progress-bar','off',
         '--cache-dir',ENV/'pip_cache','--timeout','50','--retries','1','--prefer-binary','-c',pins]
    def deps(label,*names):
        say('安装组',label,','.join(names))
        for url in ['https://pypi.tuna.tsinghua.edu.cn/simple','https://mirrors.aliyun.com/pypi/simple','https://pypi.org/simple']:
            say('尝试',url)
            with subprocess.Popen([str(PY),'-B',*map(str,pip),'-i',url,*names],
                         cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                         text=True,errors='replace') as proc:
                for line in proc.stdout:
                    if not line.startswith('Requirement already satisfied:'):print(line.rstrip(),flush=True)
                if proc.wait()==0:return
        raise RuntimeError('三个源均未完成安装组 '+label+'，请查看 resume.log 中上方的 pip 错误')
    # FFmpeg provides the video frames and float32 PCM. No duplex/TTS initialization.
    deps('模型核心','transformers==4.51.0','accelerate==1.10.1','safetensors','pillow')
    deps('分词及张量操作','sentencepiece','protobuf','einops')
    def probe():
        r=sub('-c',PROBE,path)
        print(r.stdout,flush=True)
        return r
    r=probe()
    extra={'librosa':'librosa>=0.10.2','soundfile':'soundfile','soxr':'soxr',
           'stepaudio2':'minicpmo-utils>=1.0.5,<=1.0.6','minicpmo_utils':'minicpmo-utils>=1.0.5,<=1.0.6',
           'scipy':'scipy','decord':'decord','timm':'timm'}
    attempted=set()
    while r.returncode!=0:
        lines=' '.join(x for x in r.stdout.splitlines() if 'No module named' in x or 'requires the following packages' in x)
        missing=sorted(set(v for k,v in extra.items() if re.search(r'\b'+k+r'\b',lines))-attempted)
        check(missing,'本地模型导入失败，详见上方真实错误。未开始推理。')
        deps('模型源码需要的额外依赖',*missing)
        attempted.update(missing)
        r=probe()
    launch([PY,'-B','-m','pip','--isolated','check'],env)
    now=installed()
    check(all(pkgs[k]==now.get(k) for k in trio),'Torch 版本发生变化')
    save_json(OUT/'resume_packages.json',now)
    say('环境检查通过，准备试跑')


def load_gpu(path):
    import torch,transformers
    from transformers import AutoModel
    check(torch.cuda.is_available() and torch.cuda.device_count()==1,'请只暴露一张可用 GPU')
    check(transformers.__version__=='4.51.0','应在独立 4.51.0 环境运行')
    say('加载',path,torch.cuda.get_device_name(0),'空闲 GiB',round(torch.cuda.mem_get_info()[0]/2**30,1))
    torch.manual_seed(20261222)
    return AutoModel.from_pretrained(str(path),trust_remote_code=True,local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa',init_vision=True,init_audio=True,init_tts=False).eval().to('cuda:0')

def get_media(ds,row):
    if ds=='intent':
        items=av_units(row['video_path'],86)
        n=len(items)//3
        m=dict(content=items,video_frames=n,audio_chunks=n)
    else:m=prepare_minicpm_media(row)
    # 4.5 chat expects interleaved PIL and waveform objects, without the 2.6 <unit> text.
    m['content']=[x for x in m['content'] if not isinstance(x,str)]
    check(m['video_frames'] and (m['audio_chunks']>0)==row['has_audio'],'unexpected AV units')
    return m

def answer(model,r,m):
    import torch
    msgs=[dict(role='system',content=r['system'])] if r['system'] else []
    msgs.append(dict(role='user',content=[*m['content'],'\n\n'+r['prompt']]))
    seen=[]
    def hook(module,args,kw):
        emb=kw.get('inputs_embeds')
        if emb is not None and not seen:
            n=int(emb.shape[1]);seen.append(n)
            check(n+MAX_NEW_TOKENS<=model.llm.config.max_position_embeddings,'超出模型上下文，未截断输入')
    h=model.llm.model.register_forward_pre_hook(hook,with_kwargs=True)
    try:
        with torch.inference_mode():
            raw=model.chat(msgs=msgs,generate_audio=False,enable_thinking=False,use_tts_template=False,
                omni_mode=r['has_audio'],do_sample=False,num_beams=1,max_new_tokens=MAX_NEW_TOKENS,
                max_inp_length=None,max_slice_nums=1,use_image_id=False)
    finally:h.remove()
    check(seen and isinstance(raw,str),'未观察到有效输入或文本输出')
    return raw.strip(),seen[0]

def locked(p,obj):
    if p.exists():check(read(p)==obj,'固定配置变动，禁止混用缓存 '+str(p))
    else:save_json(p,obj)

def infer(a):
    import torch
    model=None
    # Only inference-safe inputs are loaded in this process.
    for ds in groups(a):
        folder=OUT/ds;rows=read(folder/'inputs.json')
        p=pilot(ds,rows);wanted=p if a.pilot else rows
        protocol=dict(model=NAME,source=str(a.model),config=digest(read(a.model/'config.json')),
                      code={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted(a.model.glob('*.py'))},
                      inputs=digest(rows),torch=torch.__version__,transformers='4.51.0',fps=1,size=224,
                      audio_hz=16000,graph=False,do_sample=False,num_beams=1,max_new_tokens=32,
                      enable_thinking=False,init_tts=False,bf16=True,max_slice_nums=1,
                      max_frames=86 if ds=='intent' else 64,release='v1')
        locked(folder/'protocol.json',protocol)
        with sqlite3.connect(folder/'checkpoint.sqlite3') as db:
            db.execute('CREATE TABLE IF NOT EXISTS predictions(id TEXT PRIMARY KEY, response TEXT NOT NULL)')
            cache={k:json.loads(v) for k,v in db.execute('SELECT id,response FROM predictions')}
            prev=None;m=None
            for row in sorted(wanted,key=lambda r:r['video_path']):
                sid=row['sample_id']
                if sid in cache:continue
                if model is None:model=load_gpu(a.model)
                if row['video_path']!=prev:
                    m=get_media(ds,row);prev=row['video_path']
                say(ds,'已存',len(cache),'本题',sid,m['video_frames'],'帧',m['audio_chunks'],'音频片段')
                raw,tokens=answer(model,row,m)
                rec={k:row[k] for k in ('sample_id','dataset','task_format','has_audio','video_id','question_id','question_type','task_group','split') if k in row}
                rec.update(id=sid,raw_output=raw,tokens=tokens,video_frames=m['video_frames'],audio_chunks=m['audio_chunks'],condition=CONDITION)
                with db:db.execute('INSERT INTO predictions VALUES (?,?)',(sid,json.dumps(rec,ensure_ascii=False)))
                cache[sid]=rec
            save_json(folder/('pilot_raw.json' if a.pilot else 'full_raw.json'),[cache[r['sample_id']] for r in wanted])
            say(ds,'累计保存',len(cache),'/',len(rows),'峰值显存 GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
        db.close()

def wait_gpu(a):
    while True:
        free=int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        say('GPU',a.gpu,'空闲 MiB',free)
        if free>=a.min_free:return
        say('等待 60 秒后再检查，不占用 GPU');time.sleep(60)

def worker(a):
    if a.score:
        for ds in groups(a):finish(ds,a,False)
        return
    check(shutil.which('ffmpeg'),'未找到 ffmpeg')
    check(S20_PATH.is_file(),S20_PATH)
    check(sys.version_info[:2] in [(3,10),(3,11),(3,12)],'请在 sam3 的 Python 3.10–3.12 下运行')
    check('intent' not in groups(a) or INTENT.is_file(),'未找到原版输入 '+str(INTENT))
    for ds in groups(a):
        folder=OUT/ds
        rows=load_inputs(ds,a)
        print('数据可用',ds,flush=True)
        if not a.prepare:
            locked(folder/'inputs.json',rows)
            locked(folder/'selection.json',dict(pilot=[r['sample_id'] for r in pilot(ds,rows)],full=[r['sample_id'] for r in rows]))
    say('项目剩余 GiB',round(shutil.disk_usage(ROOT).free/2**30,1))
    if a.prepare:
        say('已有本地模型',locate_model(a) or '未找到','独立 Python',PY.exists())
        say('准备检查完成，未读标准答案、未加载模型。')
        return
    path=locate_model(a)
    check(path,'未找到本地 MiniCPM-o 4.5。请用 --model 指定已有目录，不重新下载。')
    say('复用本地模型',path)
    if a.setup:setup_env(path)
    check(PY.is_file(),'需先 --setup --pilot')
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(a.gpu),
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONNOUSERSITE='1',TOKENIZERS_PARALLELISM='false',
             PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',HF_MODULES_CACHE=str(OUT/'hf_modules'))
    for k in ['PYTHONPATH','PYTHONHOME']:env.pop(k,None)
    for small in ([True] if a.pilot else [True,False]):
        wait_gpu(a)
        launch([PY,'-B','-u',Path(__file__).resolve(),'--infer','--pilot' if small else '--run',
                '--dataset',a.dataset,'--model',path],env)
        for ds in groups(a):finish(ds,a,small)
    say('PILOT PASS，试跑预测已保存，可用 --run 续跑。' if a.pilot else 'FULL PASS，评分已保存。')

def main():
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    for k in ['prepare','pilot','run','score']:mode.add_argument('--'+k,action='store_true')
    parser.add_argument('--dataset',choices=['intent','nextqa','both'],default='intent')
    parser.add_argument('--setup',action='store_true',help='resume existing venv using local model files only')
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--min-free',type=int,default=30000)
    parser.add_argument('--video-root',type=Path)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--qa',type=Path,default=_thg.INTENT / 'videos/qa.json')
    parser.add_argument('--foreground',action='store_true')
    parser.add_argument('--infer',action='store_true',help=argparse.SUPPRESS)
    a=parser.parse_args()
    if a.infer:return infer(a)
    if a.prepare or a.score:
        check(not a.setup,'--setup 仅配合 --pilot 或 --run 使用')
        os.environ['CUDA_VISIBLE_DEVICES']=''
        return worker(a)
    OUT.mkdir(exist_ok=True,parents=True)
    if not a.foreground:
        check(shutil.which('tmux'),'未找到 tmux')
        if subprocess.run(['tmux','has-session','-t','='+SESSION],capture_output=True).returncode==0:
            say('已有会话',SESSION,'未重复启动');return
        log=OUT/'resume.log';log.touch(exist_ok=True)
        cmd=shlex.join([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--foreground'])
        pipe=cmd+' 2>&1 | tee -a '+shlex.quote(str(log))
        launch(['tmux','new-session','-d','-s',SESSION,'-c',ROOT,'bash -o pipefail -c '+shlex.quote(pipe)])
        say('已创建 tmux 会话',SESSION);print('tail -n 40 -f '+str(log));return
    os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']
    os.environ['CUDA_VISIBLE_DEVICES']=''
    with (OUT/'run.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        say('运行模式',a.dataset,'试跑' if a.pilot else '全量','GPU',a.gpu)
        worker(a)
if __name__=='__main__':main()
