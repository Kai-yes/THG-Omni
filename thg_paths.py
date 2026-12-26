"""Local resource defaults. Set THG_* before starting a stage. No I/O on import."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def resource(key, default):
    value = os.environ.get('THG_' + key)
    return Path(value).expanduser().resolve() if value else default

MODELS = resource('MODELS', ROOT / 'checkpoints')
OMNI = resource('OMNI', MODELS / 'Qwen2.5-Omni-7B')
VL = resource('VL', MODELS / 'Qwen3-VL-8B-Instruct')
HUMAN = resource('HUMAN', MODELS / 'HumanOmniV2')
SAM = resource('SAM', MODELS / 'SAM3' / 'sam3.pt')
INTENT = resource('INTENT', ROOT / 'datasets' / 'IntentBench')
SAM_SOURCE = resource('SAM_SOURCE', ROOT / 'external' / 'sam3')
CLIP_SOURCE = resource('CLIP_SOURCE', ROOT / 'external' / 'CLIP')
VIDEOLLAMA = resource('VIDEOLLAMA', ROOT / 'external' / 'VideoLLaMA2')
VITA = resource('VITA', ROOT / 'external' / 'VITA')
LLAVA = resource('LLAVA', MODELS / 'LLaVA-NeXT-Video-7B-hf')
PYTHON = resource('PYTHON', Path(sys.executable))
