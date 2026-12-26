# Environment and local resources

The demo and tests use only Python 3.12. Full experiments use Linux, an NVIDIA GPU and FFmpeg with ffprobe. The original environment report recorded Python 3.12.13, torch 2.10.0+cu128 and torchvision 0.25.0+cu128. The following is a starting point for a similar system. The complete install has not been tested in a clean GPU environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
ffmpeg -version
ffprobe -version
```

The pinned Python packages follow the reported core environment. The versions of av, scipy and tqdm were unavailable. For grounding, install a compatible SAM 3 checkout with its dependencies separately. The recorded sam3 package version was 0.1.0. Keep a separate environment for grounding if dependency constraints differ.

## Local paths

[thg_paths.py](../thg_paths.py) resolves common resources when each process starts. Set an absolute path in the environment to override a default. Shell variables set with export apply to subsequent processes in the same terminal.

| Variable | Default relative to repository | Resource |
| --- | --- | --- |
| THG_MODELS | checkpoints | Parent of default checkpoint directories |
| THG_OMNI | checkpoints/Qwen2.5-Omni-7B | Reasoning backbone |
| THG_VL | checkpoints/Qwen3-VL-8B-Instruct | Semantic annotator |
| THG_HUMAN | checkpoints/HumanOmniV2 | Training verifier |
| THG_SAM | checkpoints/SAM3/sam3.pt | Checkpoint file |
| THG_SAM_SOURCE | external/sam3 | SAM 3 checkout |
| THG_INTENT | datasets/IntentBench | Contains videos/qa.json for scoring |
| THG_CLIP_SOURCE | external/CLIP | CLIP checkout for descriptor stages |
| THG_PYTHON | Current Python executable | Interpreter for selected wrappers |

For example, set only the variables you need.

```bash
export THG_MODELS=/path/to/checkpoints
export THG_SAM=/path/to/sam3.pt
export THG_INTENT=/path/to/IntentBench
```

Individual scripts may have additional path arguments, fixed output directories or separate model discovery logic. Check each stage before launching it. Preserve the paths referenced by local run records. Start in a fresh checkout to avoid mixing cached outputs from different runs.

## Additional environments

Baseline runners use their own dependencies. In particular, the MiniCPM-o 4.5 wrapper uses an isolated interpreter and an older Transformers stack. VideoLLaMA 2, VITA and Ola require their respective implementations. Some stages import torchaudio, pytorchvideo, CLIP or Whisper. These are outside the core installation.

Some optional wrappers can download weights or install dependencies. The original environment included ModelScope 1.40.3. Review model source, third-party code and paths before using the wrappers. The offline tests do not invoke them.
