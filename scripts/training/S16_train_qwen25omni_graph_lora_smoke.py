#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
S16 — Qwen2.5-Omni Graph-LoRA engineering smoke test

Training samples:
    8 Social-IQ + 8 EMER/MER24

Input:
    video + optional audio + question + options
    + whitelisted structured visual evidence

Target:
    normalized answer option letters only

Scientific-integrity rules:
    - IntentBench test file is never loaded.
    - solution is never used.
    - answer/final_answer are used only as assistant targets.
    - structured_evidence_text is not used.
    - question-side semantic reformulations are not exposed.
    - visual/audio encoders remain frozen.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import argparse
import gc
import hashlib
import json
import random
import re
from pathlib import Path

import av
import torch

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
)

from qwen_omni_utils import process_mm_info

from transformers import (
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
)


# =============================================================================
# FROZEN PATHS
# =============================================================================

ROOT = _thg.ROOT

DEFAULT_MODEL_PATH = _thg.OMNI

DEFAULT_SAMPLE_PATH = (
    ROOT
    / "outputs/sample_lists/all_samples.json"
)

DEFAULT_SOCIAL_S06_PATH = (
    ROOT
    / "outputs/social_iq/"
      "s06_structured_evidence/"
      "social_iq_s06_structured_evidence.jsonl"
)

DEFAULT_MER_S06_PATH = (
    ROOT
    / "outputs/mer24/"
      "s06_v2_emotion_aware_structured_evidence/"
      "mer24_s06_v2_emotion_aware_structured_evidence.jsonl"
)

DEFAULT_OUTPUT_DIR = (
    ROOT
    / "outputs/training/"
      "s16_graph_lora_smoke"
)


# =============================================================================
# FROZEN TRAINING PROTOCOL
# =============================================================================

SEED = 42

SOCIAL_SMOKE_SAMPLES = 8
MER_SMOKE_SAMPLES = 8

VIDEO_FPS = 0.25
VIDEO_MIN_PIXELS = 28 * 28
VIDEO_MAX_PIXELS = 196 * 196

LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.0
GRADIENT_ACCUMULATION_STEPS = 4
MAX_GRAD_NORM = 1.0

MAX_GRAPH_CHARACTERS = 12000

OPTION_LABELS = tuple("ABCDEF")

SYSTEM_PROMPT = """
You are a video understanding assistant.

Analyze the provided video, audio, question, options, and auxiliary
structured visual evidence carefully.

The structured evidence is uncertain supporting evidence. Prefer the
original video and audio whenever the auxiliary evidence is ambiguous.

Return only the selected option letter or letters from A to F.
If multiple options are correct, separate them with commas.
Do not provide explanations.
""".strip()


# =============================================================================
# GENERAL IO
# =============================================================================

def load_json(path):
    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def load_jsonl(path):
    rows = []

    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(
                    json.loads(line)
                )

            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSONL line {line_number} "
                    f"in {path}: {exc}"
                ) from exc

    return rows


def atomic_save_json(path, obj):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = Path(
        str(path) + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            obj,
            file,
            ensure_ascii=False,
            indent=2,
        )

    temporary_path.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


# =============================================================================
# ANSWER NORMALIZATION
# =============================================================================

def normalize_answer(value):
    """
    Accept only an option-letter set such as:
        B
        B,C
        C, D
        A C E F

    Returns:
        "B,C"
    """

    if isinstance(value, list):
        parts = [
            str(item).strip().upper()
            for item in value
        ]

    else:
        text = str(value or "").strip().upper()

        full_match = re.fullmatch(
            r"\s*"
            r"([A-F])"
            r"(?:\s*[,;/&+\s]\s*([A-F]))?"
            r"(?:\s*[,;/&+\s]\s*([A-F]))?"
            r"(?:\s*[,;/&+\s]\s*([A-F]))?"
            r"(?:\s*[,;/&+\s]\s*([A-F]))?"
            r"(?:\s*[,;/&+\s]\s*([A-F]))?"
            r"\s*",
            text,
        )

        if not full_match:
            raise RuntimeError(
                "Training answer is not a clean A-F option set."
            )

        parts = [
            group
            for group in full_match.groups()
            if group
        ]

    invalid = [
        item
        for item in parts
        if item not in OPTION_LABELS
    ]

    if invalid:
        raise RuntimeError(
            f"Invalid option labels: {invalid}"
        )

    normalized = sorted(set(parts))

    if not normalized:
        raise RuntimeError(
            "Empty training answer."
        )

    return ",".join(normalized)


# =============================================================================
# STRUCTURED EVIDENCE
# =============================================================================

SOCIAL_GRAPH_FIELDS = (
    "evidence_status",
    "visual_nodes",
    "referent_grounding",
    "referent_pair_geometry",
)

MER_GRAPH_FIELDS = (
    "evidence_status",
    "visual_nodes",
    "referent_grounding",
    "temporal_affective_nodes",
    "person_pair_geometry",
)


def validate_scientific_integrity(row):
    integrity = row.get(
        "scientific_integrity",
        {},
    )

    if not isinstance(integrity, dict):
        return

    forbidden_true_flags = [
        "answer_used",
        "clean_list_used",
        "correctness_used",
        "final_answer_used",
        "options_used",
        "prediction_used",
        "solution_used",
    ]

    violations = [
        key
        for key in forbidden_true_flags
        if integrity.get(key) is True
    ]

    if violations:
        raise RuntimeError(
            f"Unsafe S06 evidence for "
            f"{row.get('sample_id')}: {violations}"
        )


def build_graph_text(row, dataset_name):
    """
    Serialize only whitelisted visual structures.

    Deliberately excludes:
        question
        requested_semantics
        query_structure
        structured_evidence_text
        scientific_integrity
        protocol
    """

    validate_scientific_integrity(row)

    if dataset_name == "social_iq":
        allowed_fields = SOCIAL_GRAPH_FIELDS

    elif dataset_name == "mer24":
        allowed_fields = MER_GRAPH_FIELDS

    else:
        raise RuntimeError(
            f"Unsupported dataset: {dataset_name}"
        )

    graph = {
        key: row.get(key)
        for key in allowed_fields
    }

    graph_text = json.dumps(
        graph,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )

    if len(graph_text) > MAX_GRAPH_CHARACTERS:
        graph_text = (
            graph_text[:MAX_GRAPH_CHARACTERS]
            + "\n[TRUNCATED]"
        )

    return (
        "Auxiliary structured visual evidence:\n"
        + graph_text
    )


# =============================================================================
# VIDEO AND PROMPT
# =============================================================================

def check_video_has_audio(video_path):
    try:
        container = av.open(str(video_path))

        try:
            return any(
                stream.type == "audio"
                for stream in container.streams
            )

        finally:
            container.close()

    except Exception:
        return False


def format_options(options):
    if not isinstance(options, list):
        raise RuntimeError(
            "Options must be a list."
        )

    lines = []

    for index, option in enumerate(options):
        if index >= len(OPTION_LABELS):
            raise RuntimeError(
                "More than six options are not supported."
            )

        label = OPTION_LABELS[index]
        text = str(option).strip()

        # Avoid producing "A. A. option".
        if re.match(
            rf"^\s*{label}\s*[\.\):\-]",
            text,
            flags=re.IGNORECASE,
        ):
            lines.append(text)
        else:
            lines.append(
                f"{label}. {text}"
            )

    return "\n".join(lines)


def build_user_text(sample, graph_text):
    return (
        "Question:\n"
        f"{sample['problem']}\n\n"
        "Options:\n"
        f"{format_options(sample['options'])}\n\n"
        f"{graph_text}\n\n"
        "Select all correct options. "
        "Return only the selected option letter or letters "
        "from A to F. "
        "If multiple options are correct, separate them "
        "with commas. Do not provide explanations."
    )


def build_messages(
    sample,
    graph_text,
    include_answer=False,
):
    video_path = Path(
        sample["video_path"]
    )

    if not video_path.exists():
        raise FileNotFoundError(
            str(video_path)
        )

    content = [
        {
            "type": "video",
            "video": str(video_path),
            "fps": VIDEO_FPS,
            "min_pixels": VIDEO_MIN_PIXELS,
            "max_pixels": VIDEO_MAX_PIXELS,
        }
    ]

    has_audio = check_video_has_audio(
        video_path
    )

    if has_audio:
        content.append({
            "type": "audio",
            "audio": str(video_path),
        })

    content.append({
        "type": "text",
        "text": build_user_text(
            sample,
            graph_text,
        ),
    })

    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                }
            ],
        },
        {
            "role": "user",
            "content": content,
        },
    ]

    if include_answer:
        messages.append({
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": sample["target_answer"],
                }
            ],
        })

    return messages, has_audio


# =============================================================================
# LABEL MASKING
# =============================================================================

def find_last_subsequence(sequence, subsequence):
    if not subsequence:
        return None

    last_start = (
        len(sequence)
        - len(subsequence)
    )

    for start in range(
        last_start,
        -1,
        -1,
    ):
        if (
            sequence[
                start:start + len(subsequence)
            ]
            == subsequence
        ):
            return start

    return None


def build_labels(
    input_ids,
    tokenizer,
    target_answer,
):
    """
    Mask the full prompt and supervise only:
        answer tokens + following chat end tokens.
    """

    sequence = (
        input_ids[0]
        .detach()
        .cpu()
        .tolist()
    )

    answer_candidates = [
        target_answer,
        " " + target_answer,
        "\n" + target_answer,
    ]

    found_start = None

    for candidate in answer_candidates:
        candidate_ids = tokenizer(
            candidate,
            add_special_tokens=False,
        ).input_ids

        start = find_last_subsequence(
            sequence,
            candidate_ids,
        )

        if start is not None:
            # For leading whitespace/newline variants, begin at
            # the actual answer letter when possible.
            bare_ids = tokenizer(
                target_answer,
                add_special_tokens=False,
            ).input_ids

            bare_start = find_last_subsequence(
                sequence,
                bare_ids,
            )

            found_start = (
                bare_start
                if bare_start is not None
                else start
            )
            break

    if found_start is None:
        raise RuntimeError(
            "Could not locate assistant answer tokens "
            "inside the encoded conversation."
        )

    labels = torch.full_like(
        input_ids,
        fill_value=-100,
    )

    labels[
        :,
        found_start:
    ] = input_ids[
        :,
        found_start:
    ]

    supervised_tokens = int(
        (labels != -100).sum().item()
    )

    if supervised_tokens <= 0:
        raise RuntimeError(
            "No supervised answer tokens."
        )

    return labels, supervised_tokens


# =============================================================================
# DATA PREPARATION
# =============================================================================

def index_by_sample_id(rows, name):
    result = {}

    for row in rows:
        sample_id = row.get(
            "sample_id"
        )

        if not sample_id:
            raise RuntimeError(
                f"Missing sample_id in {name}."
            )

        if sample_id in result:
            raise RuntimeError(
                f"Duplicate sample_id in {name}: "
                f"{sample_id}"
            )

        result[sample_id] = row

    return result


def prepare_smoke_samples(
    all_samples,
    social_index,
    mer_index,
):
    social_samples = []
    mer_samples = []

    for row in all_samples:
        sample_id = row.get(
            "sample_id"
        )

        if sample_id in social_index:
            dataset_name = "social_iq"
            evidence_row = social_index[
                sample_id
            ]

        elif sample_id in mer_index:
            dataset_name = "mer24"
            evidence_row = mer_index[
                sample_id
            ]

        else:
            raise RuntimeError(
                f"No S06 evidence for {sample_id}"
            )

        if (
            sample_id in social_index
            and sample_id in mer_index
        ):
            raise RuntimeError(
                f"Ambiguous dataset for {sample_id}"
            )

        # The canonical annotation field contains clean option
        # letters. final_answer may contain verbose rewritten text
        # and must not be used as the classification target.
        target_value = row.get("answer")

        prepared = {
            "sample_id": sample_id,
            "dataset_name": dataset_name,
            "problem": row["problem"],
            "options": row["options"],
            "video_path": row["video_path"],
            "target_answer": normalize_answer(
                target_value
            ),
            "graph_text": build_graph_text(
                evidence_row,
                dataset_name,
            ),
        }

        if dataset_name == "social_iq":
            social_samples.append(prepared)
        else:
            mer_samples.append(prepared)

    if len(social_samples) != 2737:
        raise RuntimeError(
            f"Expected 2737 Social-IQ samples, "
            f"found {len(social_samples)}."
        )

    if len(mer_samples) != 150:
        raise RuntimeError(
            f"Expected 150 MER24 samples, "
            f"found {len(mer_samples)}."
        )

    random_generator = random.Random(
        SEED
    )

    selected_social = random_generator.sample(
        social_samples,
        SOCIAL_SMOKE_SAMPLES,
    )

    selected_mer = random_generator.sample(
        mer_samples,
        MER_SMOKE_SAMPLES,
    )

    selected = (
        selected_social
        + selected_mer
    )

    random_generator.shuffle(
        selected
    )

    return selected


# =============================================================================
# MODEL
# =============================================================================

def load_graph_lora_model(model_path):
    model = (
        Qwen2_5OmniThinkerForConditionalGeneration
        .from_pretrained(
            str(model_path),
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
            local_files_only=True,
        )
    )

    projection_suffixes = (
        ".q_proj",
        ".k_proj",
        ".v_proj",
        ".o_proj",
    )

    language_targets = [
        name
        for name, _ in model.named_modules()
        if (
            name.endswith(
                projection_suffixes
            )
            and ".layers." in name
            and "visual" not in name.lower()
            and "vision" not in name.lower()
            and "audio" not in name.lower()
        )
    ]

    if len(language_targets) != 112:
        raise RuntimeError(
            f"Expected 112 language projection "
            f"modules, found {len(language_targets)}."
        )

    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=language_targets,
    )

    model = get_peft_model(
        model,
        lora_config,
    )

    model.config.use_cache = False

    if hasattr(
        model,
        "gradient_checkpointing_enable",
    ):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False,
            }
        )

    if hasattr(
        model,
        "enable_input_require_grads",
    ):
        model.enable_input_require_grads()

    forbidden_trainable = []
    non_lora_trainable = []

    for name, parameter in (
        model.named_parameters()
    ):
        if not parameter.requires_grad:
            continue

        lower = name.lower()

        if any(
            word in lower
            for word in [
                "visual",
                "vision",
                "audio",
            ]
        ):
            forbidden_trainable.append(
                name
            )

        if "lora_" not in lower:
            non_lora_trainable.append(
                name
            )

    if forbidden_trainable:
        raise RuntimeError(
            "Forbidden encoder parameters are "
            f"trainable: {forbidden_trainable[:5]}"
        )

    if non_lora_trainable:
        raise RuntimeError(
            "Non-LoRA parameters are trainable: "
            f"{non_lora_trainable[:5]}"
        )

    model.print_trainable_parameters()

    return model


# =============================================================================
# PROCESSOR
# =============================================================================

def encode_training_sample(
    processor,
    sample,
    device,
    model_dtype,
):
    full_messages, has_audio = (
        build_messages(
            sample,
            sample["graph_text"],
            include_answer=True,
        )
    )

    audios, images, videos = (
        process_mm_info(
            full_messages,
            use_audio_in_video=False,
        )
    )

    full_text = (
        processor.apply_chat_template(
            [full_messages],
            tokenize=False,
            add_generation_prompt=False,
        )
    )

    inputs = processor(
        text=full_text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False,
    )

    moved = {}

    for key, value in inputs.items():
        if not torch.is_tensor(value):
            moved[key] = value
            continue

        value = value.to(
            device=device
        )

        if value.is_floating_point():
            value = value.to(
                dtype=model_dtype
            )

        moved[key] = value

    labels, supervised_tokens = (
        build_labels(
            moved["input_ids"],
            processor.tokenizer,
            sample["target_answer"],
        )
    )

    moved["labels"] = labels

    return (
        moved,
        has_audio,
        supervised_tokens,
    )


# =============================================================================
# TRAINING
# =============================================================================

def train(args):
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available."
        )

    free_bytes, total_bytes = (
        torch.cuda.mem_get_info()
    )

    free_gib = free_bytes / 1024**3

    print("=" * 100)
    print("S16 — GRAPH-LORA SMOKE")
    print("=" * 100)
    print(
        "GPU:",
        torch.cuda.get_device_name(0),
    )
    print(
        "Initial free memory:",
        f"{free_gib:.2f} GiB",
    )
    print(
        "Total memory:",
        f"{total_bytes / 1024**3:.2f} GiB",
    )

    if (
        free_gib < args.minimum_free_gib
        and not args.allow_low_memory
    ):
        raise RuntimeError(
            f"Only {free_gib:.2f} GiB is free. "
            f"At least {args.minimum_free_gib:.2f} "
            "GiB is required. Use another GPU."
        )

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_samples = load_json(
        args.sample_path
    )

    social_rows = load_jsonl(
        args.social_s06_path
    )

    mer_rows = load_jsonl(
        args.mer_s06_path
    )

    if len(all_samples) != 2887:
        raise RuntimeError(
            f"Expected 2887 samples, "
            f"found {len(all_samples)}."
        )

    social_index = index_by_sample_id(
        social_rows,
        "Social-IQ S06",
    )

    mer_index = index_by_sample_id(
        mer_rows,
        "MER24 S06-v2",
    )

    smoke_samples = (
        prepare_smoke_samples(
            all_samples,
            social_index,
            mer_index,
        )
    )

    safe_manifest = [
        {
            "sample_id":
                sample["sample_id"],

            "dataset":
                sample["dataset_name"],

            "video_exists":
                Path(
                    sample["video_path"]
                ).exists(),

            "graph_characters":
                len(
                    sample["graph_text"]
                ),

            "target_sha256":
                hashlib.sha256(
                    sample[
                        "target_answer"
                    ].encode("utf-8")
                ).hexdigest(),
        }
        for sample in smoke_samples
    ]

    atomic_save_json(
        output_dir
        / "smoke_manifest_safe.json",
        safe_manifest,
    )

    processor = (
        Qwen2_5OmniProcessor
        .from_pretrained(
            str(args.model_path),
            local_files_only=True,
        )
    )

    model = load_graph_lora_model(
        args.model_path
    )

    device = next(
        parameter.device
        for parameter in model.parameters()
    )

    model_dtype = next(
        parameter.dtype
        for parameter in model.parameters()
        if parameter.is_floating_point()
    )

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    model.train()
    optimizer.zero_grad(
        set_to_none=True
    )

    training_log = []
    optimizer_steps = 0

    for sample_index, sample in enumerate(
        smoke_samples,
        start=1,
    ):
        try:
            inputs, has_audio, supervised_tokens = (
                encode_training_sample(
                    processor,
                    sample,
                    device,
                    model_dtype,
                )
            )

            outputs = model(
                **inputs,
                use_cache=False,
            )

            raw_loss = outputs.loss

            if raw_loss is None:
                raise RuntimeError(
                    "Model returned no loss."
                )

            if not torch.isfinite(raw_loss):
                raise RuntimeError(
                    f"Non-finite loss: "
                    f"{raw_loss.item()}"
                )

            scaled_loss = (
                raw_loss
                / GRADIENT_ACCUMULATION_STEPS
            )

            scaled_loss.backward()

            should_step = (
                sample_index
                % GRADIENT_ACCUMULATION_STEPS
                == 0
            )

            gradient_norm = None

            if should_step:
                gradient_norm = (
                    torch.nn.utils
                    .clip_grad_norm_(
                        trainable_parameters,
                        MAX_GRAD_NORM,
                    )
                )

                if not torch.isfinite(
                    gradient_norm
                ):
                    raise RuntimeError(
                        "Non-finite gradient norm."
                    )

                optimizer.step()

                optimizer.zero_grad(
                    set_to_none=True
                )

                optimizer_steps += 1

            allocated_gib = (
                torch.cuda
                .memory_allocated(0)
                / 1024**3
            )

            peak_gib = (
                torch.cuda
                .max_memory_allocated(0)
                / 1024**3
            )

            record = {
                "sample_index":
                    sample_index,

                "sample_id":
                    sample["sample_id"],

                "dataset":
                    sample["dataset_name"],

                "has_audio":
                    has_audio,

                "loss":
                    float(
                        raw_loss
                        .detach()
                        .float()
                        .cpu()
                        .item()
                    ),

                "supervised_tokens":
                    supervised_tokens,

                "optimizer_step":
                    optimizer_steps,

                "optimizer_stepped":
                    should_step,

                "gradient_norm":
                    (
                        float(
                            gradient_norm
                            .detach()
                            .float()
                            .cpu()
                            .item()
                        )
                        if gradient_norm
                        is not None
                        else None
                    ),

                "allocated_gib":
                    allocated_gib,

                "peak_allocated_gib":
                    peak_gib,
            }

            training_log.append(record)

            atomic_save_json(
                output_dir
                / "training_log.json",
                training_log,
            )

            print(
                f"[{sample_index:02d}/"
                f"{len(smoke_samples):02d}] "
                f"{sample['dataset_name']} | "
                f"loss={record['loss']:.6f} | "
                f"supervised_tokens="
                f"{supervised_tokens} | "
                f"optimizer_steps="
                f"{optimizer_steps} | "
                f"allocated="
                f"{allocated_gib:.2f} GiB | "
                f"peak={peak_gib:.2f} GiB"
            )

            del inputs
            del outputs
            del raw_loss
            del scaled_loss

            gc.collect()
            torch.cuda.empty_cache()

        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()

            atomic_save_json(
                output_dir
                / "training_log.json",
                training_log,
            )

            raise RuntimeError(
                "CUDA OOM during Graph-LoRA smoke. "
                "Use a GPU with more free memory. "
                "Do not change the frozen protocol "
                "based on test accuracy."
            )

    if optimizer_steps != 4:
        raise RuntimeError(
            f"Expected 4 optimizer steps, "
            f"got {optimizer_steps}."
        )

    adapter_dir = (
        output_dir
        / "adapter"
    )

    model.save_pretrained(
        adapter_dir
    )

    processor.save_pretrained(
        output_dir
        / "processor"
    )

    summary = {
        "status": "PASS",
        "protocol": {
            "seed": SEED,
            "social_samples":
                SOCIAL_SMOKE_SAMPLES,
            "mer_samples":
                MER_SMOKE_SAMPLES,
            "lora_rank":
                LORA_RANK,
            "lora_alpha":
                LORA_ALPHA,
            "lora_dropout":
                LORA_DROPOUT,
            "learning_rate":
                LEARNING_RATE,
            "gradient_accumulation_steps":
                GRADIENT_ACCUMULATION_STEPS,
            "optimizer_steps":
                optimizer_steps,
            "video_fps":
                VIDEO_FPS,
            "video_min_pixels":
                VIDEO_MIN_PIXELS,
            "video_max_pixels":
                VIDEO_MAX_PIXELS,
            "target":
                "normalized option letters only",
            "solution_used":
                False,
            "intentbench_test_used":
                False,
            "structured_evidence_text_used":
                False,
        },
        "input_hashes": {
            "all_samples":
                file_sha256(
                    args.sample_path
                ),
            "social_s06":
                file_sha256(
                    args.social_s06_path
                ),
            "mer_s06_v2":
                file_sha256(
                    args.mer_s06_path
                ),
        },
        "samples_completed":
            len(training_log),
        "adapter_output":
            str(adapter_dir),
    }

    atomic_save_json(
        output_dir
        / "summary.json",
        summary,
    )

    print("=" * 100)
    print("S16 GRAPH-LORA SMOKE FINISHED")
    print("=" * 100)
    print("Samples:", len(training_log))
    print("Optimizer steps:", optimizer_steps)
    print("IntentBench test used: NO")
    print("Solution used: NO")
    print("Visual/audio encoders trained: NO")
    print("Output:", output_dir)
    print("[PASS] Adapter saved.")
    print("=" * 100)


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
    )

    parser.add_argument(
        "--sample_path",
        type=Path,
        default=DEFAULT_SAMPLE_PATH,
    )

    parser.add_argument(
        "--social_s06_path",
        type=Path,
        default=DEFAULT_SOCIAL_S06_PATH,
    )

    parser.add_argument(
        "--mer_s06_path",
        type=Path,
        default=DEFAULT_MER_S06_PATH,
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--minimum_free_gib",
        type=float,
        default=35.0,
    )

    parser.add_argument(
        "--allow_low_memory",
        action="store_true",
    )

    return parser.parse_args()


if __name__ == "__main__":
    train(
        parse_args()
    )
