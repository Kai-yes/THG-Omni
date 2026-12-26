# Experiment guide

Run all commands at the repository root. Each stage reads files produced by earlier stages. Preflight checks can require data, models or prior run records. A successful preflight does not create its stage's products. Use a separate output tree for a new run.

## 1. Training inputs and checkpoints

The original split and reviewed training products are external. The main default paths include the following.

- `outputs/sample_lists/all_samples.json`
- `outputs/social_iq/s06_structured_evidence/social_iq_s06_structured_evidence.jsonl`
- `outputs/mer24/s06_v2_emotion_aware_structured_evidence/mer24_s06_v2_emotion_aware_structured_evidence.jsonl`
- The S31I training rows and protocol (`s31i_train.jsonl` and `s31i_protocol_and_freeze.json`).

The Social-IQ and MER24 pipelines are in [scripts/social_iq](../scripts/social_iq/) and [scripts/mer24](../scripts/mer24/). Training stages S23A and S23B prepare deterministic questions and annotation inputs. S31F generates semantic annotations. S31G verifies claims, with the audio option enabled for audiovisual verification. S31H and S31I assemble the verified supervision. Preserve training and development splits and the original review decisions. Never use final test labels to build the graph.

Run the following checks one stage at a time. After a successful check, repeat that command without `--preflight_only` to produce its outputs before proceeding to the next stage.

```bash
python scripts/training/S31M_train_step_matched_task_lora.py --preflight_only
python scripts/training/S31X_build_task_initialized_joint_graph_dataset.py --preflight_only
python scripts/training/S31Y_train_task_initialized_joint_graph_lora.py --preflight_only
```

S31X builds 2,887 examples. These include 1,155 task questions with graph dropout, 866 with matched graphs, 578 graph questions, 144 matched pairs and 144 mismatched pairs. S31Y merges Task-LoRA before training the joint adapter for one epoch with 181 optimizer updates. S16, S17 and S25 contain shared training routines.

To use existing adapters, supply the S31Y run directory under `outputs/training/s31y_task_initialized_joint_graph_lora_v1/` including `summary.json`, `task_initialization_provenance.json` and the two referenced adapter directories. The inference runners check local paths and adapter hashes. Moving the run may require regenerating local path records and verifying the same files. Do not load the joint adapter directly on an unadapted backbone.

## 2. NExT-QA

Use the test split with 8,564 questions from 1,000 videos. The CSV adapter accepts columns `video` (filename stem), `qid`, `type`, `question`, `a0` through `a4`, and optional zero-based `answer`. Supply `sample_id` or keep the original row order. The adapter checks the trimmed question text against the index and writes answers separately. If the ID or question checks fail, resolve the split or ordering discrepancy before continuing.

```bash
python tools/prepare_nextqa.py --csv /path/to/test.csv --videos /path/to/videos
python tools/prepare_nextqa.py --csv /path/to/test.csv --videos /path/to/videos --previews
python scripts/nextqa/S00_extract_nextqa_audio.py
```

The second command creates silent 2 FPS previews for the S04 contact sheets. Skip either preparation command if you already have the corresponding files. These helpers cannot guarantee identical video encoding to earlier caches.

```bash
python scripts/nextqa/S03_build_nextqa_scene_graph.py --stage all --output outputs/nextqa/s03_scene_graph_test_8564
python scripts/nextqa/S04_prepare_nextqa_positive_annotation.py --s18 outputs/nextqa/s00_frozen_manifest/nextqa_test_8564.json --graph_root outputs/nextqa/s03_scene_graph_test_8564/graphs --output outputs/nextqa/s04_positive_annotation_test_1000
python scripts/nextqa/S05_run_nextqa_qwen3vl_annotation.py
python scripts/nextqa/S06_build_nextqa_predicted_graphs.py
```

The main S06 script writes `outputs/nextqa/s06_predicted_graph_test_8564/`. The separate [reference-link diagnostic](../scripts/nextqa/S06_reference_linked_diagnostic.py) reads prior graphs and additional identity assessments. Its output is for analysis only.

With the main graphs and adapters in place, run the matched condition and score its saved answers.

```bash
python run_thg_nextqa_identity_temporal.py --condition thg_matched_graph --preflight_only
python run_thg_nextqa_identity_temporal.py --condition thg_matched_graph
python run_thg_nextqa_identity_temporal.py --condition thg_matched_graph --score_only
```

Use the same runner with `thg_wo_identity` and `thg_wo_temporal` for field removal. For the other conditions, run the following commands and repeat each with `--score_only` to score saved predictions. Scoring requires local reference answers.

```bash
python run_thg_nextqa_graph_controls.py --condition thg_no_graph
python run_thg_nextqa_graph_controls.py --condition thg_shuffled_graph
python run_thg_nextqa_plaintext.py
```

## 3. IntentBench

Supply the original inference-safe list at `outputs/intentbench/s18_frozen_manifest/intentbench_s18_inference_safe_2689.json`. Preserve the 2,689 unique sample IDs, original row indices, source labels, question, options and resolvable media paths. Omit answers and solutions. The original S18 export is not bundled. The separate local QA file is used for scoring.

Use the explicit aligned mode for the paper evaluation. It excludes `IntentBench_002675` before video processing. The original unfiltered S19 mode expects 633 videos and is incompatible with the 632-video S31P inputs. S19 and S31R generate coverage records for the new run. These records have their own schema versions.

```bash
python scripts/intentbench/S19_build_intentbench_scene_graph.py --stage all --aligned
python scripts/intentbench/S31P_prepare_intentbench_positive_annotation.py
python scripts/intentbench/S31Q_run_qwen3vl_positive_annotation.py
```

If any annotations remain invalid, inspect the S31Q outputs and use the S31Q2 retry stage before merging. S31AC checks both graph sets, even for a single inference condition.

```bash
python scripts/intentbench/S31R_build_predicted_intentbench_graphs.py
python scripts/intentbench/S31V_build_shuffled_graph_control.py
python scripts/intentbench/S31AC_run_full_predicted_graph_inference.py --graph_condition correct_graph
python scripts/intentbench/S31AC_run_full_predicted_graph_inference.py --graph_condition shuffled_graph
python scripts/intentbench/S31AE_run_final_model_no_graph.py --graph_condition no_graph
```

For a new run, score one saved prediction file at a time.

```bash
python tools/score_intentbench.py outputs/intentbench/s31ac_full_predicted_graph_inference_v1/formal_v1/s31y_correct_graph_2688.json
```

The overall score weights Social-IQ accuracy, EMER sample F1 and MDPE accuracy by 2,356, 133 and 199 questions respectively. Invalid predictions receive zero. Check the printed QA hash comparison before comparing scores with the historical run. The original frozen scorers may also require exact artifact hashes and archived baseline files.

## 4. Additional analyses

- **Group index.** [nextqa_groups.csv](../metadata/nextqa_groups.csv) contains sample IDs, provisional question-text labels, review status and SHA-256 digests of stripped UTF-8 question text. The labels were assistant-assisted and may overlap. The index contains no raw questions or answer keys. The label-only check does not measure accuracy.
- **Training format.** The 874-question comparison uses a previously studied subset of 100 videos and one training seed. The Text-SFT control matches examples and optimizer steps. Evidence token counts can differ. Keep this subset separate from full-test estimates.
- **Identity and temporal review.** The original human labels, track images, one-second window outputs and cached model responses are external. With these records present, run `python thg_table9_recall.py` and then `python thg_coverage_groups.py /path/to/claims.csv` using the printed CSV path. Report the two rounds separately. Temporal recall divides overlap duration by annotated duration. Temporal IoU divides overlap by union duration. Merge overlapping intervals within each set before measuring duration. Zero, intermediate and unit recall define none, partial and full coverage. Mean tIoU is conditional on each group. Group membership may change across selection methods. Positive windows are a post hoc diagnostic and do not change the graphs used for QA.
- **MER24.** S09 and S10 under scripts/mer24 compare questions and options with and without graph evidence while withholding source audio and video. Historical scorers require their frozen references.

## 5. Portability changes

This snapshot separates the original graph builder from a later identity-link diagnostic, exposes common paths, adds aligned IntentBench preparation and includes CPU examples, tests and local data adapters. The MiniCPM-o 4.5 wrapper uses its own IntentBench scoring path to avoid a HumanOmniV2 condition check. The grouping tool reads a reduced index. These changes have been checked offline. Full training, third-party baseline setups and complete benchmark runs still require validation on a configured GPU host.
