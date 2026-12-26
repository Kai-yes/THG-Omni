# THG-Omni

**Traceable Human-Centric Graph Supervision for Video Reasoning**

THG-Omni connects descriptions of people, actions and interactions to participant tracks and time intervals in a video. A reader can inspect which people a claim refers to and when the evidence occurs. A track link can still be wrong, and the evaluation measures this separately from semantic support.

## Try the pipeline on CPU

Use Python 3.12 from the repository root. These commands need only the standard library. They do not download models or launch training.

```bash
python -B tools/demo.py
python -B -m unittest discover -s tests -v
python -B score_nextqa_human_groups.py --labels-only
```

The demo uses synthetic tracks and a synthetic claim to show how the code builds spatial relations, represents evidence, removes selected fields and measures temporal overlap. The tests exercise the same helpers used by the experiment scripts. The label check reads the included group index. It should report 8,526 eligible questions and 38 uncertain questions. A question may belong to several groups.

## Method

1. **Ground people.** Question-derived prompts guide SAM 3. Detections across sampled frames form tracks. Shared observations yield geometric and temporal relations.
2. **Describe events.** Qwen3-VL generates semantic claims from visual evidence and candidate identifiers. During training, HumanOmniV2 checks claims using video and available audio. The main test graphs use predicted claims directly.
3. **Train the reasoning model.** Merge the answer-supervised Task-LoRA adapter into Qwen2.5-Omni-7B. Train a second adapter on task questions, verified graph questions and video–graph matching examples.
4. **Evaluate evidence use.** Keep the reasoning checkpoint fixed and vary the graph supplied with the source media. Evaluate human review, identity resolution and temporal coverage separately.

## Experiments

| Question | Entry points |
| --- | --- |
| How are training examples and adapters built? | [Training stages](scripts/training/) · S31M, S31X and S31Y |
| How is IntentBench evaluated? | [IntentBench stages](scripts/intentbench/) · S19, S31P–R, S31V, S31AC and S31AE |
| How are NExT-QA graphs built? | [NExT-QA stages](scripts/nextqa/) · S00 and S03–S06 |
| Do identity and time fields matter? | [Field removal](run_thg_nextqa_identity_temporal.py) · [Graph controls](run_thg_nextqa_graph_controls.py) · [Sentences](run_thg_nextqa_plaintext.py) |
| Does the training format matter? | [Crossed inputs](thg_cross874.py) · [Text-SFT](thg_text_sft.py) |
| Does filtering test claims help? | [Paired filtering](thg_filter_pair.py) |
| How are evidence links and intervals assessed? | [Human review](thg_review150.py) · [Temporal recall](thg_table9_recall.py) · [Coverage groups](thg_coverage_groups.py) |

See the [environment notes](environments/README.md) and [experiment guide](docs/reproduction.md) for required inputs, stage order and scoring conventions. Run commands from the repository root. The numbered names are retained because later stages import earlier modules.

## Scope of this snapshot

This repository contains research code, an ID-based question group index and synthetic tests. The dataset media, questions, answers, individual human reviews, model weights, trained adapters, original training splits, frozen IntentBench manifest and model outputs are external inputs. Some historical analyses also require intermediate files from the original runs. The CPU checks do not reproduce benchmark scores. Full training and inference have not been rerun from this snapshot.

Obtain data, model weights and external implementations from their respective providers under the applicable terms. No third-party model or dataset is bundled.
