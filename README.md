# THG-Omni

**Traceable Human-Centric Graph Supervision for Video Reasoning**

This repository provides the official implementation of THG-Omni. The framework links actions, emotions and interactions to participant tracks and time intervals so that readers can inspect who was involved and when the evidence appeared.

[![THG-Omni combines SAM 3 tracks and Qwen3-VL claims in a video graph. An audiovisual verifier checks training claims. At inference, the model uses predicted graphs alongside the source media.](THG-Omni-README/thg-omni-overview.png)](THG-Omni-README/thg-omni-overview.png)

*Figure 2 from the paper. In the example, the graph links digging to the man and holding a shovel to the woman. Select the figure to view it at full size.*

## Quick Start on CPU

Run the following commands from the repository root with Python 3.12. They use only the Python standard library and require no model downloads or GPU.

```bash
python -B tools/demo.py
python -B -m unittest discover -s tests -v
python -B score_nextqa_human_groups.py --labels-only
```

- **Demo.** Synthetic tracks and a sample claim illustrate spatial relations, removal of identity and temporal fields, and temporal overlap.
- **Tests.** The test suite checks graph construction, input controls and scoring on synthetic examples.
- **Group counts.** The final command reads the NExT-QA group index. Expect 8,526 eligible questions and 38 uncertain questions. Groups may overlap.

## Method

1. **Track participants.** Prompts derived from each question guide SAM 3. We associate detections across sampled frames to form tracks and derive spatial and temporal relations.
2. **Describe events.** Qwen3-VL generates semantic claims from visual evidence and candidate participant identifiers. HumanOmniV2 checks training claims against the video and available audio. The main evaluation uses predicted graphs without verifier filtering.
3. **Train the reasoning model.** We merge the answer-supervised Task-LoRA adapter into Qwen2.5-Omni-7B. We then train a second adapter on task questions, graph questions and video–graph matching examples.
4. **Evaluate evidence use.** We hold the model weights fixed and vary the graph supplied alongside the video and available audio. Human review assesses semantic support, participant links and temporal coverage separately.

## Main Results

The following results are reported in the paper.

| Model and input | IntentBench overall score (%) | NExT-QA accuracy (%) |
| :--- | ---: | ---: |
| Qwen2.5-Omni-7B | 55.27 | 77.98 |
| THG-Omni (w/o graph) | 67.77 | 79.40 |
| THG-Omni (shuffled graph) | 67.38 | 77.85 |
| **THG-Omni (matched graph)** | **71.72** | **82.23** |

**IntentBench** includes 2,688 questions from 632 videos. The overall score weights Social-IQ accuracy, EMER sample F1 and MDPE accuracy by their respective question counts. **NExT-QA** includes 8,564 test questions from 1,000 videos.

With the same THG-Omni checkpoint, replacing a graph from another video with the matching graph improved the IntentBench score by **4.34 percentage points** and NExT-QA accuracy by **4.38 percentage points**.

## Experiments

See the [environment notes](environments/README.md) for dependencies and model paths. The [experiment guide](docs/reproduction.md) describes the required inputs, stage order and scoring procedures.

| Research question | Entry points |
| :--- | :--- |
| How are training examples and adapters built? | [Training stages](scripts/training/) · S31M, S31X and S31Y |
| How is IntentBench evaluated? | [IntentBench stages](scripts/intentbench/) · S19, S31P–S31R, S31V, S31AC and S31AE |
| How are NExT-QA graphs built? | [NExT-QA stages](scripts/nextqa/) · S00 and S03–S06 |
| Do participant IDs and temporal fields matter? | [Field removal](run_thg_nextqa_identity_temporal.py) · [Graph controls](run_thg_nextqa_graph_controls.py) · [Sentence-based evidence](run_thg_nextqa_plaintext.py) |
| Does the training format matter? | [Crossed inputs](thg_cross874.py) · [Text-SFT](thg_text_sft.py) |
| Does filtering test claims help? | [Paired filtering](thg_filter_pair.py) |
| How are participant links and time intervals assessed? | [Human review](thg_review150.py) · [Temporal recall](thg_table9_recall.py) · [Coverage groups](thg_coverage_groups.py) |

## Data Availability and Reproducibility

This repository includes the research code, an ID-based [NExT-QA question group index](metadata/nextqa_groups.csv) and synthetic tests.

The following inputs are not included in this release.

- **Benchmark data** — videos, audio, questions and reference answers.
- **Training and evaluation records** — original training splits, the frozen IntentBench manifest and individual human reviews.
- **Model files and outputs** — pretrained weights, trained adapters, predictions and intermediate files required by some analyses.

Obtain third-party datasets, model weights and implementations from their respective providers under the applicable terms.

The CPU checks validate selected parts of the pipeline. They do not reproduce the benchmark scores. Full training and inference have not been rerun from this release.
