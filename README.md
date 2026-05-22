# COMP5405 Project: Zero-Shot Video Moment Retrieval

This repository contains our COMP5405 project for **zero-shot video moment retrieval** on Charades-STA. Given an untrimmed video and a natural-language query, the system predicts the temporal segment where the described action happens.

This project follows the zero-shot VMR direction introduced by Luo et al. in *Zero-Shot Video Moment Retrieval from Frozen Vision-Language Models* (arXiv:2309.00661, 2023). It keeps the main zero-shot retrieval ideas that are feasible in our setting: query decomposition, query-conditioned feature refinement, and bottom-up proposal generation. The query decomposition module is implemented with the local Python library spaCy, and the vision-language backbone can be either CLIP or SigLIP2.

## Task

Input:

```text
video: Charades video
query: "the person opens the bag"
```

Output:

```text
predicted moment: start time - end time
```

The system is **zero-shot**: it does not train or fine-tune on the Charades-STA training split.

## Current Experiment Design

All reported full-data experiments use the Charades-STA test split with **3,720 query-video pairs**.

Shared settings:

| Setting | Value |
|---|---:|
| `num_frames` | 32 |
| `snippet_frames` | 16 |
| query parser | spaCy dependency parser, `en_core_web_sm` |
| I3D checkpoint | `outputs/models/i3d/rgb_imagenet.pt` |
| proposal method | k-means |
| `proposal_k` | 6 |
| `qc_lambda` | 0.5 |
| `context_distance` | 2 |
| `min_proposal_snippets` | 0 |

`min_proposal_snippets=0` means the code uses the automatic minimum proposal length. This is a stabilization choice for our sampled-snippet setting, not a core claim from the original paper.

### Compared Methods

| Method | Meaning |
|---|---|
| `baseline` | Frozen VLM snippet-query similarity curve with smoothing, peak selection, and boundary expansion. |
| `query_decomp` | Baseline plus spaCy dependency parsing for verb-centered query decomposition and score fusion. |
| `bu_pg` | Query decomposition plus bottom-up proposal generation over raw I3D snippet features. This is our **w/o QC-FR** ablation. |
| `full` | Query decomposition plus query-conditioned feature refinement (QC-FR) plus bottom-up proposal generation (BU-PG). |

### Backbone Experiments

The main ablation uses CLIP:

```text
openai/clip-vit-base-patch32
```

We also run SigLIP2 as a backbone replacement:

```text
google/siglip2-base-patch16-224
```

### Novel-location OOD-1

The Novel-location OOD-1 setting prepends 10 seconds from another Charades video before the target video, then shifts the ground-truth timestamps accordingly. This tests whether the model can still localize the queried moment when irrelevant video content appears before the original clip.

No concatenated videos are written to disk; the OOD split is simulated during sampling and evaluation.

## Methodology and Module Overview

The pipeline works at snippet level. Each video is divided into 32 temporal snippets, and each snippet is represented by both vision-language alignment features and I3D action features.

| Module | Purpose | Main file |
|---|---|---|
| Data loading | Reads Charades-STA annotations, video metadata, and local video paths. | `src/data_utils.py` |
| Video sampling | Uniformly samples snippet frames from each video, including the shifted sampling used for OOD-1. | `src/retrieval.py` |
| VLM alignment | Uses CLIP or SigLIP2 to encode query text and sampled frames, then produces a snippet-query score curve. | `src/model.py` |
| I3D extraction | Produces one action-aware feature vector for each sampled snippet. These features support proposal generation rather than direct text matching. | `src/model.py`, `src/i3d.py` |
| Baseline retrieval | Smooths the VLM score curve, selects the highest-scoring snippet, and expands the temporal boundary around it. | `src/retrieval.py` |
| Query decomposition | Uses spaCy dependency parsing with `en_core_web_sm` to extract verb-centered sub-queries, then fuses their score curves. | `src/query_utils.py` |
| QC-FR | Refines I3D snippet features using query-score similarity and nearby temporal context. | `src/retrieval.py` |
| BU-PG | Uses the project implementation of k-means to cluster I3D features, converts clusters into temporal proposals, and selects the proposal with the best query alignment. | `src/retrieval.py` |
| Evaluation | Runs each method, writes prediction CSV files, and computes IoU-based metrics. | `src/eval.py`, `src/run_experiments.py` |

In short, CLIP/SigLIP2 decides which snippets are semantically close to the query, I3D provides motion-aware snippet features, BU-PG turns snippet features into candidate temporal segments, and QC-FR tests whether query-aware feature refinement improves those proposals.

## Results Files

Saved metrics, predictions, and report figures are available in:

```text
outputs/experiments/
outputs/predictions/
outputs/report_figures/final_report/
```

For the quantitative analysis and discussion, see the final report.

## Repository Layout

```text
project/
  docs/
    ...                    # report, slides, and supporting documents if kept locally
  src/
    data_utils.py          # Charades-STA metadata and annotation loading
    eval.py                # single-method evaluation logic
    i3d.py                 # Inception-I3D network definition
    model.py               # CLIP/SigLIP2 alignment and I3D wrappers
    query_utils.py         # spaCy dependency parser query decomposition
    retrieval.py           # retrieval, QC-FR, and BU-PG logic
    run_experiments.py     # multi-method experiment entry point
  notebooks/
    01_data_and_sampling_check.ipynb
    02_comparison_experiments.ipynb
    03_report_visualizations.ipynb
  outputs/
    experiments/           # saved metric CSV/JSON files
    predictions/           # saved prediction CSV files
    report_figures/
      final_report/        # figures used in the report
  requirements.txt
  README.md
```

## Data Setup

The dataset and model weights are not included in this repository.

Expected local layout:

```text
Charades/
  Charades/
    Charades_v1_test.csv
    charades_sta_test.txt
  Charades_v1_480/
    Charades_v1_480/
      <video_id>.mp4
outputs/
  models/
    i3d/
      rgb_imagenet.pt
```

External resources:

- Charades dataset: <https://prior.allenai.org/projects/charades>
- Charades-STA annotations: <https://github.com/jiyanggao/TALL>
- Charades-STA test-set mirror used for setup reference: <https://huggingface.co/datasets/jwnt4/charades-sta-test>

## Environment

Tested with Python 3.11.

Install dependencies from `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Current Python package requirements:

```text
numpy>=1.26
pandas>=2.1
matplotlib>=3.8
opencv-python>=4.8
pillow>=10.0
torch>=2.1
transformers>=4.40
sentencepiece>=0.1.99
protobuf>=4.25
spacy>=3.8
jupyter>=1.0
ipykernel>=6.29
nbconvert>=7.16
```

CUDA-enabled PyTorch is strongly recommended. CPU execution works for small checks but is slow for full-data runs.

The spaCy language model is downloaded separately because it is a data package rather than a normal Python import in the source tree.

## Notebooks

Use notebooks in this order:

1. `01_data_and_sampling_check.ipynb`  
   Check local paths, annotation loading, video availability, and frame sampling.

2. `02_comparison_experiments.ipynb`  
   Run the report experiment matrix: CLIP ablation, SigLIP2 backbone replacement, and OOD-1 checks.

3. `03_report_visualizations.ipynb`  
   Generate report tables and figures from saved metrics, predictions, and original videos.

Notebook outputs are kept for inspection when useful. Rerun the notebooks only if the local dataset paths and model checkpoint are available.

## Report Figures

`03_report_visualizations.ipynb` generates:

- `main_ablation_metrics.png`
- `backbone_replacement.png`
- `ood1_backbone_comparison.png`
- `main_iou_delta_vs_baseline.png`
- `sample_walkthrough.png`
- `video_frame_walkthrough.png`

The final pipeline diagram is stored as `outputs/report_figures/final_report/pipeline.png`.

## Reference

- Luo, Dezhao, et al. "Zero-shot video moment retrieval from frozen vision-language models." Proceedings of the IEEE/CVF winter conference on applications of computer vision. 2024.
