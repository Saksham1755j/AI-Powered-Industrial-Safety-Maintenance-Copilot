# PPE model improvement status

> **Superseded primary engine:** The dashboard now uses Qualcomm PPE-Detection
> through ONNX Runtime. The YOLOv8 PPE checkpoint below is retained as the legacy
> baseline for comparison/fine-tuning work; it is not the application default.

## Qualcomm ONNX integration (verified locally)

The supplied Qualcomm model was present as the official float release bundle at
`models/weights/gear_guard_net-onnx-float/` rather than the requested flat file
name. Its external `.data` tensor file, `labels.txt`, and `metadata.json` are
required and preserved alongside `gear_guard_net.onnx`.

| Field | Verified value |
| --- | --- |
| Input | `image`, float32, `[1, 3, 320, 192]` (NCHW; 320 high × 192 wide) |
| Output | `boxes [1,3780,4]` xyxy float32; `scores [1,3780]` float32; `class_idx [1,3780]` uint8 |
| Classes | `0: helmet`, `1: vest` |
| Pre/post | RGB `[0,1]`, black center-padded aspect-preserving resize, then class-aware NMS |
| Local provider | `CPUExecutionProvider` only; Azure provider is intentionally not used |
| Official demo integration | one YOLO person + vest 0.9683 + helmet 0.9260; associated as compliant with no false incident |
| Same-image CPU benchmark | Qualcomm ONNX 22.57 ms mean vs legacy PPE YOLO 147.28 ms mean (9 timed runs each) |

No local precision, recall, F1, or mAP is claimed because this workspace has no
manually reviewed test annotations for the Qualcomm class map. The validation
script can compute P/R/F1 at IoU .50 from such annotations and reports mAP as
unavailable rather than inventing it.

**Status: implementation complete; no local fine-tuning or metric claim has been made.**

## Baseline checkpoint

| Field | Observed value |
| --- | --- |
| Checkpoint | `models/weights/ppe_yolov8n.pt` |
| Framework | Ultralytics 8.4.202 / PyTorch 2.15.0+cpu |
| Architecture | YOLOv8n `DetectionModel` (depth 0.33, width 0.25) |
| Current learned labels | `glove`, `goggles`, `helmet`, `mask`, `no_glove`, `no_goggles`, `no_helmet`, `no_mask`, `no_shoes`, `shoes` |
| Missing application requirements | `vest` and `no_vest` are not checkpoint classes |
| Local accelerator | No CUDA GPU available |

The existing runtime now makes the correct conservative distinction: a worker
with no reliable learned evidence for required PPE is marked **review required**;
it is neither a confirmed incident nor “100% compliant.” A learned negative class
such as `no_helmet` or (after fine-tuning) `no_vest` must also lie in the expected
body region of a detected worker before an incident is created.

The monitoring UI now defaults only to requirements for which the loaded model
has a learned negative class. Since the baseline lacks `no_vest`, `vest` is not
preselected; if an operator selects it, the UI identifies it as manual-review
only. Review-only workers are rendered amber rather than as red violations.

## Proposed fine-tuning data

The primary source is [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/), a CC BY 4.0 dataset documented as 1,000 images/14,863 reviewed boxes with 12 PPE/workplace classes. It supplies `vest`/`no_vest`, but must be re-split by source group because its supplied data does not itself provide an independent test split.

`training/ppe/README.md` specifies license retention, annotation review, and hard
negative rules for fully compliant workers, loose helmets, loose vests, and
occluded/out-of-frame body parts. `training/ppe/prepare_splits.py` refuses to
allocate an image without a group ID and assigns entire groups—video, burst,
scene, or near-duplicate cluster—to one split only.

## Before/after comparison

| Measure | Existing baseline | Fine-tuned candidate |
| --- | --- | --- |
| Checkpoint | Present | Not trained locally |
| Test data | No verified independent PPE test split in this workspace | Not yet available |
| Precision / recall / F1 | Not measured | Not measured |
| mAP@50 / mAP@50:95 | Not measured | Not measured |
| PR curve / confusion matrix | Not generated | Generated only when real `evaluate.py` executes |
| CPU/GPU latency | Not measured in this task | Generated only when real `benchmark.py` executes |
| Deployment | Active legacy checkpoint | Blocked pending policy pass and explicit approval |

No values are populated in this table because neither a validated dataset nor a
training run was available locally. The comparison script evaluates only labels
shared by both checkpoints after canonical-name mapping; it avoids invalidly
comparing different numeric class IDs.

## Reproducible evaluation and promotion

Run the Google Colab notebook at `notebooks/ppe_finetune_colab.ipynb`, or follow
`training/ppe/README.md`. The workflow writes actual model output under
`runs/ppe/`:

1. audit source and processed data;
2. train a transfer-learning candidate with recorded augmentation/configuration;
3. evaluate the held-out test split (precision, recall, F1, mAP@50,
   mAP@50:95, per-class AP, confusion matrix, and PR curve);
4. benchmark specified CPU and GPU devices;
5. compare baseline and candidate on common labels;
6. use explicit `--approve` promotion only if all gates in
   `config/ppe_acceptance.yaml` pass.

At runtime `modules/computer_vision/model_registry.py` accepts a promoted model
only when its manifest is explicitly approved and its SHA-256 digest matches.
There is currently no release manifest, so the existing model remains active.

## Verification

- PPE-specific regression tests: **20 passed**.
- Full repository suite after the review-state/UI change: **66 passed in
  14.66 seconds**.

