# PPE YOLO fine-tuning workflow

This directory adds a reproducible training route; it does **not** state that a
new model has already been trained. The active application checkpoint remains
`models/weights/ppe_yolov8n.pt` unless an explicitly approved release manifest
is written after a candidate passes `config/ppe_acceptance.yaml`.

## Dataset selected and licensing

The primary source is [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/):
1,000 reviewed images, 14,863 boxes, and 12 YOLO detection classes under
CC BY 4.0. It includes industrial/construction/workshop/warehouse/loading and
maintenance scenes. Its classes are `helmet`, `gloves`, `vest`, `boots`,
`goggles`, `Person`, `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`,
`forklift`, and `no_vest`.

The original release supplies train/validation images, not a ready-made
independent test set. Do not report performance from the validation set as test
performance. Use the group split below and preserve the downloaded license and
attribution alongside the dataset.

## Data preparation

1. Download the official release only after reviewing its license:

   ```powershell
   Invoke-WebRequest https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip -OutFile data\external\construction-ppe.zip
   Expand-Archive data\external\construction-ppe.zip data\external\construction-ppe
   ```

2. Create `data/external/construction-ppe/groups.csv` with these exact headers:

   ```csv
   image,group_id
   images/train/site_a_001.jpg,site_a
   images/train/site_a_002.jpg,site_a
   images/train/video_17_frame_0001.jpg,video_17
   ```

   A group is one video, camera burst, scene/shift, or near-duplicate cluster.
   It must never be spread across train, validation, and test. If source image
   provenance cannot establish groups, manually curate it before proceeding.

3. Incorporate reviewed site images/hard negatives into the source directory and
   `groups.csv`, using the source class vocabulary. Audit the source data, then
   create the leakage-safe training data:

   ```powershell
   python -m training.ppe.dataset_audit --data config/ppe_construction.yaml --allow-missing-test --output runs/ppe/audit/source.json
   python -m training.ppe.prepare_splits --source-data config/ppe_construction.yaml --group-manifest data/external/construction-ppe/groups.csv --output-root data/processed/construction-ppe-v1
   python -m training.ppe.dataset_audit --data data/processed/construction-ppe-v1/dataset.yaml --output runs/ppe/audit/processed.json
   ```

The audit checks class IDs, normalized boxes, image/label pairing, exact duplicate
images across splits, and requires a test split. An absent/empty label is retained
as a valid background negative image.

## Hard-negative annotation rules

* **Fully equipped worker:** label every visible PPE object and `Person`; never
  add a `no_*` label merely because a detector did not see a positive object.
* **Helmet on a table/floor:** label it `helmet` if it is a real visible helmet,
  but do not label it as worn. The application separately requires anatomical
  association with a worker head region.
* **Vest not worn:** label the visible loose vest `vest`; label the worker's
  visible torso `no_vest` only where the torso is in frame and visibly lacks a
  high-visibility vest. Both labels can legitimately exist in one image.
* **Occluded/out-of-frame body regions:** do not label a negative PPE class.
  The official source has the same principle for its negative annotations.
* Review boxes at 100% zoom; reject ambiguous, truncated, duplicate, or
  wrongly-classed annotations. Maintain image/source/annotator/review metadata.

## Training, evaluation, and comparison

Run this on a CUDA environment (the supplied Colab notebook is the intended path
when the local machine has no GPU):

```powershell
python -m training.ppe.train --data data/processed/construction-ppe-v1/dataset.yaml --base-model yolov8n.pt --device 0 --epochs 100
python -m training.ppe.evaluate --weights runs/ppe/train/construction_ppe_yolov8n/weights/best.pt --data data/processed/construction-ppe-v1/dataset.yaml --device 0
python -m training.ppe.benchmark --weights models/weights/ppe_yolov8n.pt --data data/processed/construction-ppe-v1/dataset.yaml --device cpu --output runs/ppe/benchmark/baseline_cpu.json
python -m training.ppe.benchmark --weights runs/ppe/train/construction_ppe_yolov8n/weights/best.pt --data data/processed/construction-ppe-v1/dataset.yaml --device 0 --output runs/ppe/benchmark/candidate_gpu.json
python -m training.ppe.compare_common_classes --baseline models/weights/ppe_yolov8n.pt --candidate runs/ppe/train/construction_ppe_yolov8n/weights/best.pt --data data/processed/construction-ppe-v1/dataset.yaml
```

Training augmentation covers lighting (HSV), scale/blur-like resolution variation,
camera angle (rotation/shear/perspective), and occlusion/composition
(mosaic/mixup/erasing). `evaluate.py` saves the real precision, recall, F1,
mAP@50, mAP@50:95, per-class AP, confusion matrix, and PR curve generated by
Ultralytics. `compare_common_classes.py` compares baseline/candidate only over
their shared labels; it does not corrupt metrics by treating unequal numeric
class IDs as equivalent.

## Promotion and rollback

Review `evaluation.json`, plots, errors, hard negatives, and benchmark data.
Only a human may approve activation, and only if all policy gates pass:

```powershell
python -m training.ppe.promote --weights runs/ppe/train/construction_ppe_yolov8n/weights/best.pt --evaluation runs/ppe/eval/candidate_test/evaluation.json --approve
```

Promotion writes `models/weights/ppe_model_release.json` containing the absolute
checkpoint path and its SHA-256 digest. Runtime rejects an altered/missing model
or unapproved manifest rather than silently falling back to a candidate. To
rollback, remove the manifest only after recording the deployment decision; the
legacy checked-in PPE checkpoint becomes active again.

