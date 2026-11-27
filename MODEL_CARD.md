# Qualcomm PPE-Detection model card

## Active PPE engine

| Field | Verified value |
| --- | --- |
| Model | Qualcomm PPE-Detection / GearGuardNet |
| Source | [Qualcomm AI Hub](https://huggingface.co/qualcomm/PPE-Detection) |
| Local artifact | Preferred deployment path: `models/weights/qualcomm_ppe_detection.onnx`. This checkout uses Qualcomm's equivalent release bundle at `models/weights/gear_guard_net-onnx-float/gear_guard_net.onnx`, with its required `.data`, `labels.txt`, and `metadata.json` sidecars. |
| Runtime | ONNX Runtime 1.30.0 |
| Precision | float32 |
| Input | `image`, NCHW `[1, 3, 320, 192]`, RGB, values `[0,1]` |
| Output | `boxes [1,3780,4]` float32 `xyxy`, `scores [1,3780]` float32, `class_idx [1,3780]` uint8 |
| Verified labels | `0: helmet`, `1: vest` |
| Post-processing | Class-aware NMS after inference; score default 0.45, IoU default 0.70 |
| Licence | BSD-3-Clause |

The artifact metadata and an ONNX Runtime session were inspected locally. The
model graph provides decoded candidate boxes and scores, but not NMS; the adapter
applies the same post-inference NMS stage described in Qualcomm’s reference app.

## Safety scope and limits

This model observes only positive **helmet** and **vest** classes. It has no
`no_helmet` or `no_vest` classes, and cannot verify mask, gloves, goggles, or
shoes. A missing positive box is therefore **not** evidence of a PPE violation:
the application marks that worker/item `NEEDS_REVIEW`. A positive PPE box is
associated with a YOLO person box by location before it can count as worker PPE.

The model was trained by Qualcomm on a proprietary dataset. The source model card
does not establish performance on this facility’s cameras; local accuracy metrics
are intentionally blank until reviewed ground-truth boxes are supplied to
`training/validate_qualcomm_ppe.py`.

## Local verification (2026-11-05)

Qualcomm’s official `gear_guard_net` demo image was downloaded to a temporary
folder and processed with the active adapter using CPUExecutionProvider:

| Detection | Confidence | Restored box |
| --- | ---: | --- |
| vest | 0.9683 | `[17, 44, 117, 219]` |
| helmet | 0.9260 | `[97, 0, 159, 69]` |

This is an inference example, not an accuracy claim. The current repository’s
landscape sample images produced no Qualcomm boxes at the default threshold, so
they remain manual review and demonstrate an unresolved domain/aspect-ratio
limitation.

## Attribution

Copyright 2025 Qualcomm Technologies, Inc. and/or its subsidiaries. Use and
redistribution are subject to the BSD-3-Clause terms in Qualcomm’s
[source licence](https://github.com/qualcomm/ai-hub-models/blob/main/LICENSE).
Do not commit large model artifacts without Git LFS or an approved model store.

