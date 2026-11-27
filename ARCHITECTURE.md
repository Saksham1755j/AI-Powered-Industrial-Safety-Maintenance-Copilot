# PPE inference architecture

```text
Image / camera / sampled video frame (BGR)
  ├─ YOLOv8n COCO person detector
  │    └─ person boxes only (COCO class 0)
  └─ Qualcomm PPE-Detection ONNX Runtime adapter
       ├─ BGR → RGB float [0,1]
       ├─ aspect-preserving resize + black center pad to 320x192 (NCHW)
       ├─ decoded boxes / scores / class_idx from ONNX graph
       ├─ class-aware NMS (score + IoU settings)
       └─ inverse pad/scale → original image helmet/vest boxes
             ↓
PPEComplianceEngine
  ├─ associates PPE box to worker using containment/relative anatomy
  ├─ positive helmet/vest evidence → item observed for that worker
  └─ absent/ambiguous/unsupported PPE → NEEDS_REVIEW, never fabricated incident
             ↓
Incident / SQLite / dashboard / report / video timeline / RAG query
```

`modules/computer_vision/detector.py` is the application adapter. It retains the
existing `detect_objects()` result contract for image, video, live-camera,
incident, reporting, and dashboard code. The former YOLO PPE weights and
`models/ppe_detector.py` remain in the repository for independent legacy/testing
uses; they are no longer the primary PPE engine.

## Runtime selection

The adapter caches ONNX Runtime sessions by model path and provider set. It uses
CUDA only when that provider is truly installed; otherwise it explicitly selects
`CPUExecutionProvider`. It does not select AzureExecutionProvider and does not
assume Qualcomm NPU support on ordinary Windows hardware.

## Validation interfaces

- `training/validate_qualcomm_ppe.py`: consumes manually reviewed JSON boxes,
  emits actual P/R/F1 at IoU 0.50 and latency, and reports missing scenario
  coverage. mAP is deliberately not fabricated.
- `training/benchmark_ppe_engines.py`: benchmarks legacy YOLO and Qualcomm ONNX
  on exactly the same image list.

