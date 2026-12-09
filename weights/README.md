Trained weights are not stored in the git history. Upload them as assets of a GitHub Release and list them here.

| File | Model |
|---|---|
| best_effnetb2_baseline.pth | A. EfficientNet-B2 baseline |
| best_lightpestformer.pth | B. MSSA + hybrid recipe |
| best_lpf_plainCE.pth | C. MSSA + plain CE |
| best.pt | YOLO11n detector (AgroPest-12), epoch 77 |

Classifier checkpoints are dictionaries with `state_dict`, `class_to_idx`, `epoch`, `val_top1`, and `args`.
