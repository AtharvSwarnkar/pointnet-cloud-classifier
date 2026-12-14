# Trained PointNet proof of concept

Training and evaluation completed on 14 December 2026.

| Measure | Measured result |
|---|---:|
| Held-out test accuracy | 86.79% |
| Mean class accuracy | 82.67% |
| Macro F1 | 0.8218 |
| Majority-class test baseline | 4.05% |
| Best validation accuracy | 89.58% |
| Selected checkpoint epoch | 75 |
| Epochs completed | 80 |
| Training objects used for optimization | 8,362 |
| Validation objects | 1,478 |
| Official test objects | 2,468 |
| Model points per object | 1,024 |
| Training plus final evaluation time | 15.1 minutes |
| GPU forward time, batch size 1 | 3.84 ms |

Device: NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB VRAM. PyTorch 2.7.1+cu128.
GPU latency excludes file parsing, normalization, visualization and interface overhead. The interface deliberately uses CPU inference and displays its own measured prediction time.

Checkpoint: `models/pointnet_modelnet40.pt` (13,958,319 bytes).
SHA256: `8b42a6c15707ecbba1998f2ee2d6b19552636933be5fe1b23a7a21cf1e107c83`.

The fixed seed-42 stratified validation split was taken from the official training set. Checkpoint selection used validation accuracy, not the final test score. The training augmentation included Y-axis rotation, scaling, translation, noise and point dropout. No externally trained classifier weights were used.

## Per-class limitations

Overall accuracy does not apply equally to all categories. The lowest test recalls were:

| Class | Test objects | Recall |
|---|---:|---:|
| flower_pot | 20 | 5.0% |
| wardrobe | 20 | 35.0% |
| curtain | 20 | 65.0% |
| dresser | 86 | 66.3% |
| bench | 20 | 70.0% |

Full details are in `reports/pointnet/per_class_metrics.csv`, `test_predictions.csv` and `confusion_matrix.npy`. Rows of the confusion matrix are ground truth and columns are predictions, in the class order stored in the checkpoint.

## Verification

- All 12,308 dataset objects exported into the separate `POINT_CLOUDS` folder; sampled exports matched source HDF5 coordinates exactly.
- File parsing, invalid-input handling, translation/scale normalization, split separation and checkpoint inference were checked.
- Reordering the same sampled points changed evaluation logits by 0.0 in the measured GPU check.
- The live local interface was tested with an actual binary PLY upload, a 3D preview, a prediction and saving the uploaded original.

## Intended use

Single-object classification among 40 ModelNet categories. This score measures CAD-sampled ModelNet objects, not real sensor scans or railway components. Full bogie scans need a labeled railway dataset and component segmentation/instance recognition. Softmax scores are not calibrated reliability and unfamiliar objects may receive high scores.
