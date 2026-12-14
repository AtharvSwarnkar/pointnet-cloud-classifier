# PointNet Cloud Classifier

A trained PointNet proof of concept for classifying a single 3D object from its point cloud. The Streamlit interface accepts uploads, shows an interactive 3D preview, and returns the predicted class and top model scores.

**Measured test accuracy: 86.79% on 2,468 ModelNet40 objects across 40 classes.** Training completed for 80 epochs; validation selected the epoch-75 checkpoint. See [MODEL_RESULTS.md](MODEL_RESULTS.md) for per-class performance and limitations.

## Use the free website

**[Open the public PointNet demo](https://atharvswarnkar.github.io/pointnet-cloud-classifier/)**

1. Open the link in a recent desktop or mobile browser. No account or Python installation is required.
2. Click **Try a generated chair**, or choose/drop your own single-object point cloud.
3. Set the upright axis if necessary, then click **Classify object**.
4. Rotate or zoom the 3D preview, read the predicted class and top scores, and optionally download the result as JSON.

The model and inference runtime download on the first prediction. All point-cloud processing happens on the visitor's device; the website does not upload or save the cloud. It is hosted on GitHub Pages using the free public-repository hosting feature, with no paid compute or custom domain. Standard GitHub Pages service limits apply: https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages.

The browser version accepts ASCII/binary PLY, ASCII PCD, XYZ/TXT, CSV, and numeric NPY files up to **20 MB / 500,000 points**. Use the Python interface below for NPZ and larger files. It uses the same trained weights exported to ONNX. The 2,048-point sampling indices match the Python predictor; other cloud sizes use a deterministic browser sampler and may give slightly different predictions. The reported 86.79% is the measured Python benchmark, not a new browser benchmark.

The included chair example is generated procedurally in JavaScript. No ModelNet point clouds are included in the website.

## Maintain the website

The static website lives in `docs/`. GitHub Pages publishes from the `main` branch's `/docs` directory. Push HTML/CSS/JavaScript changes to `main` to update it. The site runs independently of a local computer or Streamlit server. ONNX Runtime Web and Plotly are loaded from version-pinned public CDNs; fonts are loaded from Google Fonts.

To preview locally:

```powershell
& '.\.venv\Scripts\python.exe' -m http.server 8502 --directory docs
```

Open http://127.0.0.1:8502. To rebuild the browser model after deliberately updating the bundled PyTorch checkpoint:

```powershell
& '.\.venv\Scripts\python.exe' -m pip install -r requirements-export.txt
& '.\.venv\Scripts\python.exe' export_web_model.py
```

The exporter validates ONNX and compares its logits against PyTorch. It writes `docs/assets/pointnet.onnx` and `model.json`. Commit both files together. If you retrain a model, update its measured metrics and bundled checkpoint before publishing a new export.

## Run the trained interface

Python 3.11 is required. The trained model is included at `models/pointnet_modelnet40.pt`; the dataset is not needed to classify your own uploaded cloud.

On Windows, from the repository folder:

```powershell
python -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
& '.\.venv\Scripts\python.exe' -m streamlit run app.py
```

Open http://127.0.0.1:8501. Once dependencies are installed, you can also double-click `START_INTERFACE.cmd`. Keep the terminal running; Ctrl+C stops the interface.

On Linux/macOS, use `.venv/bin/python` instead of `.venv/Scripts/python.exe`. The interface runs inference on CPU. For NVIDIA training, install the CUDA build before the remaining requirements:

```powershell
& '.\.venv\Scripts\python.exe' -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
```

The original environment is recorded in [requirements-lock.txt](requirements-lock.txt); it uses PyTorch 2.7.1+cu128. Choose a PyTorch build compatible with your hardware and drivers.

## Upload formats

- **PLY:** ASCII or binary.
- **PCD:** ASCII encoding; export binary/compressed PCD as PLY first.
- **XYZ/TXT:** whitespace-delimited numeric XYZ rows.
- **CSV:** numeric XYZ rows without a header.
- **NPY:** an N x 3 numeric array.
- **NPZ:** a numeric array named `points`, `xyz` or `data`.

Extra columns are ignored. Uploads are limited to 50 MB and two million points. Pickled arrays are not loaded. The source upright axis defaults to Y, matching ModelNet; select X or Z for a different source orientation. The model centers the cloud, normalizes its maximum radius, and samples 1,024 points.

## Download data and create separate point-cloud files

Dataset archives and individual point clouds are intentionally excluded from Git. To download the approximately 435 MB dataset, verify its SHA256 and array contents, and export all objects:

```powershell
& '.\.venv\Scripts\python.exe' download_dataset.py
& '.\.venv\Scripts\python.exe' export_clouds.py
```

The exported **POINT_CLOUDS** folder is a sibling of the cloned repository:

```text
parent-folder/
  pointnet-cloud-classifier/   # repository
    models/                   # included pretrained model and class names
    reports/pointnet/          # original training and evaluation reports
    data/                     # downloaded HDF5 files and ZIP, excluded from Git
    runs/pointnet/            # new training outputs, excluded from Git
  POINT_CLOUDS/
    index.csv
    modelnet40/
      train/<class>/*.ply     # 9,840 training objects
      test/<class>/*.ply      # 2,468 test objects
    uploads/                 # originals uploaded through the local interface
```

`index.csv` maps every PLY to its source split, object index, ground-truth category and point count. Class folder names are ground truth, not predictions. Uploaded originals are saved under content-hash filenames, so filenames cannot overwrite arbitrary paths. Your uploaded clouds are not committed to this repository.

After exporting, choose **Try a test object** in the interface to browse held-out examples. Without the dataset, use the upload mode.

## Reproduce training

```powershell
& '.\.venv\Scripts\python.exe' -u train.py --epochs 80 --batch-size 32
```

Alternatively, double-click `TRAIN_MODEL.cmd` on Windows. A fixed seed-42 stratified split reserves 1,478 of the official training objects for validation and uses 8,362 for optimization. The official 2,468-object test set is evaluated after training.

PointNet uses learned input and feature transforms, shared point layers, symmetric max pooling, feature-transform regularization, Adam and a cosine learning-rate schedule. Training-only augmentation applies Y-axis rotation, scaling, translation, noise and point dropout. Validation accuracy selects the checkpoint. Early stopping is allowed after at least 40 epochs without improvement for 20 epochs.

A new run replaces files under `runs/pointnet`; copy that folder first to preserve an older run. A locally trained `runs/pointnet/best.pt` takes precedence over the bundled model. Original evaluation artifacts remain under `reports/pointnet`.

## Results and checks

- [Evaluation summary](MODEL_RESULTS.md): overall and per-class performance, hardware and limitations.
- [Per-class metrics](reports/pointnet/per_class_metrics.csv).
- [Test predictions](reports/pointnet/test_predictions.csv).
- [Epoch history](reports/pointnet/history.json).
- [Training configuration](reports/pointnet/config.json).
- `reports/pointnet/confusion_matrix.npy`: rows are ground truth, columns are predictions, ordered by `models/class_names.txt`.

```powershell
& '.\.venv\Scripts\python.exe' -m unittest test_pipeline.py -v
& '.\.venv\Scripts\python.exe' predict.py 'path-to-your-object.ply'
```

Tests cover file parsing, invalid input, normalization, split separation, permutation invariance and checkpoint inference. GitHub Actions runs these checks on CPU without downloading the dataset.

## Scope and limitations

This is single-object classification among 40 general ModelNet categories. Accuracy varies by class; flower-pot recall in the measured test run was only 5%. Softmax scores are not calibrated certainty, and unfamiliar inputs can still receive high scores. This model has not learned railway bogie components or full-scene segmentation. That next stage requires labeled railway scans and component semantic/instance segmentation. ModelNet results do not measure railway inspection performance.

## Attribution

PointNet architecture: Qi et al., *PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation*, CVPR 2017, https://arxiv.org/abs/1612.00593.

ModelNet40 HDF5 source description: https://github.com/charlesq34/pointnet. Dataset download mirror and archive checksum: https://huggingface.co/datasets/Msun/modelnet40/blob/main/modelnet40_ply_hdf5_2048.zip. Preserve original ModelNet attribution and terms when using or redistributing the data. The repository contains trained weights, not the training dataset or copied third-party repositories.
