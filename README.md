# Brain Tumour AI — Detection, Segmentation & Explainability

An educational computer vision project that demonstrates a multi-task convolutional neural network (CNN) for binary lesion detection, pixel-level segmentation, and visual explanations. The compact, U-Net-style architecture is implemented from scratch in NumPy to make the forward pass, loss functions, backpropagation and optimisation accessible.

**Important:** All bundled results and model weights are trained on automated, geometric, MRI-like phantoms—not scans of patients. They demonstrate that the pipeline runs, not medical accuracy. This is a learning prototype and must not be used for diagnosis or treatment decisions.

## Sample predictions

![Synthetic test examples: input, reference mask, predicted mask, overlay, Grad-CAM](outputs/sample_predictions.png)

The reference masks are generated with the phantoms. Red/yellow overlays indicate model output and heatmaps; they are not verified tumour boundaries or clinical explanations.

## Project overview

The model answers two questions about the input:
- **Detection:** does the image contain a simulated lesion?
- **Segmentation:** which pixels belong to the simulated lesion?
- **Explainability:** which bottleneck activation regions contribute to the chosen class logit (Grad-CAM)?

Detection is binary, not glioma/meningioma/pituitary subtype classification. Segmentation is evaluated as a binary foreground/background task.

## Model architecture

```mermaid
flowchart TD
 A[48 x 48 grayscale image] --> B[3 x 3 CNN encoder - 6 channels]
 B --> C[2 x 2 average pooling]
 C --> D[3 x 3 bottleneck - 10 channels]
 D --> E[Global max + average pooling]
 E --> F[2 class softmax]
 D --> G[2x nearest-neighbor upsampling]
 B --> H[Concatenate skip connection]
 G --> H
 H --> I[3 x 3 convolution - 8 channels]
 I --> J[1 x 1 convolution + sigmoid]
 J --> K[Binary segmentation mask]
 D --> L[Class gradient]
 F --> L
 L --> M[Grad-CAM heatmap]
```

The architecture uses one U-Net-style downsampling and upsampling level, ReLU activations, skip concatenation and a shared encoder. The two training objectives are classification cross-entropy and pixel-wise weighted binary cross-entropy (foreground weight 6). Adam updates all parameters. Checkpoints are selected by the mean of validation accuracy and lesion-positive Dice; the holdout test set is evaluated only after selection.

## How to run

Python 3.10+ is recommended. A CPU is sufficient for the demo; no GPU, network download, API key, or external medical data is required **after dependencies are installed**.

### 1. Set up an environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run ` .\.venv\Scripts\python.exe -m pip install -r requirements.txt ` and use that Python executable instead of `python`.

### 2. Run a prediction using the bundled model

```bash
python predict.py --synthetic-seed 42000463 --out runs/prediction
```

Inspect `runs/prediction/prediction.png`, `prediction.json`, `mask.png` and `input.png`. The scores are uncalibrated model outputs, not medical probabilities. PNG inference with the bundled synthetic checkpoint is deliberately disabled.

### 3. Train the model from scratch

```bash
python train.py --out runs/demo --epochs 14 --seed 42
```

By default the generator creates 360 training, 100 validation and 120 test images, with distinct seed ranges. For a quick pipeline smoke run:

```bash
python train.py --out runs/quick --epochs 1 --n-train 24 --n-val 12 --n-test 12
```

A smoke run does not produce a meaningful trained model.

### 4. Run tests

```bash
python -m unittest discover -s tests -v
```

## Outputs and evaluation

**Actual bundled run (synthetic only):** 360 train / 100 validation / 120 held-out test phantoms, seed 42, 14 epochs, validation-selected checkpoint from epoch 11.

| Test metric | Value |
|---|---:|
| Accuracy | 100.0% (120/120) |
| Precision, recall, F1 | 1.000 each |
| ROC-AUC | 1.000 |
| Dice (lesion-positive images) | 0.916 |
| IoU (lesion-positive images) | 0.854 |
| Negative images with non-empty predicted mask | 0/59 |

These high scores reflect a simple simulated task, not diagnosis or performance on clinical MRI.

| Artifact | Purpose |
|---|---|
| [metrics.json](outputs/metrics.json) | Actual held-out synthetic test metrics and run settings |
| [training_history.png](outputs/training_history.png) | Training objective and validation curves |
| [confusion_matrix.png](outputs/confusion_matrix.png) | Test-set classification counts |
| [sample_predictions.png](outputs/sample_predictions.png) | Three deterministically selected test examples |
| [history.csv](outputs/history.csv) | Epoch-by-epoch training log |
| [model.npz](outputs/model.npz) | Selected trained NumPy checkpoint |
| [Example prediction](outputs/prediction/prediction.png) | Individual test-seed inference |

Accuracy, precision, recall, F1 and ROC-AUC are computed for the binary classification task. Dice and IoU are averaged across **lesion-positive test images only** so true-negative empty masks do not artificially inflate them. The number of negative images with a non-empty predicted mask is reported separately. A 0.5 threshold is used for segmentation; class labels use softmax argmax. Metrics are only for this simulation.

![Training history](outputs/training_history.png)

![Confusion matrix](outputs/confusion_matrix.png)

## Training on a real annotated dataset (next step)

The repository also supports a manifest input for **de-identified, preprocessed 2D PNG slices and corresponding binary masks**. The project does not download patient data, convert NIfTI/DICOM volumes, or establish medical validity.

Possible data sources to investigate:
- [BraTS (Brain Tumor Segmentation challenge)](https://www.synapse.org/BraTS): annotated MRI volumes; check the specific year's access and licensing requirements before download.
- [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/): public collections with study-specific metadata and access conditions.
- [Figshare brain tumour dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427): tumour subtype images; not a healthy-control dataset and not interchangeable with this binary segmentation pipeline.

Obtain the dataset under its terms. In a preprocessing notebook, select a consistent MRI sequence, use the dataset's orientation and intensity normalisation guidance, export corresponding 8-bit grayscale images and binary masks (0 background, 255 lesion), retain subject IDs, and split **by patient before exporting or augmenting slices**. Never put slices from one patient in different splits. A slice label here is 1 if the annotated mask contains lesion pixels and 0 otherwise; this is not a patient-level healthy/tumour diagnosis. Small lesions can disappear during resizing; inspect data and adjust resolution/model if needed.

Copy [manifest example](examples/manifest_example.csv) into an ignored local `data/` folder, then replace its placeholder entries with actual file paths relative to the manifest and unique patient identifiers. Each split must contain both labelled classes. Train and evaluate:

```bash
python train.py --manifest data/manifest.csv --out runs/mri --epochs 30
python predict.py --image data/images/example.png --weights runs/mri/model.npz --out runs/example
```

The manifest loader verifies label/mask consistency, unique image paths, both classes per split and patient separation. It does not detect incorrectly assigned patient IDs, near-duplicate scans, hidden metadata or permissions problems.

To make this a serious research project, compare standard PyTorch/MONAI U-Net and ResNet baselines, use higher resolution and multi-sequence input, report case-level and subgroup metrics, assess robustness across scanners/sites, and validate against a suitable independent dataset. Do not reuse the bundled simulation scores as clinical results.

## Repository structure

```text
brain-tumour-ai/
├── brain_tumour/
│   ├── data.py          # Synthetic generator and manifest reader
│   ├── model.py         # CNN, U-Net-style decoder, Adam and Grad-CAM
│   ├── evaluation.py    # Classification and segmentation metrics
│   └── plots.py         # Reproducible figures
├── train.py             # Training, validation and test pipeline
├── predict.py           # Inference on one input
├── tests/               # Pipeline/gradient/leakage tests
├── examples/            # Real-data manifest template
├── outputs/             # Reproducible synthetic experiment artifacts
├── requirements.txt
├── STUDY_GUIDE.md
└── README.md
```

## Limitations and responsible use

Synthetic examples are intentionally simplified. The checkpoint is not trained on MRI scanners, cannot distinguish real tumour types, and has not been tested on external, clinical, or patient-level data. The small 48×48 network sacrifices detail. Grad-CAM is an approximate relevance visualisation, not evidence of causality or clinical correctness. The real-data interface is tested with generated PNG fixtures only. Published research needs proper validation and ethics/data governance where applicable.
