# Skin Disease Detection (DERM12345)

Hands-on ML project built around the **DERM12345** dermatoscopic skin lesion dataset (*Scientific Data*, 2024).

## Folder Structure

```text
skin-disease-detection/
├── derm12345/                        # Downloaded dataset (images + CSVs)
├── src/skin_disease/                 # Reusable Python package
│   ├── config.py                     # Paths and normalization constants
│   ├── data.py                       # Metadata loading, patient-grouped splits, PyTorch Dataset
│   └── model.py                      # Transfer learning model builder & device helper
├── scripts/
│   ├── 01_eda.py                     # Step 1: Dataset exploration & plots
│   └── 02_train_binary_baseline.py   # Step 2: Benign vs Malignant baseline classifier
├── notebooks/
│   ├── 01_eda.ipynb                  # Step 1 notebook (local VS Code + Colab)
│   ├── 02_train_binary_baseline.ipynb # Step 2 notebook (local VS Code + Colab)
│   └── colab/                        # Colab-first versions (Drive mount, GPU, AMP)
│       ├── 01_eda_colab.ipynb
│       └── 02_train_binary_baseline_colab.ipynb
├── outputs/
│   ├── eda/                          # Generated EDA charts & sample image grid
│   └── models/                       # Saved checkpoints & metrics JSON
└── pyproject.toml                    # Project dependencies
```

## Setup

```bash
uv sync
```

## Step 1: Exploratory Data Analysis

```bash
uv run python scripts/01_eda.py
```

Generates class distribution summaries in the terminal and saves plots to `outputs/eda/`.

## Step 2: Binary Baseline (Benign vs. Malignant)

Quick smoke test (runs in seconds):

```bash
uv run python scripts/02_train_binary_baseline.py \
  --max-train-samples 200 \
  --max-val-samples 100 \
  --warmup-epochs 1 \
  --finetune-epochs 1
```

Full baseline run (uses Apple Silicon MPS automatically if available):

```bash
uv run python scripts/02_train_binary_baseline.py --evaluate-test
```

## Notebooks

Local (VS Code, select the `.venv` kernel):

```bash
uv run jupyter notebook   # or open the .ipynb files directly in VS Code
```

* `notebooks/01_eda.ipynb` — Step 1 exploration
* `notebooks/02_train_binary_baseline.ipynb` — Step 2 training

Google Colab (GPU):

1. Zip the dataset locally (`zip -r derm12345.zip derm12345`) and upload `derm12345.zip` to Google Drive at `MyDrive/skin-disease-detection/derm12345.zip` (an unzipped `derm12345/` folder there also works).
2. Open `notebooks/colab/01_eda_colab.ipynb` or `notebooks/colab/02_train_binary_baseline_colab.ipynb` in Colab (the setup cell automatically extracts the zip to Colab's local SSD `/content/derm12345`).
3. For training: **Runtime → Change runtime type → T4 GPU**, then run all cells. Checkpoints and metrics are written back to `outputs/models/` in Drive.
