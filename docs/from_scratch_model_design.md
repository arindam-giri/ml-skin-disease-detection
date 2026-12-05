# From-Scratch Model Design — DERM12345 (Colab A100)

> **Goal:** Design and train a skin lesion classifier **100% from scratch** (no ImageNet or external pretrained weights) on the DERM12345 dataset, optimized for a **Google Colab A100 (40GB)** GPU.
> **Revision:** Updated after incorporating verified findings from [model_design_review.md](model_design_review.md).

---

## 1. Dataset Facts & Risks That Drive the Design

Verified directly on `derm12345/supplements/derm12345_supplemental.csv`, `derm12345/metadata.csv`, and image headers:

| Property | Verified Value | Design Implication |
|---|---|---|
| Total images / patients | **12,345** images / **1,627** patients | Group folds by `study_patient_id` (`StratifiedGroupKFold`) |
| Official train / test split | **9,860 train / 2,485 test** | Keep official `test` untouched for final evaluation |
| Official train/test patient overlap | **3 shared patients** | Remove those 3 patients from the **train pool** (leave official test untouched & document) |
| Malignancy breakdown | Benign `11,120` (90.1%), Malignant `1,167` (9.5%), Indeterminate `58` (0.5%) | ~10:1 imbalance; AK (`47 train / 11 test`) is too small for a standalone 3rd class |
| Malignant composition | **747 keratinocytic (64%)**, **400 melanoma (34%)**, 16 Kaposi, 4 DFSP | Report **melanoma recall** separately (headline AUC is dominated by BCC/keratinocytic) |
| Label confirmation | All malignant = histopathology-confirmed; benign = unconfirmed | Expect mild label noise on the benign side |
| Tabular metadata (`anatom_site_general`) | Only **7.3%** non-null (no age/sex) | Pure vision model (no tabular fusion) |

### Critical Risk: Acquisition-Device / Resolution Shortcut
DERM12345 has **705 distinct image sizes**, and malignancy rate varies wildly by device/resolution:

| Image size | Benign | Malignant | Malignant rate |
|---|---:|---:|---:|
| `768×576` | 5,698 | 475 | 7.7% |
| `1920×1080` | 3,734 | 36 | **1.0%** |
| `4032×3024` | 829 | 114 | 12.1% |
| `2048×1536` | 108 | 216 | **66.7%** |

* A naive **size-only lookup table achieves `0.7216` ROC-AUC** on the official test set.
* Squashing `16:9` (`1920×1080`) and `4:3` (`768×576`) images directly into a square (`Resize((384, 384))`) turns aspect-ratio distortion into a strong device shortcut.
* **Mitigation:**
  1. **Square center-crop first**, then resize — eliminates aspect-ratio distortion.
  2. Apply the **same preprocessing** to the pretrained ResNet34 baseline for fair comparison.
  3. Always report **AUC stratified by resolution/device group** (especially within `768×576` and `1920×1080`) alongside overall AUC.

---

## 2. Model Architecture: Compact SE-ResNet (~3.2M params)

Even on a 40GB A100, **dataset size (~7.9k train images/fold)** is the capacity limit. We start with a **3.21M-parameter** SE-ResNet and treat width as a tunable hyperparameter:

| Variant | Stem → Stage Widths (`[2, 2, 3, 2]` blocks, SE `r=4`) | Exact Params |
|---|---|---:|
| **v1 Default (Compact)** | `24, 24, 32` → `32 / 64 / 128 / 256` | **3.21M** |
| v1.5 Medium (Optional) | `32, 32, 48` → `48 / 96 / 192 / 320` | **5.81M** |
| Large (Overfit risk from scratch) | `32, 32, 48` → `64 / 128 / 256 / 384` | 9.22M |

```mermaid
flowchart TD
    IN["Input Dermoscopic Image\n384 × 384 × 3\n(square center-cropped)"]

    subgraph STEM["Conv Stem (preserves fine dots & pigment networks)"]
        S1["Conv 3×3 (s=2, 24) → BN → SiLU\n192 × 192 × 24"]
        S2["Conv 3×3 (s=1, 24) → BN → SiLU\n192 × 192 × 24"]
        S3["Conv 3×3 (s=2, 32) → BN → SiLU\n96 × 96 × 32"]
        S1 --> S2 --> S3
    end

    subgraph BACKBONE["SE-ResNet Backbone (~3.21M params, DropPath 0.0 → 0.15)"]
        B1["Stage 1: 2 × ResSE Block\n96 × 96 × 32 (s=1)"]
        B2["Stage 2: 2 × ResSE Block\n48 × 48 × 64 (s=2)"]
        B3["Stage 3: 3 × ResSE Block\n24 × 24 × 128 (s=2)"]
        B4["Stage 4: 2 × ResSE Block\n12 × 12 × 256 (s=2)"]
        B1 --> B2 --> B3 --> B4
    end

    subgraph POOL["Dual Pooling & Neck"]
        GAP["GlobalAvgPool\n256-d"]
        GMP["GlobalMaxPool\n256-d"]
        CAT["Concat → 512-d"]
        NECK["LayerNorm(512) → Dropout(0.4)"]
        GAP --> CAT
        GMP --> CAT
        CAT --> NECK
    end

    subgraph HEADS["v1 Classification Heads"]
        H1["Primary Head: Malignancy\n1 logit (Benign vs Malignant)"]
        H2["Aux Head: main_class_1\n7 classes"]
    end

    IN --> S1
    S3 --> B1
    B4 --> GAP
    B4 --> GMP
    NECK --> H1
    NECK --> H2
```

### Inside a Single Residual + SE (ResSE) Block

```mermaid
flowchart TD
    X["Block Input (x)"]
    C1["Conv 3×3 → BN → SiLU"]
    C2["Conv 3×3 → BN (gamma=0 init)"]

    subgraph SE["Squeeze-and-Excitation (Channel Attention, r=4)"]
        SQ["GlobalAvgPool (C)"]
        EX["Linear(C → C/4) → SiLU → Linear(C/4 → C) → Sigmoid"]
        SQ --> EX
    end

    MUL["Channel-wise Scale (×)"]
    DP["DropPath (Stochastic Depth)"]
    SKIP["Skip Connection\n(Identity or 1×1 Conv if stride/ch changes)"]
    ADD["Add (+) → SiLU"]
    OUT["Block Output"]

    X --> C1 --> C2
    C2 --> SQ
    C2 --> MUL
    EX --> MUL
    MUL --> DP --> ADD
    X --> SKIP --> ADD
    ADD --> OUT
```

### Architectural Notes
* **Why drop `super_class` head in v1:** `main_class_1` already implies `super_class`, so keeping just `malignancy` + `main_class_1` avoids redundant heads.
* **v2 Hierarchical Head Option:** Predict ~15–20 merged fine-grained classes (merging rare subclasses with <30 images, and merging AK into malignant as "actionable") and derive $P(\text{malignant})$ by summing the softmax over malignant leaves.
* **Weight Initialization:** Kaiming (He) normal for convolutions; zero-init the final `BatchNorm` `gamma` in each residual block so blocks start near identity.
* **Optional Ablation:** Compare `Concat(GAP, GMP)` against learnable **GeM pooling** (`p` initialized to 3.0).

---

## 3. Loss, Imbalance & Regularization (Kept Clean for v1)

To avoid over-stacking regularizers (which causes underfitting and hides what works), v1 uses a **minimal, well-behaved combination**:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{malignancy}} + 0.3\,\mathcal{L}_{\text{main\_class\_1}}$$

* **Primary head (`malignancy`):** Plain `BCEWithLogitsLoss` (or mild `pos_weight = 3.0`, roughly $\sqrt{\text{ratio}}$) — **no Focal Loss** in v1. ROC-AUC is threshold-invariant, and threshold tuning handles the operating point cleanly.
* **Auxiliary head (`main_class_1`):** Cross-Entropy (soft-target CE when Mixup is active).
* **Mixup only (no simultaneous label smoothing):** `Mixup(alpha=0.2)` applied to 50% of batches. **Important:** both `malignancy` and `main_class_1` targets are mixed with the **exact same $\lambda$ and batch permutation**.
* **Indeterminate (AK, `n=58`):** Excluded in v1 (matches binary baseline); in v2, merge AK into malignant ("actionable lesion") rather than training a tiny 3rd class.

---

## 4. Data Pipeline & Augmentations (A100-Tuned)

1. **Splits & Reproducibility:**
   * Drop the 3 train/test-overlapping patients from the **train pool** (keep official test untouched).
   * Build 5-fold `StratifiedGroupKFold` grouped by `study_patient_id` and **stratified on `main_class_1`** (ensures melanoma, keratinocytic, vascular, etc. spread evenly across folds).
   * Save the exact `isic_id → fold` mapping as a CSV so every model and ablation uses identical splits.
2. **One-Time Session Cache (No Upsampling, No Aspect-Ratio Shortcut):**
   * Unzip `derm12345.zip` to `/content/derm12345`.
   * **Square center-crop** every image (`min(H, W) × min(H, W)`), then resize once to **`512×512`** into `/content/derm12345_512/` (using multiprocessing).
   * *Optional A100 speedup:* `512×512` `uint8` for the ~9.8k train images is ~7.7 GB — fits easily in Colab A100 CPU RAM (~83 GB) or even GPU VRAM (40 GB) with GPU-side `torchvision.transforms.v2` augmentations, eliminating CPU bottlenecks completely.
3. **Training Augmentations (384×384 crops from 512×512 cache):**
   * `RandomResizedCrop(384, scale=(0.75, 1.0), ratio=(0.9, 1.1))` (downsamples from 512 → sharp details)
   * **Dihedral group:** random 90° multiples (`0°, 90°, 180°, 270°`) + Horizontal & Vertical flips (zero black corners!)
   * Small affine jitter (`±15°` rotation, `±5%` translation) with **`padding_mode="reflection"`** (no artificial black-corner cues)
   * Mild `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02)`
   * `RandomErasing(p=0.2, scale=(0.02, 0.1))`
   * **DERM12345 train-split RGB mean/std** normalization (computed on training fold, not ImageNet constants).

---

## 5. Training Recipe (A100 Native)

| Setting | Value | Rationale |
|---|---|---|
| Precision & Layout | **BF16** (`autocast(dtype=torch.bfloat16)`) + **TF32** + `channels_last` | Native A100 speed, FP32 dynamic range, no `GradScaler` needed |
| Compilation | `torch.compile(model)` + `drop_last=True` on train loader | ~20–30% speedup; `drop_last=True` avoids recompiling on final partial batch |
| Optimizer | `AdamW(lr=1e-3, weight_decay=0.03)` | **Exclude BN, LayerNorm, and bias params from weight decay**; tune `wd ∈ {0.02, 0.05}` |
| Schedule | **Fixed 80 epochs**: 5-epoch linear warmup → `CosineAnnealingLR` to `1e-5` | **No early stopping** — let cosine decay finish so LR reaches its low-loss valley |
| Model EMA | **`decay = 0.999`** (tracking both weights and BN buffers) | Smooths validation noise across ~8 epochs; evaluate **final EMA weights** |
| Stability | Gradient clipping (`max_norm = 1.0`) | Prevents early gradient spikes from random init |

---

## 6. Evaluation, Thresholding & Diagnostics

* **Threshold Selection:**
  * Single-fold v1: tune threshold on Fold 0 val (note ±3% uncertainty with ~186 positives).
  * 5-fold ensemble: tune threshold on **pooled Out-Of-Fold (OOF)** predictions across all 5 folds, then lock it before touching the test set.
* **8× Test-Time Augmentation (TTA):** Average probabilities across 4 rotations (`0°, 90°, 180°, 270°`) × 2 flips.
* **Required Metrics (logged to JSON next to every checkpoint):**
  1. Overall Test **ROC-AUC** & **PR-AUC** with **patient-level bootstrap 95% CIs** (1,000 resamples).
  2. **Shortcut Audit:** Size-only baseline AUC (`0.7216`) + **AUC within each major resolution/device group** (`768×576`, `1920×1080`, `4032×3024`, `2048×1536`).
  3. **Subtype Recall:** Separate recall for **melanoma**, **keratinocytic (BCC/SCC)**, and remaining malignant subtypes.
  4. Balanced Accuracy, Precision, F1, and Confusion Matrix at the locked val threshold.
* **Visual Debugging:** Grad-CAM overlays on false negatives, false positives, and specifically the `2048×1536` high-malignancy device group.

---

## 7. Estimated Runtime on Colab A100 (40GB)

| Step | CPU-Augmented (PIL) | RAM/GPU-Cached (`transforms.v2`) | Notes |
|---|---:|---:|---|
| Unzip `derm12345.zip` to `/content/` | ~20 sec | ~20 sec | Once per session |
| Center-crop + pre-resize to `512×512` | ~30 sec | ~30 sec | Once per session |
| **1 Fold × 80 epochs** (`BS=64`, `384²`, BF16) | **~20–35 min** | **~8–15 min** | Depends on whether CPU JPEG/PIL augs bottleneck the A100 |
| **Full 5-Fold Ensemble (5 × 80 epochs)** | ~1.5–2.5 hrs | **~40–75 min** | Checkpoints saved to Drive after each fold |
| 8× TTA Test Evaluation (2,485 images) | ~25 sec / fold | ~10 sec / fold | Fast in BF16 |
| *(Optional v2)* SSL Pretraining (SimCLR, **train split only**, 150 epochs) | — | ~25–40 min | 100% no external weights; never include test images |

---

## 8. Step-by-Step Build Plan

1. **Step 1 — Shared Splits & Shortcut Audit:** Save the 5-fold `main_class_1`-stratified patient-grouped split CSV (minus the 3 overlap patients from train) and add the device-stratified AUC audit.
2. **Step 2 — Fair Baseline Reference:** Update the pretrained ResNet34 baseline with the same **square center-crop** preprocessing and re-score with the shortcut audit + melanoma recall.
3. **Step 3 — Build v1 From-Scratch Notebook (`notebooks/colab/03_train_from_scratch_a100_colab.ipynb`):**
   * `3.21M` SE-ResNet (`384×384`), BF16 + `channels_last` + `torch.compile`, Mixup, fixed 80-epoch cosine schedule, EMA `0.999`, `QUICK_SMOKE_TEST` toggle, Fold 0 first.
   * Goal for v1: verify the from-scratch model learns genuine lesion features (**strong within-device AUC** + clean Grad-CAMs).
4. **Step 4 — Scale & Iterate (v2):**
   * Width comparison (`3.21M` vs `5.81M`), full 5-fold ensemble + 8× TTA + pooled OOF thresholding, hierarchical fine-label head, and optional train-only SSL pretraining.
