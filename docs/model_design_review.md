# Review: `from_scratch_model_design.md` (DERM12345, from scratch, Colab A100)

> **Date:** 2026-12-05 · **Status:** Open. Address before running the main experiments.

Reviewed against the design doc [from_scratch_model_design.md](from_scratch_model_design.md), the current code ([data.py](../src/skin_disease/data.py), [model.py](../src/skin_disease/model.py), [02_train_binary_baseline.py](../scripts/02_train_binary_baseline.py)), the saved baseline metrics (`outputs/models/binary_resnet34_metrics.json`), and checks run on the local `derm12345/` data.

**Verdict:** The overall direction is good. It uses patient-grouped CV, a compact network, strong augmentation, threshold tuning on validation, BF16, EMA and TTA. But there is **one serious data problem the doc misses (an acquisition-device shortcut)**, and **the parameter count is wrong by about 2.6×**. A few design choices also stack regularizers or loss tricks in ways that will make results hard to interpret.

---

## 1. Critical issues

### 1.1 Image resolution / device strongly predicts malignancy (shortcut risk)
The dataset contains **705 distinct image sizes**, and the malignant rate changes a lot by size:

| Image size | Benign | Malignant | Malignant rate |
|---|---|---|---|
| 768×576 | 5,698 | 475 | 7.7% |
| 1920×1080 | 3,734 | 36 | **1.0%** |
| 4032×3024 | 829 | 114 | 11.8% |
| 2048×1536 | 108 | 216 | **65.9%** |
| 1600×1200 | 10 | 16 | 61.5% |

A **"model" that only looks up the train-set malignant rate for each image size gets 0.72 ROC-AUC on the official test set.** The official test split has the same mix of sizes, so the test set will **not** expose this shortcut. It will reward it.

The design makes the shortcut easier to learn:
- `Resize((384,384))` / pre-resize to a **square** squashes 16:9 and 4:3 images differently. The aspect-ratio distortion then becomes a visible cue that tells the network which device took the image. The current baseline also does this, so the **0.976 baseline AUC probably includes some of this effect.**
- Device-specific vignetting, black borders and colour profiles survive the resize.

**Recommendations**
- Preprocess so aspect ratio is not a cue: **center-crop to a square** (dermoscopy lesions are usually centred), then resize. Or resize the short side and pad consistently.
- Add a **shortcut audit** to the evaluation section:
  - the size-only baseline AUC (report it next to the model)
  - **AUC stratified by device/resolution group**, especially within the 768×576 and 1920×1080 groups
  - Grad-CAM on the 2048×1536 group
- Apply the same preprocessing to the pretrained baseline before comparing the two.

### 1.2 The parameter count is ~9.2M, not ~3.5M
I counted parameters for the exact spec in the diagram: stem 32/32/48 → stages 64/128/256/384 with blocks [2,2,3,2], SE r=4, 1×1 projections, and heads. The total is **≈ 9.2M**. Stage 4 (384 channels) alone accounts for about 4.6M. If ~3.5M is the target, change the widths:

| Widths (stem → stages) | Params |
|---|---|
| 32,48 → 64/128/256/384 (as written) | 9.2M |
| 32,48 → 48/96/192/320 | 5.8M |
| 24,32 → 32/64/128/256 | **3.2M** |

Then decide which one you want. With about 7.9k training images per fold, I'd start near 3–6M and treat width as a hyperparameter.

### 1.3 The 3-class "indeterminate" head (v2) isn't viable
Actinic keratosis has **47 train / 11 test** images, so each validation fold gets about 9. A separate class can't be learned or evaluated at those numbers. Pick one of these:
- **merge AK into malignant** (as a clinically "actionable" class), or
- keep the target binary and add AK only as a class in the auxiliary `label` head.

---

## 2. Factual corrections to §1 of the doc

| Doc says | Actual |
|---|---|
| ~9,871 train / ~2,474 test | **9,860 / 2,485** |
| "Zero patient leakage" | True for your train/val folds. But **3 patients appear in both the official train and test splits.** Either remove them from the train pool or state this explicitly. |
| Malignancy "~10:1" | Correct. But the doc doesn't mention that malignant = **747 keratinocytic (BCC/SCC, 64%) + 400 melanoma (34%)** + 16 Kaposi + 4 DFSP. Your "malignant" detector is mostly a BCC detector, so **melanoma recall should be reported separately.** |
| `main_class_1` aux is extra regularization | `main_class_1` almost determines malignancy (`melanoma` is 100% malignant; `banal`, `dysplastic` and `lentigo` are 100% benign). Only `keratinocytic` is mixed. The 40-class `label` maps **exactly** to malignancy. See §3.1. |
| — (not mentioned) | All malignant labels are histopathology-confirmed. Benign labels have no confirmation type. Expect some label noise on the benign side. |

---

## 3. Architecture

**Good:**
- 3×3 stem with gentle downsampling
- residual + BN + SiLU
- zero-γ init and Kaiming init
- SE blocks
- GAP+GMP concat
- DropPath 0→0.15

These are all standard, sensible choices for a from-scratch model.

### 3.1 Restructure the multi-task heads around the hierarchy
The labels are nested (`label` → `main_class_1` → `malignancy`), so the "aux" heads mostly repeat the main target rather than adding independent signal. Options, from simplest to most principled:
1. **Keep the current setup** and just treat the loss weights as tunable. This is fine for v1.
2. **Hierarchical head (recommended for v2):** predict a merged fine-grained label (about 15–20 groups; merge labels with fewer than ~30 images). Derive P(malignant) by **summing the softmax over malignant leaves**. Optionally keep a direct binary head and average the two. This keeps predictions consistent across levels and makes per-subtype analysis free.
3. Drop the `super_class` head. It is almost entirely implied by `main_class_1` and adds little.

### 3.2 Smaller notes
- **Post-add SiLU:** with zero-γ init, a pre-activation or "no activation after add" block keeps a cleaner identity path. This is minor.
- **SE reduction C/4** is fine; the overhead is about 3% of conv params.
- **GMP** can be noisy from scratch. **GeM pooling** (learnable p) is a good alternative or addition.
- Use `channels_last` memory format on A100 with BF16. It gives a free speedup for convs.
- **Exclude BN/bias/LayerNorm params from weight decay.**

---

## 4. Loss, imbalance and regularization

### 4.1 Too many imbalance and softening mechanisms at once
The doc layers Focal Loss **or** `pos_weight`, Mixup soft targets, label smoothing, class weighting on aux heads, dropout 0.4, DropPath, wd, EMA and strong augmentation. Applied together, this tends to **underfit a small from-scratch model**, and you won't be able to tell which piece helps.
- **ROC-AUC doesn't depend on class weighting.** Threshold tuning already handles the operating point. Start with **plain BCE**, or BCE with a mild `pos_weight` around √ratio ≈ 3, and **no focal loss**. Add one mechanism at a time.
- **Focal loss + Mixup** don't combine cleanly: focal down-weights "easy" examples, while Mixup makes every target soft. Pick one.
- **Label smoothing + Mixup** both soften targets. Use one of them.
- With Mixup and multiple heads, **every head must be mixed with the same λ and permutation.** The doc should say this explicitly.

### 4.2 Threshold selection
- About 186 malignant images per validation fold means "recall ≥ 95%" has roughly a **±3% confidence interval**. Choose the threshold on **pooled out-of-fold (OOF) predictions** from all 5 folds, not on fold 0 alone.
- For the 5-fold ensemble, keep in mind that averaged probabilities are calibrated slightly differently from single-model OOF predictions. Note this, or recalibrate.

---

## 5. Data pipeline and augmentation

| Item | Issue | Suggestion |
|---|---|---|
| Pre-resize to 384 then `RandomResizedCrop(384, scale=0.75–1)` | Every crop is **upsampled** (blurry fine structure) | Pre-resize to **448–512** short side (after square center-crop), then RRC to 384 |
| Square resize | Aspect-ratio shortcut (§1.1) | Center-crop to square first |
| `RandomRotation(180)` | Black corners on square crops are an artificial cue | Use dihedral (90° multiples + flips) plus a small affine with `fill`/reflect, or a circular mask |
| `ColorJitter` | Fine, keep hue small | Consider mild per-image colour constancy (shades-of-gray), a known help for dermoscopy across devices |
| `RandomErasing` "simulates hair" | It doesn't really | Fine as regularization; for hair, a synthetic hair-overlay aug would be more realistic |
| Fold stratification | `data.py` stratifies on binary target only | Stratify on `main_class_1` (or `label`) so melanoma/lentigo/vascular spread evenly across folds |

**A100 throughput:** the doc correctly says decoding is the bottleneck, but there is a much better fix than more workers. The whole dataset at 384² uint8 is **about 5.5 GB (about 9.7 GB at 512²)**, which **fits on the A100's 40 GB**. Load it once as a GPU tensor and run augmentations on the GPU (torchvision v2 on tensors, or kornia). This removes the CPU/DataLoader bottleneck entirely. Without it, I'd expect the **6–10 s/epoch estimate to be optimistic**. Colab's vCPUs doing PIL rotation and jitter at 384² will more likely give 15–30 s/epoch, so plan for **20–40 min per fold**.

---

## 6. Training recipe

- **Early stopping (patience 15) conflicts with an 80-epoch cosine schedule.** It can stop before the LR has decayed, which wastes the main benefit of cosine. Use a fixed schedule and evaluate the **EMA weights at the end**, or select on a smoothed val metric. Picking the best epoch on a noisy validation AUC (SE ≈ 0.005–0.01) gives optimistic numbers.
- **EMA decay 0.995** with about 124 steps per epoch averages over only ~1.6 epochs. **0.998–0.999** fits better. Make sure BN buffers are EMA'd or copied.
- `torch.compile`: use `drop_last=True` on the train loader to avoid recompiling for the last partial batch.
- AdamW wd = 0.02 is actually on the *low* side for from-scratch convnets (0.05 is common). Tune it in {0.02, 0.05}.

---

## 7. Evaluation and expectations

- **Expect a gap with the pretrained baseline.** With about 8k images, a from-scratch CNN typically trails ImageNet transfer learning noticeably. Frame v1 success as "the from-scratch model learns real lesion features, measured by AUC *within* device groups", not "beats 0.976".
- Report **bootstrap CIs on test, resampling patients**, plus **melanoma-specific recall** and **AUC per device group**.
- **Optional SSL phase:** pretrain only on **train-split** images. Using official test images, even unlabeled, contaminates the final evaluation.

---

## 8. Suggested changes to the build plan (priority order)

1. Add the **size-only baseline and device-stratified AUC** to the evaluation. Re-score the existing ResNet34 with them.
2. Switch preprocessing to **square center-crop → 512 cache → RRC 384**, and re-run the pretrained baseline with it for a fair reference.
3. **Fix the widths** to match the intended parameter budget and correct the numbers in the doc.
4. v1 loss: **BCE (+mild pos_weight) + 0.3·CE(main_class_1)**, with Mixup **or** label smoothing, no focal loss. Fixed cosine schedule, EMA 0.999, no early stopping.
5. Folds stratified on `main_class_1`. Drop or flag the 3 train/test-overlap patients.
6. Use a GPU-resident dataset with GPU augmentation for throughput.
7. v2: hierarchical fine-label head, AK merged into malignant, then 5-fold ensemble + TTA, with thresholds tuned on pooled OOF predictions.

---

## 9. Publication considerations

This work is intended for a paper, so these points matter as much as the model itself.

### 9.1 Claims reviewers will challenge
- **Shortcut learning (§1.1)** is the most likely reason for rejection. Report the size-only baseline (0.72 test AUC) and the AUC within each device group. Show that the model's advantage holds *inside* groups. Turning this into a finding is a strength, not a weakness.
- **Why from scratch?** State the motivation clearly, e.g. licensing or domain gap of ImageNet, model size for deployment, or studying what can be learned from DERM12345 alone. Always report the pretrained baseline alongside it, trained with **identical** preprocessing, splits and evaluation.
- **The 3 train/test-overlap patients** must be disclosed, or removed with the removal documented.
- **Malignant ≠ melanoma.** Report melanoma, BCC and SCC separately so the headline AUC isn't read as a melanoma result.

### 9.2 Statistical reporting
- Report **95% CIs** for every test metric. Use a **patient-level bootstrap** (≥1,000 resamples), since images from the same patient are correlated.
- Compare models with a **paired** test on the same test images: DeLong for AUC, or a paired bootstrap of the AUC difference.
- Report **mean ± SD across the 5 CV folds and ≥3 seeds** for the main configuration. Single-run numbers on ~186 positives per fold are noisy.
- Fix the operating point (threshold) **before** looking at the test set, and report sensitivity/specificity at that point.
- Run **ablations** for each design component (SE, GAP+GMP, aux heads, Mixup, EMA, resolution). The current doc lists justifications but no planned ablations.

### 9.3 Generalization
- DERM12345 comes from one source with shared devices across splits. An **external test set** (e.g. ISIC 2019/2020, HAM10000, PAD-UFES for clinical images), even for the binary task only, would strengthen the paper considerably. Map labels carefully and report the mapping.
- At minimum, run a **leave-one-device-group-out** evaluation as a proxy for robustness to distribution shift.

### 9.4 Reproducibility
- Pin seeds (`torch`, `numpy`, `random`, DataLoader workers) and save the fold assignment (`isic_id → fold`) as a CSV in the repo. Every experiment should then use identical splits.
- Log each run's config, git commit, package versions (`uv.lock`) and hardware in a machine-readable form, e.g. a JSON next to each checkpoint.
- Keep a script that regenerates every dataset statistic in this review and in the paper (class counts, overlap patients, size-shortcut AUC).
- Plan to release code, fold splits and model weights. Check the DERM12345 licence terms (`derm12345/licenses/`) for what can be redistributed.

### 9.5 Reporting guidelines
- Follow a medical-imaging AI checklist such as **CLAIM** (Checklist for AI in Medical Imaging) or **TRIPOD+AI**. Many dermatology and medical-imaging venues expect one. Drafting the checklist early exposes gaps in the experimental plan.
- Include a **dataset characteristics table** (patients, images, class counts per split, devices/resolutions) and a **model card** (intended use, limitations, not for clinical diagnosis).
- Discuss **skin-tone coverage** as a limitation. DERM12345 has no Fitzpatrick annotations, so fairness across skin types cannot be assessed.
