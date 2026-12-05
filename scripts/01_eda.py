"""Step 1: Exploratory Data Analysis (EDA) for DERM12345.

Run:
    uv run python scripts/01_eda.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from skin_disease.config import EDA_OUTPUT_DIR
from skin_disease.data import load_metadata


def save_malignancy_plot(df: pd.DataFrame) -> None:
    counts = df.groupby(["malignancy", "split"]).size().unstack(fill_value=0)
    ax = counts.plot(kind="bar", figsize=(7, 4), rot=0)
    ax.set_title("DERM12345: Malignancy Distribution by Split")
    ax.set_ylabel("Number of Images")
    ax.set_xlabel("Malignancy")
    for container in ax.containers:
        ax.bar_label(container, fontsize=9)
    plt.tight_layout()
    plt.savefig(EDA_OUTPUT_DIR / "malignancy_distribution.png", dpi=150)
    plt.close()


def save_subclass_plot(df: pd.DataFrame) -> None:
    counts = df["label"].value_counts()
    fig, ax = plt.subplots(figsize=(10, 9))
    counts.iloc[::-1].plot(kind="barh", ax=ax, color="#3b82f6")
    ax.set_title("DERM12345: Image Counts Across All 40 Subclasses (Log Scale)")
    ax.set_xlabel("Number of Images (log scale)")
    ax.set_xscale("log")
    for idx, val in enumerate(counts.iloc[::-1]):
        ax.text(val * 1.05, idx, str(val), va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(EDA_OUTPUT_DIR / "subclass_distribution.png", dpi=150)
    plt.close()


def save_sample_grid(df: pd.DataFrame, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    benign = df[df["malignancy"] == "benign"]
    malignant = df[df["malignancy"] == "malignant"]

    benign_samples = benign.iloc[rng.choice(len(benign), size=4, replace=False)]
    malignant_samples = malignant.iloc[rng.choice(len(malignant), size=4, replace=False)]
    samples = pd.concat([benign_samples, malignant_samples], ignore_index=True)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, (_, row) in zip(axes.flat, samples.iterrows()):
        with Image.open(row["image_path"]) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(f"{row['malignancy']} | {row['label']}\n{row['isic_id']}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Sample Images: Top Row = Benign, Bottom Row = Malignant", fontsize=12)
    plt.tight_layout()
    plt.savefig(EDA_OUTPUT_DIR / "sample_images.png", dpi=150)
    plt.close()


def main() -> None:
    EDA_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_metadata()

    print("=== DERM12345 Dataset Summary ===")
    print(f"Total rows:      {len(df):,}")
    print(f"Unique patients: {df['study_patient_id'].nunique():,}")
    print(f"Unique labels:   {df['label'].nunique()}")

    missing_count = int((~df["image_path"].map(lambda p: p.exists())).sum())
    print(f"Missing images:  {missing_count}")

    print("\n=== Official Split Counts ===")
    print(df["split"].value_counts().to_string())

    train_patients = set(df.loc[df["split"] == "train", "study_patient_id"])
    test_patients = set(df.loc[df["split"] == "test", "study_patient_id"])
    shared_patients = train_patients & test_patients
    print(f"Patients shared between official train & test: {len(shared_patients)}")

    print("\n=== Malignancy Breakdown (Count & %) ===")
    mal_counts = df["malignancy"].value_counts()
    mal_pct = (mal_counts / len(df) * 100).round(2)
    print(pd.DataFrame({"count": mal_counts, "percent": mal_pct}).to_string())

    print("\n=== Superclass x Malignancy ===")
    print(df.groupby(["super_class", "malignancy"]).size().to_string())

    label_counts = df["label"].value_counts()
    print("\n=== Top 5 Largest Subclasses ===")
    print(label_counts.head(5).to_string())
    print("\n=== Bottom 5 Smallest Subclasses ===")
    print(label_counts.tail(5).to_string())

    # Inspect a quick sample of image dimensions (opening all 12k is unnecessary for EDA)
    sample_paths = df["image_path"].sample(n=min(200, len(df)), random_state=42)
    sizes = []
    for path in sample_paths:
        with Image.open(path) as img:
            sizes.append(img.size)
    widths, heights = zip(*sizes)
    print("\n=== Image Dimensions (200-image sample) ===")
    print(f"Width  (px): min={min(widths)}, median={int(np.median(widths))}, max={max(widths)}")
    print(f"Height (px): min={min(heights)}, median={int(np.median(heights))}, max={max(heights)}")

    save_malignancy_plot(df)
    save_subclass_plot(df)
    save_sample_grid(df)
    print(f"\nSaved EDA plots to: {EDA_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
