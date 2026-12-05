"""Step 2: Binary Baseline Classifier (Benign vs Malignant) using Transfer Learning.

Trains a pretrained CNN (ResNet34 or EfficientNet-B0) in two phases:
  Phase 1 (warmup): Train only the classification head with the backbone frozen.
  Phase 2 (fine-tune): Unfreeze all layers and train with a lower learning rate.

Run:
    uv run python scripts/02_train_binary_baseline.py

Quick smoke test on a small subset:
    uv run python scripts/02_train_binary_baseline.py --max-train-samples 200 --max-val-samples 100 --warmup-epochs 1 --finetune-epochs 1
"""

from __future__ import annotations

import argparse
import json
import random

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from skin_disease.config import MODELS_OUTPUT_DIR
from skin_disease.data import (
    SkinLesionDataset,
    build_transforms,
    load_metadata,
    prepare_binary_splits,
)
from skin_disease.model import build_binary_model, get_device, unfreeze_all_layers


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "recall_malignant": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision_malignant": float(precision_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    total_samples = 0

    for images, targets in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(images).squeeze(1)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict]:
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for images, targets in tqdm(loader, desc="Eval ", leave=False):
        images = images.to(device)
        targets = targets.to(device)

        logits = model(images).squeeze(1)
        loss = criterion(logits, targets)

        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(targets.cpu().numpy())

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs)
    avg_loss = running_loss / max(total_samples, 1)
    return avg_loss, compute_metrics(y_true, y_prob)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a binary benign-vs-malignant baseline.")
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet34",
        choices=["resnet34", "efficientnet_b0"],
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=5)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Also evaluate the best checkpoint on the held-out official test set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = get_device()
    MODELS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device} | backbone: {args.backbone}")

    df = load_metadata()
    train_df, val_df, test_df = prepare_binary_splits(df, seed=args.seed)

    def sample_balanced(frame: pd.DataFrame, max_samples: int) -> pd.DataFrame:
        per_class = max(1, max_samples // 2)
        parts = [
            group.sample(n=min(len(group), per_class), random_state=args.seed)
            for _, group in frame.groupby("target")
        ]
        return pd.concat(parts, ignore_index=True)

    if args.max_train_samples is not None:
        train_df = sample_balanced(train_df, args.max_train_samples)
    if args.max_val_samples is not None:
        val_df = sample_balanced(val_df, args.max_val_samples)

    num_neg = int((train_df["target"] == 0).sum())
    num_pos = int((train_df["target"] == 1).sum())
    pos_weight = torch.tensor([num_neg / max(num_pos, 1)], dtype=torch.float32, device=device)

    print(
        f"Splits -> train: {len(train_df)} (malignant={num_pos}), "
        f"val: {len(val_df)} (malignant={int(val_df['target'].sum())}), "
        f"test: {len(test_df)} (malignant={int(test_df['target'].sum())})"
    )
    print(f"BCE pos_weight (benign/malignant ratio): {pos_weight.item():.2f}")

    train_tf, eval_tf = build_transforms(image_size=args.image_size)
    train_loader = DataLoader(
        SkinLesionDataset(train_df, transform=train_tf),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        SkinLesionDataset(val_df, transform=eval_tf),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = build_binary_model(backbone=args.backbone, freeze_backbone=True).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_auc = -1.0
    checkpoint_path = MODELS_OUTPUT_DIR / f"binary_{args.backbone}_best.pt"
    history: list[dict] = []

    def run_phase(phase_name: str, epochs: int, lr: float) -> None:
        nonlocal best_auc
        if epochs <= 0:
            return
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        print(f"\n--- Phase: {phase_name} ({epochs} epochs, lr={lr}) ---")
        for epoch in range(1, epochs + 1):
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, metrics = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            record = {
                "phase": phase_name,
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                **metrics,
            }
            history.append(record)

            print(
                f"[{phase_name} {epoch}/{epochs}] "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"AUC={metrics['roc_auc']:.4f} | bal_acc={metrics['balanced_accuracy']:.4f} | "
                f"F1={metrics['f1']:.4f} | recall(mal)={metrics['recall_malignant']:.4f}"
            )

            if metrics["roc_auc"] > best_auc:
                best_auc = metrics["roc_auc"]
                torch.save(
                    {
                        "backbone": args.backbone,
                        "image_size": args.image_size,
                        "val_roc_auc": best_auc,
                        "model_state_dict": model.state_dict(),
                    },
                    checkpoint_path,
                )

    run_phase("warmup", args.warmup_epochs, args.head_lr)
    unfreeze_all_layers(model)
    run_phase("finetune", args.finetune_epochs, args.finetune_lr)

    results = {"best_val_roc_auc": best_auc, "history": history}

    if args.evaluate_test and checkpoint_path.exists():
        print("\n--- Evaluating Best Checkpoint on Official Test Set ---")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        test_loader = DataLoader(
            SkinLesionDataset(test_df, transform=eval_tf),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        test_loss, test_metrics = evaluate(model, test_loader, criterion, device)
        results["test_loss"] = round(test_loss, 4)
        results["test_metrics"] = test_metrics
        print(
            f"TEST -> loss={test_loss:.4f} | AUC={test_metrics['roc_auc']:.4f} | "
            f"bal_acc={test_metrics['balanced_accuracy']:.4f} | "
            f"F1={test_metrics['f1']:.4f} | recall(mal)={test_metrics['recall_malignant']:.4f} | "
            f"CM={test_metrics['confusion_matrix']}"
        )

    metrics_path = MODELS_OUTPUT_DIR / f"binary_{args.backbone}_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2))
    print(f"\nBest val ROC-AUC: {best_auc:.4f}")
    print(f"Checkpoint saved: {checkpoint_path}")
    print(f"Metrics saved:    {metrics_path}")


if __name__ == "__main__":
    main()
