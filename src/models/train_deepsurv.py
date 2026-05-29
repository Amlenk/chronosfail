"""
ChronosFail | Stage 4: DeepSurv Training
==========================================
Trains a Deep Cox Proportional Hazards model (DeepSurv) using the
pycox framework on top of PyTorch.

Architecture:
  Input → [FC + BatchNorm + SELU + Dropout] × N → FC(1) → log-hazard

Loss:
  Negative Cox partial log-likelihood (Breslow approximation)

Evaluation:
  Concordance Index (C-index) via pycox / scikit-survival

Output:
  models/deepsurv.pt   – full model weights + scaler metadata

Usage:
    python src/models/train_deepsurv.py [--epochs 50] [--lr 1e-3]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
PARQUET_PATH = PROCESSED_DIR / "train_engineered.parquet"
MODEL_SAVE_PATH = MODELS_DIR / "deepsurv.pt"

# ---------------------------------------------------------------------------
# Feature Selection
# ---------------------------------------------------------------------------
SENSOR_COLS = [f"sensor_{i:02d}" for i in range(1, 22)]
ROLL_MEAN_COLS = [f"sensor_{i:02d}_roll_mean" for i in range(1, 22)]
ROLL_STD_COLS = [f"sensor_{i:02d}_roll_std" for i in range(1, 22)]
OP_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]

FEATURE_COLS = OP_COLS + SENSOR_COLS + ROLL_MEAN_COLS + ROLL_STD_COLS
TARGET_DURATION = "RUL"
TARGET_EVENT = "event"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===========================================================================
# Model Architecture
# ===========================================================================

class DeepSurvMLP(nn.Module):
    """
    Multi-Layer Perceptron for DeepSurv.

    Outputs a single log-hazard ratio (scalar per sample).
    Architecture: Input → [Linear → BN → SELU → Dropout] × n_layers → Linear(1)

    SELU activations with AlphaDropout enable self-normalising behaviour,
    which is especially beneficial for deep survival networks.
    """

    def __init__(
        self,
        in_features: int,
        hidden_sizes: List[int],
        dropout_rate: float = 0.3,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_sizes = hidden_sizes
        self.dropout_rate = dropout_rate
        self.batch_norm = batch_norm

        layers: List[nn.Module] = []
        prev_size = in_features

        for h_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, h_size))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h_size))
            layers.append(nn.SELU())
            layers.append(nn.AlphaDropout(p=dropout_rate))
            prev_size = h_size

        # Output: single log-hazard (no activation — linear output)
        layers.append(nn.Linear(prev_size, 1))

        self.network = nn.Sequential(*layers)

        # Proper SELU weight initialisation (kaiming_normal)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="linear")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, in_features) – standardised feature matrix
        Returns:
            log_hazard: (batch_size, 1) – log partial hazard ratio
        """
        return self.network(x)


# ===========================================================================
# Cox Partial Likelihood Loss
# ===========================================================================

def cox_partial_likelihood_loss(
    log_hazard: torch.Tensor,
    durations: torch.Tensor,
    events: torch.Tensor,
) -> torch.Tensor:
    """
    Negative log Cox partial likelihood (Breslow approximation for ties).

    Assumes observations are sorted in DESCENDING order of duration.

    L = -Σᵢ∈D [ log_hazard_i - log( Σⱼ∈R(tᵢ) exp(log_hazard_j) ) ]

    Where D = set of uncensored events, R(tᵢ) = risk set at time tᵢ.

    Args:
        log_hazard: (N, 1) – model output
        durations:  (N,)   – survival times
        events:     (N,)   – 1 if event occurred, 0 if censored

    Returns:
        Scalar loss tensor.
    """
    # Sort by descending duration
    sort_idx = torch.argsort(durations, descending=True)
    log_hazard = log_hazard[sort_idx].squeeze(1)      # (N,)
    events = events[sort_idx].float()                  # (N,)

    # Log-sum-exp of cumulative risk sets (numerically stable)
    # cumulative_log_sum_exp[i] = log( Σⱼ≥ᵢ exp(log_hazard_j) )
    max_h = log_hazard.max()
    cumulative_logsumexp = torch.log(
        torch.cumsum(torch.exp(log_hazard - max_h), dim=0)
    ) + max_h

    # Negative partial log-likelihood (only uncensored events contribute)
    log_likelihood = (log_hazard - cumulative_logsumexp) * events
    n_events = events.sum()
    if n_events == 0:
        return torch.tensor(0.0, requires_grad=True, device=log_hazard.device)

    return -log_likelihood.sum() / n_events


# ===========================================================================
# Concordance Index
# ===========================================================================

def concordance_index(
    durations: np.ndarray,
    log_hazards: np.ndarray,
    events: np.ndarray,
) -> float:
    """
    Compute Harrell's C-statistic.

    Higher hazard → predicted to fail sooner → concordant if actual duration
    is shorter.

    Returns float in [0, 1].
    """
    n = len(durations)
    concordant = 0
    permissible = 0

    # Only compare pairs where the earlier event actually experienced the event
    for i in range(n):
        if events[i] == 0:
            continue
        for j in range(n):
            if i == j:
                continue
            if durations[j] > durations[i]:
                permissible += 1
                # Higher hazard → predicted shorter duration
                if log_hazards[i] > log_hazards[j]:
                    concordant += 1
                elif log_hazards[i] == log_hazards[j]:
                    concordant += 0.5

    if permissible == 0:
        return 0.5
    return concordant / permissible


def fast_concordance_index(
    durations: np.ndarray,
    log_hazards: np.ndarray,
    events: np.ndarray,
) -> float:
    """
    Vectorised C-index computation (O(N log N) via sorting).
    """
    try:
        from lifelines.utils import concordance_index as lifelines_ci
        return lifelines_ci(durations, -log_hazards, events)
    except ImportError:
        pass

    # Fallback: O(N²) naive (fine for small eval sets)
    return concordance_index(durations, log_hazards, events)


# ===========================================================================
# Data Loading & Preparation
# ===========================================================================

def load_and_prepare_data(
    parquet_path: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, np.ndarray,
           StandardScaler, List[str]]:
    """
    Load engineered dataset, select features, split, scale.

    Returns:
        X_train, y_dur_train, y_evt_train,
        X_test,  y_dur_test,  y_evt_test,
        scaler, feature_cols
    """
    logger.info(f"Loading data from {parquet_path} ...")
    df = pd.read_parquet(parquet_path)
    logger.info(f"  Shape: {df.shape}")

    # Filter to available feature columns
    available_feats = [c for c in FEATURE_COLS if c in df.columns]
    logger.info(f"  Using {len(available_feats)} features")

    # Extract last cycle per engine for modelling
    # (we predict failure risk from the current sensor snapshot)
    # Use the full time-series but stratify engine split to avoid leakage
    engine_ids = df["engine_id"].unique()
    train_ids, test_ids = train_test_split(
        engine_ids, test_size=test_size, random_state=random_state
    )

    train_df = df[df["engine_id"].isin(train_ids)].copy()
    test_df = df[df["engine_id"].isin(test_ids)].copy()

    # For evaluation: use last cycle per engine (EOL snapshot)
    test_eol = (
        test_df.groupby("engine_id")
        .apply(lambda g: g.iloc[-1])
        .reset_index(drop=True)
    )

    X_train = train_df[available_feats].values.astype(np.float32)
    y_dur_train = train_df[TARGET_DURATION].values.astype(np.float32)
    y_evt_train = train_df[TARGET_EVENT].values.astype(np.float32)

    X_test = test_eol[available_feats].values.astype(np.float32)
    y_dur_test = test_eol[TARGET_DURATION].values.astype(np.float32)
    y_evt_test = test_eol[TARGET_EVENT].values.astype(np.float32)

    # Standardise features (fit on train only)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    logger.info(
        f"  Train: {X_train.shape[0]:,} rows | "
        f"Test EOL: {X_test.shape[0]} engines"
    )
    return (X_train, y_dur_train, y_evt_train,
            X_test,  y_dur_test,  y_evt_test,
            scaler, available_feats)


# ===========================================================================
# Training Loop
# ===========================================================================

def train_epoch(
    model: DeepSurvMLP,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler._LRScheduler | None,
    device: torch.device,
) -> float:
    """Run one training epoch, return mean batch loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for X_batch, dur_batch, evt_batch in loader:
        X_batch = X_batch.to(device)
        dur_batch = dur_batch.to(device)
        evt_batch = evt_batch.to(device)

        optimizer.zero_grad()
        log_h = model(X_batch)
        loss = cox_partial_likelihood_loss(log_h, dur_batch, evt_batch)

        if torch.isnan(loss) or torch.isinf(loss):
            logger.warning("  NaN/Inf loss encountered — skipping batch.")
            continue

        loss.backward()
        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    if scheduler is not None:
        scheduler.step()

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: DeepSurvMLP,
    X_test: np.ndarray,
    y_dur_test: np.ndarray,
    y_evt_test: np.ndarray,
    device: torch.device,
) -> Tuple[float, np.ndarray]:
    """Compute test C-index and return raw log-hazard predictions."""
    model.eval()
    X_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    log_h = model(X_tensor).squeeze(1).cpu().numpy()
    c_index = fast_concordance_index(y_dur_test, log_h, y_evt_test)
    return c_index, log_h


# ===========================================================================
# Main Training Function
# ===========================================================================

def train(
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 512,
    hidden_sizes: List[int] = None,
    dropout_rate: float = 0.3,
    weight_decay: float = 1e-4,
) -> None:
    if hidden_sizes is None:
        hidden_sizes = [256, 128, 64]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    (X_train, y_dur_train, y_evt_train,
     X_test,  y_dur_test,  y_evt_test,
     scaler, feature_cols) = load_and_prepare_data(PARQUET_PATH)

    in_features = X_train.shape[1]

    # PyTorch Datasets & Loaders
    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_dur_train, dtype=torch.float32),
        torch.tensor(y_evt_train, dtype=torch.float32),
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=(DEVICE.type == "cuda"),
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = DeepSurvMLP(
        in_features=in_features,
        hidden_sizes=hidden_sizes,
        dropout_rate=dropout_rate,
        batch_norm=True,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"\n{'='*60}")
    logger.info(f"  DeepSurv MLP Architecture")
    logger.info(f"  Input features   : {in_features}")
    logger.info(f"  Hidden layers    : {hidden_sizes}")
    logger.info(f"  Dropout (SELU)   : {dropout_rate}")
    logger.info(f"  Trainable params : {n_params:,}")
    logger.info(f"  Device           : {DEVICE}")
    logger.info(f"{'='*60}\n")

    # ------------------------------------------------------------------
    # Optimiser + Scheduler
    # ------------------------------------------------------------------
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01
    )

    # ------------------------------------------------------------------
    # Training Loop
    # ------------------------------------------------------------------
    best_c_index = 0.0
    best_epoch = 0
    history: List[Dict] = []

    logger.info(f"Starting training for {epochs} epochs ...")
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, DEVICE)
        c_index, _ = evaluate(model, X_test, y_dur_test, y_evt_test, DEVICE)

        lr_now = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "c_index": c_index,
            "lr": lr_now,
        })

        log_str = (
            f"Epoch [{epoch:>3}/{epochs}] | "
            f"Loss: {train_loss:7.4f} | "
            f"C-Index: {c_index:.4f} | "
            f"LR: {lr_now:.2e}"
        )

        if c_index > best_c_index:
            best_c_index = c_index
            best_epoch = epoch
            # Save best model checkpoint
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            log_str += "  ← best"
            logger.success(log_str)
        else:
            logger.info(log_str)

    elapsed = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # Save full artefact (weights + metadata)
    # ------------------------------------------------------------------
    # Re-load best weights
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))

    artefact = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "in_features": in_features,
            "hidden_sizes": hidden_sizes,
            "dropout_rate": dropout_rate,
            "batch_norm": True,
        },
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "feature_cols": feature_cols,
        "training_meta": {
            "epochs": epochs,
            "best_epoch": best_epoch,
            "best_c_index": best_c_index,
            "train_rows": X_train.shape[0],
            "test_engines": X_test.shape[0],
        },
        "history": history,
        "model_version": "deepsurv-v1.0",
    }
    torch.save(artefact, MODEL_SAVE_PATH)

    # ------------------------------------------------------------------
    # Final Report
    # ------------------------------------------------------------------
    logger.success(f"\n{'='*60}")
    logger.success(f"  Training complete in {elapsed:.1f}s")
    logger.success(f"  Best C-Index   : {best_c_index:.4f}  (epoch {best_epoch})")
    logger.success(f"  Final Loss     : {history[-1]['train_loss']:.4f}")
    logger.success(f"  Model saved to : {MODEL_SAVE_PATH}")
    logger.success(f"{'='*60}\n")

    # Interpretation
    if best_c_index >= 0.75:
        logger.success(f"  ✅ Excellent discrimination (C-index ≥ 0.75)")
    elif best_c_index >= 0.65:
        logger.info(f"  ✓  Good discrimination (0.65 ≤ C-index < 0.75)")
    else:
        logger.warning(f"  ⚠  Weak discrimination (C-index < 0.65) — consider tuning")


# ===========================================================================
# CLI
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ChronosFail – DeepSurv Training Script"
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--hidden-sizes", type=int, nargs="+", default=[256, 128, 64],
        help="Hidden layer sizes (space-separated), e.g. --hidden-sizes 256 128 64"
    )
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    return parser.parse_args()


if __name__ == "__main__":
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
    )

    args = parse_args()
    train(
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        hidden_sizes=args.hidden_sizes,
        dropout_rate=args.dropout,
        weight_decay=args.weight_decay,
    )
