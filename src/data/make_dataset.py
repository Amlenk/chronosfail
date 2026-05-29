"""
ChronosFail | Stage 2: Data Pipeline
=====================================
Synthetic NASA CMAPSS-style turbofan degradation dataset generator.

Features:
  - Generates N engines with stochastic degradation profiles
  - Computes Remaining Useful Life (RUL) and censoring indicator
  - Engineers rolling mean/std features across all sensor channels
  - Saves final artefact to data/processed/train_engineered.parquet

Usage:
    python src/data/make_dataset.py [--n-engines 200] [--seed 42]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from loguru import logger

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# Sensor Meta  (mimicking NASA CMAPSS 21 sensors + 3 op-settings)
# ---------------------------------------------------------------------------
OPERATIONAL_SETTINGS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS: List[str] = [f"sensor_{i:02d}" for i in range(1, 22)]
ALL_FEATURE_COLS = OPERATIONAL_SETTINGS + SENSOR_COLS

# Sensors that carry meaningful degradation signal in CMAPSS (based on prior art)
DEGRADING_SENSORS = [
    "sensor_02", "sensor_03", "sensor_04", "sensor_07", "sensor_08",
    "sensor_09", "sensor_11", "sensor_12", "sensor_13", "sensor_14",
    "sensor_15", "sensor_17", "sensor_20", "sensor_21",
]

# Sensors that are effectively constant / low signal-to-noise
NOISE_ONLY_SENSORS = [s for s in SENSOR_COLS if s not in DEGRADING_SENSORS]


# ---------------------------------------------------------------------------
# Degradation Model
# ---------------------------------------------------------------------------

def _exponential_degradation(
    n_cycles: int,
    stable_frac: float = 0.3,
    rate: float = 0.015,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Returns a degradation index signal for a single engine.

    The engine operates at a stable baseline for `stable_frac * n_cycles`
    before entering an exponential degradation phase.
    """
    if rng is None:
        rng = np.random.default_rng()

    stable_cycles = int(n_cycles * stable_frac)
    degrading_cycles = n_cycles - stable_cycles

    stable_phase = np.zeros(stable_cycles)
    t = np.arange(degrading_cycles)
    degrading_phase = np.expm1(rate * t) / np.expm1(rate * (degrading_cycles - 1))

    return np.concatenate([stable_phase, degrading_phase])


def _generate_engine(
    engine_id: int,
    max_cycles: int,
    is_censored: bool,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Simulate one engine's full operational history.

    Returns a DataFrame with shape (n_cycles, n_features).
    """
    n_cycles = max_cycles if not is_censored else rng.integers(
        int(max_cycles * 0.4), max_cycles
    )

    degradation = _exponential_degradation(
        n_cycles,
        stable_frac=rng.uniform(0.2, 0.5),
        rate=rng.uniform(0.008, 0.025),
        rng=rng,
    )

    rows = []
    for cycle_idx in range(n_cycles):
        d = degradation[cycle_idx]  # 0 → 1 over lifetime

        # Operational settings (random per flight condition)
        op1 = rng.choice([0.0, 0.84, 1.0])
        op2 = rng.uniform(0.0, 0.05)
        op3 = rng.integers(60, 100)

        # Sensor readings: baseline + noise + degradation signal
        sensor_vals = {}
        for s in SENSOR_COLS:
            baseline = rng.uniform(400, 1500)
            noise = rng.normal(0, baseline * 0.002)  # 0.2% instrument noise

            if s in DEGRADING_SENSORS:
                # Inject degradation trend (some sensors rise, some fall)
                direction = 1 if hash(s) % 2 == 0 else -1
                drift = direction * d * baseline * rng.uniform(0.05, 0.20)
            else:
                drift = 0.0

            sensor_vals[s] = baseline + noise + drift

        row = {
            "engine_id": engine_id,
            "cycle": cycle_idx + 1,
            "op_setting_1": op1,
            "op_setting_2": round(op2, 6),
            "op_setting_3": int(op3),
            **sensor_vals,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    return df


# ---------------------------------------------------------------------------
# RUL & Event Column
# ---------------------------------------------------------------------------

def compute_rul_and_event(
    df: pd.DataFrame,
    max_rul_cap: int = 125,
    censored_ids: set | None = None,
) -> pd.DataFrame:
    """
    Compute Remaining Useful Life and binary event indicator per engine.

    - RUL = (max_cycle - current_cycle)  (capped at max_rul_cap for piecewise)
    - event = 1 if engine ran to failure (uncensored), 0 if censored
    """
    if censored_ids is None:
        censored_ids = set()

    def _rul_for_group(grp: pd.DataFrame) -> pd.Series:
        max_c = grp["cycle"].max()
        rul = max_c - grp["cycle"]
        rul = rul.clip(upper=max_rul_cap)
        return rul

    df = df.copy()
    df["RUL"] = df.groupby("engine_id", group_keys=False).apply(
        _rul_for_group, include_groups=False
    ).reset_index(level=0, drop=True)
    df["event"] = df["engine_id"].apply(lambda eid: 0 if eid in censored_ids else 1)
    return df


# ---------------------------------------------------------------------------
# Feature Engineering: Rolling Statistics
# ---------------------------------------------------------------------------

def engineer_rolling_features(
    df: pd.DataFrame,
    window: int = 10,
) -> pd.DataFrame:
    """
    Compute per-engine rolling mean and std for each sensor column.

    Columns added: sensor_XX_roll_mean, sensor_XX_roll_std
    """
    logger.info(f"Engineering rolling features (window={window}) ...")
    df = df.sort_values(["engine_id", "cycle"]).copy()

    new_cols = {}
    for col in SENSOR_COLS:
        rolled = (
            df.groupby("engine_id")[col]
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )
        new_cols[f"{col}_roll_mean"] = rolled

        rolled_std = (
            df.groupby("engine_id")[col]
            .transform(lambda x: x.rolling(window, min_periods=1).std().fillna(0.0))
        )
        new_cols[f"{col}_roll_std"] = rolled_std

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    logger.info(f"  → Added {len(new_cols)} rolling feature columns.")
    return df


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def generate_dataset(
    n_engines: int = 200,
    seed: int = 42,
    censoring_rate: float = 0.20,
    max_rul_cap: int = 125,
    rolling_window: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full dataset generation pipeline.

    Returns:
        raw_df:       Unprocessed engine time-series
        engineered_df: Feature-engineered DataFrame ready for modelling
    """
    rng = np.random.default_rng(seed)
    logger.info(f"Generating dataset: {n_engines} engines, seed={seed}")

    n_censored = int(n_engines * censoring_rate)
    censored_ids = set(rng.choice(range(1, n_engines + 1), size=n_censored, replace=False))
    logger.info(f"  Censored engines: {n_censored} ({censoring_rate:.0%})")

    all_engines = []
    for eid in range(1, n_engines + 1):
        max_cycles = rng.integers(100, 400)
        is_censored = eid in censored_ids
        engine_df = _generate_engine(eid, max_cycles, is_censored, rng)
        all_engines.append(engine_df)

    logger.info("Concatenating engine data ...")
    raw_df = pd.concat(all_engines, ignore_index=True)
    logger.info(f"  Raw dataset shape: {raw_df.shape}")

    # Compute RUL and event indicator
    logger.info("Computing RUL and event indicator ...")
    raw_df = compute_rul_and_event(raw_df, max_rul_cap=max_rul_cap, censored_ids=censored_ids)

    # Engineer rolling features
    engineered_df = engineer_rolling_features(raw_df, window=rolling_window)

    # Normalize sensor columns (min-max per-column across entire dataset)
    logger.info("Normalizing sensor columns ...")
    for col in SENSOR_COLS:
        col_min = engineered_df[col].min()
        col_max = engineered_df[col].max()
        col_range = col_max - col_min
        if col_range > 0:
            engineered_df[col] = (engineered_df[col] - col_min) / col_range
        roll_mean_col = f"{col}_roll_mean"
        roll_std_col = f"{col}_roll_std"
        if roll_mean_col in engineered_df.columns:
            rm_min = engineered_df[roll_mean_col].min()
            rm_max = engineered_df[roll_mean_col].max()
            rm_range = rm_max - rm_min
            if rm_range > 0:
                engineered_df[roll_mean_col] = (
                    engineered_df[roll_mean_col] - rm_min
                ) / rm_range
        if roll_std_col in engineered_df.columns:
            rs_min = engineered_df[roll_std_col].min()
            rs_max = engineered_df[roll_std_col].max()
            rs_range = rs_max - rs_min
            if rs_range > 0:
                engineered_df[roll_std_col] = (
                    engineered_df[roll_std_col] - rs_min
                ) / rs_range

    logger.info(f"  Engineered dataset shape: {engineered_df.shape}")
    return raw_df, engineered_df


def save_datasets(raw_df: pd.DataFrame, engineered_df: pd.DataFrame) -> None:
    """Persist datasets to disk."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw_path = RAW_DIR / "raw_sensor_data.parquet"
    processed_path = PROCESSED_DIR / "train_engineered.parquet"

    raw_df.to_parquet(raw_path, index=False)
    engineered_df.to_parquet(processed_path, index=False)

    logger.success(f"Raw data saved        → {raw_path}")
    logger.success(f"Engineered data saved → {processed_path}")

    # Quick dataset summary
    logger.info("\n--- Dataset Summary ---")
    logger.info(f"  Engines           : {engineered_df['engine_id'].nunique()}")
    logger.info(f"  Total cycles      : {len(engineered_df):,}")
    logger.info(f"  Features          : {engineered_df.shape[1]}")
    logger.info(f"  Event rate        : {engineered_df.groupby('engine_id')['event'].first().mean():.2%}")
    logger.info(f"  Median RUL at EOL : {engineered_df[engineered_df['RUL']==0]['RUL'].count()} rows at RUL=0")
    logger.info(f"  RUL range         : [{engineered_df['RUL'].min()}, {engineered_df['RUL'].max()}]")
    logger.info("-" * 40)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ChronosFail – Synthetic CMAPSS Dataset Generator"
    )
    parser.add_argument("--n-engines", type=int, default=200,
                        help="Number of simulated engines (default: 200)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--censoring-rate", type=float, default=0.20,
                        help="Fraction of censored engines (default: 0.20)")
    parser.add_argument("--max-rul-cap", type=int, default=125,
                        help="Maximum RUL cap in cycles (default: 125)")
    parser.add_argument("--rolling-window", type=int, default=10,
                        help="Rolling stats window size (default: 10)")
    return parser.parse_args()


if __name__ == "__main__":
    # Configure loguru
    logger.remove()
    logger.add(sys.stderr, format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")

    args = parse_args()

    raw_df, engineered_df = generate_dataset(
        n_engines=args.n_engines,
        seed=args.seed,
        censoring_rate=args.censoring_rate,
        max_rul_cap=args.max_rul_cap,
        rolling_window=args.rolling_window,
    )

    save_datasets(raw_df, engineered_df)
    logger.success("✅ Data pipeline complete.")
