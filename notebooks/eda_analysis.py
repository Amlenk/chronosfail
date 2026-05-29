"""
ChronosFail | Stage 3: Exploratory Data Analysis
==================================================
Loads the engineered Parquet dataset and saves 5 publication-quality
figures to reports/figures/:

  01_rul_distribution.png      – RUL histogram with KDE + event overlay
  02_sensor_degradation.png    – Sensor trajectory curves per engine
  03_correlation_heatmap.png   – Feature–feature Pearson correlation
  04_sensor_outliers.png       – Boxplot outlier analysis across sensors
  05_kaplan_meier.png          – Kaplan-Meier survival curve baseline

Usage:
    python notebooks/eda_analysis.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering for server / CI environments

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from loguru import logger

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

PARQUET_PATH = PROCESSED_DIR / "train_engineered.parquet"

# ---------------------------------------------------------------------------
# Global Aesthetics
# ---------------------------------------------------------------------------
PALETTE_MAIN = "#4F86C6"
PALETTE_ACCENT = "#F26419"
PALETTE_DANGER = "#E63946"
PALETTE_SUCCESS = "#2DC653"

FONT_FAMILY = "DejaVu Sans"

plt.rcParams.update({
    "figure.facecolor": "#0F1117",
    "axes.facecolor": "#1A1D27",
    "axes.edgecolor": "#3A3F55",
    "axes.labelcolor": "#E0E0E0",
    "axes.titlecolor": "#FFFFFF",
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "xtick.color": "#A0A0B0",
    "ytick.color": "#A0A0B0",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "grid.color": "#2A2D3E",
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
    "legend.facecolor": "#1A1D27",
    "legend.edgecolor": "#3A3F55",
    "legend.labelcolor": "#E0E0E0",
    "text.color": "#E0E0E0",
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.facecolor": "#0F1117",
})

SENSOR_COLS = [f"sensor_{i:02d}" for i in range(1, 22)]
DEGRADING_SENSORS = [
    "sensor_02", "sensor_03", "sensor_04", "sensor_07", "sensor_08",
    "sensor_09", "sensor_11", "sensor_12", "sensor_13", "sensor_14",
]


# ---------------------------------------------------------------------------
# Helper: save figure with logging
# ---------------------------------------------------------------------------
def _save(fig: plt.Figure, filename: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.success(f"  Saved → {path}")


# ---------------------------------------------------------------------------
# Plot 1: RUL Distribution
# ---------------------------------------------------------------------------
def plot_rul_distribution(df: pd.DataFrame) -> None:
    logger.info("Plotting [1/5] RUL Distribution ...")

    # One row per engine at last observed cycle (EOL row)
    eol = df.groupby("engine_id").last().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Remaining Useful Life (RUL) Distribution", fontsize=18,
                 fontweight="bold", color="white", y=1.01)

    # --- Left: full cycle-level RUL histogram
    ax = axes[0]
    all_rul = df["RUL"].values
    bins = np.linspace(0, all_rul.max(), 60)

    for event_val, label, color in [(1, "Run-to-Failure", PALETTE_DANGER),
                                     (0, "Censored", PALETTE_MAIN)]:
        subset = df[df["event"] == event_val]["RUL"].values
        ax.hist(subset, bins=bins, alpha=0.7, color=color, label=label,
                edgecolor="none", density=True)

    # KDE overlay
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(all_rul, bw_method=0.15)
    x_range = np.linspace(0, all_rul.max(), 300)
    ax.plot(x_range, kde(x_range), color=PALETTE_ACCENT, lw=2.5,
            label="KDE (all)", linestyle="--")

    ax.set_xlabel("Remaining Useful Life (cycles)")
    ax.set_ylabel("Density")
    ax.set_title("RUL – Cycle-Level Distribution")
    ax.legend()
    ax.grid(True)

    # --- Right: Engine-level max RUL (lifetime) CDF
    ax2 = axes[1]
    lifetimes = df.groupby("engine_id")["cycle"].max().sort_values()
    cdf = np.arange(1, len(lifetimes) + 1) / len(lifetimes)

    ax2.step(lifetimes.values, cdf, color=PALETTE_MAIN, lw=2.5, where="post")
    ax2.fill_between(lifetimes.values, cdf, alpha=0.15, color=PALETTE_MAIN,
                     step="post")
    ax2.axvline(lifetimes.median(), color=PALETTE_ACCENT, lw=2, linestyle="--",
                label=f"Median = {lifetimes.median():.0f} cycles")

    ax2.set_xlabel("Engine Lifetime (cycles)")
    ax2.set_ylabel("Cumulative Probability")
    ax2.set_title("Engine Lifetime – Empirical CDF")
    ax2.legend()
    ax2.grid(True)

    fig.tight_layout()
    _save(fig, "01_rul_distribution.png")


# ---------------------------------------------------------------------------
# Plot 2: Sensor Degradation Trajectories
# ---------------------------------------------------------------------------
def plot_sensor_degradation(df: pd.DataFrame, n_engines: int = 30) -> None:
    logger.info("Plotting [2/5] Sensor Degradation Trajectories ...")

    sensors_to_plot = DEGRADING_SENSORS[:6]
    sample_engines = df["engine_id"].unique()[:n_engines]
    sample_df = df[df["engine_id"].isin(sample_engines)]

    n_cols = 3
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 10))
    fig.suptitle(
        f"Sensor Degradation Trajectories — {n_engines} Sample Engines",
        fontsize=18, fontweight="bold", color="white", y=1.02,
    )

    cmap = plt.cm.plasma
    engine_colors = {eid: cmap(i / n_engines)
                     for i, eid in enumerate(sample_engines)}

    for ax, sensor in zip(axes.flat, sensors_to_plot):
        for eid in sample_engines:
            eng_df = sample_df[sample_df["engine_id"] == eid].sort_values("cycle")
            # Plot as fraction of engine lifetime (normalised x-axis)
            max_cycle = eng_df["cycle"].max()
            x = eng_df["cycle"].values / max_cycle
            y = eng_df[f"{sensor}_roll_mean"].values
            ax.plot(x, y, lw=0.8, alpha=0.55, color=engine_colors[eid])

        ax.set_title(sensor.replace("_", " ").title())
        ax.set_xlabel("Normalised Lifetime (0=start, 1=failure)")
        ax.set_ylabel("Normalised Sensor Value")
        ax.grid(True)

    fig.tight_layout()
    _save(fig, "02_sensor_degradation.png")


# ---------------------------------------------------------------------------
# Plot 3: Correlation Heatmap
# ---------------------------------------------------------------------------
def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    logger.info("Plotting [3/5] Correlation Heatmap ...")

    # Use only last 10 cycles per engine to capture failure-mode correlations
    last_cycles = (
        df.groupby("engine_id")
        .apply(lambda g: g.nlargest(10, "cycle"))
        .reset_index(drop=True)
    )

    cols = DEGRADING_SENSORS + ["RUL"]
    corr = last_cycles[cols].corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(14, 11))
    fig.suptitle("Feature Correlation Heatmap (Near-Failure Window)",
                 fontsize=17, fontweight="bold", color="white", y=1.01)

    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(
        corr, mask=mask, cmap=cmap, center=0,
        vmin=-1, vmax=1,
        annot=True, fmt=".2f", annot_kws={"size": 9, "color": "white"},
        linewidths=0.5, linecolor="#0F1117",
        square=True, ax=ax,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    fig.tight_layout()
    _save(fig, "03_correlation_heatmap.png")


# ---------------------------------------------------------------------------
# Plot 4: Sensor Outlier Analysis (Boxplots)
# ---------------------------------------------------------------------------
def plot_sensor_outliers(df: pd.DataFrame) -> None:
    logger.info("Plotting [4/5] Sensor Outlier Boxplots ...")

    # Sample a random subset of cycles for speed
    sample = df.sample(n=min(10_000, len(df)), random_state=42)

    melt_cols = DEGRADING_SENSORS
    melted = sample[melt_cols].melt(var_name="Sensor", value_name="Value")

    fig, ax = plt.subplots(figsize=(18, 8))
    fig.suptitle("Sensor Value Distribution & Outlier Analysis",
                 fontsize=17, fontweight="bold", color="white", y=1.01)

    sns.boxplot(
        data=melted, x="Sensor", y="Value",
        palette="mako", linewidth=0.9,
        flierprops=dict(marker="o", markersize=3, alpha=0.5,
                        markerfacecolor=PALETTE_DANGER, markeredgewidth=0),
        ax=ax,
        width=0.6,
        boxprops=dict(alpha=0.85),
    )

    ax.set_xlabel("Sensor Channel", labelpad=10)
    ax.set_ylabel("Normalised Sensor Value", labelpad=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
    ax.grid(axis="y")

    # Annotate IQR whisker bounds
    for i, sensor in enumerate(melt_cols):
        q1, q3 = sample[sensor].quantile(0.25), sample[sensor].quantile(0.75)
        iqr = q3 - q1
        upper_fence = q3 + 1.5 * iqr
        n_outliers = ((sample[sensor] > upper_fence) |
                      (sample[sensor] < q1 - 1.5 * iqr)).sum()
        ax.text(i, ax.get_ylim()[1] * 0.97,
                f"{n_outliers}", ha="center", va="top",
                fontsize=8, color=PALETTE_DANGER, alpha=0.85)

    ax.text(0.5, 1.02, "Red numbers = outlier count (IQR rule)",
            transform=ax.transAxes, ha="center", fontsize=9,
            color=PALETTE_DANGER, alpha=0.8)

    fig.tight_layout()
    _save(fig, "04_sensor_outliers.png")


# ---------------------------------------------------------------------------
# Plot 5: Kaplan-Meier Baseline Survival Curve
# ---------------------------------------------------------------------------
def plot_kaplan_meier(df: pd.DataFrame) -> None:
    logger.info("Plotting [5/5] Kaplan-Meier Survival Curve ...")

    try:
        from lifelines import KaplanMeierFitter
    except ImportError:
        logger.warning("lifelines not installed — skipping KM plot.")
        return

    # One row per engine: duration = max cycle, event = 1/0
    eol = df.groupby("engine_id").agg(
        duration=("cycle", "max"),
        event=("event", "first"),
    ).reset_index()

    # Stratify by high vs low lifetime engines
    median_life = eol["duration"].median()
    eol["stratum"] = np.where(eol["duration"] >= median_life, "Long-life", "Short-life")

    fig, ax = plt.subplots(figsize=(13, 7))
    fig.suptitle("Kaplan-Meier Baseline Survival Curves",
                 fontsize=17, fontweight="bold", color="white", y=1.01)

    colors = {"Long-life": PALETTE_SUCCESS, "Short-life": PALETTE_DANGER, "All": PALETTE_MAIN}
    kmf = KaplanMeierFitter()

    # All engines
    kmf.fit(eol["duration"], event_observed=eol["event"], label="All Engines")
    kmf.plot_survival_function(
        ax=ax, ci_show=True, color=PALETTE_MAIN, lw=2.5,
        ci_alpha=0.15,
    )

    for stratum, color in [("Long-life", PALETTE_SUCCESS), ("Short-life", PALETTE_DANGER)]:
        mask = eol["stratum"] == stratum
        kmf.fit(
            eol.loc[mask, "duration"],
            event_observed=eol.loc[mask, "event"],
            label=stratum,
        )
        kmf.plot_survival_function(ax=ax, ci_show=True, color=color, lw=2,
                                   ci_alpha=0.10, linestyle="--")

    # Median survival annotation
    all_kmf = KaplanMeierFitter()
    all_kmf.fit(eol["duration"], event_observed=eol["event"])
    median_surv = all_kmf.median_survival_time_
    ax.axvline(median_surv, color=PALETTE_ACCENT, lw=1.5, linestyle=":",
               label=f"Median survival = {median_surv:.0f} cycles")
    ax.axhline(0.5, color=PALETTE_ACCENT, lw=1, linestyle=":", alpha=0.5)

    ax.set_xlabel("Time (Operational Cycles)", labelpad=10)
    ax.set_ylabel("Survival Probability  S(t)", labelpad=10)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper right")
    ax.grid(True)

    # Add at-risk table annotation
    ax.text(0.01, 0.04,
            f"N={len(eol)} engines | Event rate={eol['event'].mean():.1%} | "
            f"Censoring={1 - eol['event'].mean():.1%}",
            transform=ax.transAxes, fontsize=9, color="#A0A0B0")

    fig.tight_layout()
    _save(fig, "05_kaplan_meier.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    logger.remove()
    logger.add(sys.stderr,
               format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")

    logger.info(f"Loading dataset from {PARQUET_PATH} ...")
    if not PARQUET_PATH.exists():
        logger.error(
            f"Parquet file not found at {PARQUET_PATH}. "
            "Run `python src/data/make_dataset.py` first."
        )
        sys.exit(1)

    df = pd.read_parquet(PARQUET_PATH)
    logger.info(f"  Loaded {len(df):,} rows × {df.shape[1]} columns")

    plot_rul_distribution(df)
    plot_sensor_degradation(df)
    plot_correlation_heatmap(df)
    plot_sensor_outliers(df)
    plot_kaplan_meier(df)

    logger.success(f"\n✅ All 5 figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
