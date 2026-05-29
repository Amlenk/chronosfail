"""
ChronosFail | Tests: Data Pipeline
====================================
Unit tests for src/data/make_dataset.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.make_dataset import (
    DEGRADING_SENSORS,
    SENSOR_COLS,
    _exponential_degradation,
    _generate_engine,
    compute_rul_and_event,
    engineer_rolling_features,
    generate_dataset,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def small_dataset():
    """Generate a small synthetic dataset for fast tests."""
    raw_df, eng_df = generate_dataset(n_engines=20, seed=99, rolling_window=5)
    return raw_df, eng_df


@pytest.fixture(scope="module")
def raw_df(small_dataset):
    return small_dataset[0]


@pytest.fixture(scope="module")
def engineered_df(small_dataset):
    return small_dataset[1]


# ---------------------------------------------------------------------------
# Degradation Profile Tests
# ---------------------------------------------------------------------------

class TestExponentialDegradation:
    def test_output_length(self):
        profile = _exponential_degradation(100)
        assert len(profile) == 100

    def test_starts_near_zero(self):
        profile = _exponential_degradation(200, stable_frac=0.3)
        stable_cycles = int(200 * 0.3)
        assert profile[:stable_cycles].max() == pytest.approx(0.0)

    def test_monotonically_increasing_after_stable(self):
        profile = _exponential_degradation(100, stable_frac=0.2)
        stable_cycles = int(100 * 0.2)
        degrading = profile[stable_cycles:]
        diffs = np.diff(degrading)
        assert (diffs >= -1e-9).all(), "Degradation should be non-decreasing"

    def test_ends_at_one(self):
        profile = _exponential_degradation(100)
        assert profile[-1] == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Engine Generation Tests
# ---------------------------------------------------------------------------

class TestGenerateEngine:
    def test_returns_dataframe(self):
        rng = np.random.default_rng(42)
        df = _generate_engine(1, max_cycles=50, is_censored=False, rng=rng)
        assert isinstance(df, pd.DataFrame)

    def test_correct_columns(self):
        rng = np.random.default_rng(42)
        df = _generate_engine(1, max_cycles=50, is_censored=False, rng=rng)
        expected_cols = {"engine_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"}
        assert expected_cols.issubset(df.columns)
        for s in SENSOR_COLS:
            assert s in df.columns

    def test_cycle_monotonically_increasing(self):
        rng = np.random.default_rng(42)
        df = _generate_engine(1, max_cycles=50, is_censored=False, rng=rng)
        assert list(df["cycle"]) == list(range(1, len(df) + 1))

    def test_censored_engine_shorter(self):
        rng = np.random.default_rng(42)
        full_df = _generate_engine(1, max_cycles=200, is_censored=False, rng=rng)
        rng2 = np.random.default_rng(42)
        cens_df = _generate_engine(1, max_cycles=200, is_censored=True, rng=rng2)
        assert len(cens_df) < len(full_df)


# ---------------------------------------------------------------------------
# RUL & Event Tests
# ---------------------------------------------------------------------------

class TestComputeRulAndEvent:
    def test_rul_at_last_cycle_is_zero(self, raw_df):
        last_cycles = raw_df.groupby("engine_id").last()
        # For uncensored engines, last RUL should be 0 (or capped at 0)
        uncensored = raw_df[raw_df["event"] == 1]
        if len(uncensored) == 0:
            pytest.skip("No uncensored engines in test dataset.")
        last_rul = (
            uncensored.groupby("engine_id")["RUL"].last()
        )
        assert (last_rul == 0).all(), "Last cycle RUL should be 0 for uncensored engines."

    def test_event_binary(self, raw_df):
        assert raw_df["event"].isin([0, 1]).all()

    def test_rul_non_negative(self, raw_df):
        assert (raw_df["RUL"] >= 0).all()

    def test_rul_capped(self, raw_df):
        assert raw_df["RUL"].max() <= 125, "RUL should be capped at max_rul_cap=125."


# ---------------------------------------------------------------------------
# Rolling Feature Tests
# ---------------------------------------------------------------------------

class TestEngineerRollingFeatures:
    def test_adds_roll_mean_columns(self, raw_df):
        eng_df = engineer_rolling_features(raw_df, window=5)
        for s in SENSOR_COLS:
            assert f"{s}_roll_mean" in eng_df.columns

    def test_adds_roll_std_columns(self, raw_df):
        eng_df = engineer_rolling_features(raw_df, window=5)
        for s in SENSOR_COLS:
            assert f"{s}_roll_std" in eng_df.columns

    def test_roll_std_non_negative(self, engineered_df):
        for s in SENSOR_COLS:
            col = f"{s}_roll_std"
            if col in engineered_df.columns:
                assert (engineered_df[col] >= -1e-9).all(), f"{col} has negative values"

    def test_no_nans_in_rolling_features(self, engineered_df):
        roll_cols = [c for c in engineered_df.columns if "_roll_" in c]
        assert not engineered_df[roll_cols].isna().any().any(), \
            "Rolling features should not contain NaN."


# ---------------------------------------------------------------------------
# Full Dataset Shape Tests
# ---------------------------------------------------------------------------

class TestGenerateDataset:
    def test_engineered_df_has_more_columns(self, raw_df, engineered_df):
        assert engineered_df.shape[1] > raw_df.shape[1]

    def test_engine_count(self, raw_df):
        assert raw_df["engine_id"].nunique() == 20

    def test_no_duplicate_engine_cycle_pairs(self, raw_df):
        duplicates = raw_df.duplicated(subset=["engine_id", "cycle"]).sum()
        assert duplicates == 0

    def test_required_columns_present(self, engineered_df):
        for col in ["engine_id", "cycle", "RUL", "event"]:
            assert col in engineered_df.columns, f"Missing column: {col}"
