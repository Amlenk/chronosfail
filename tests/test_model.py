"""
ChronosFail | Tests: DeepSurv Model
=====================================
Unit tests for src/models/train_deepsurv.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train_deepsurv import (
    DeepSurvMLP,
    cox_partial_likelihood_loss,
    fast_concordance_index,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_model():
    return DeepSurvMLP(in_features=10, hidden_sizes=[32, 16], dropout_rate=0.1)


@pytest.fixture
def batch_tensors():
    torch.manual_seed(42)
    N = 64
    x = torch.randn(N, 10)
    durations = torch.randint(1, 200, (N,)).float()
    events = torch.bernoulli(torch.full((N,), 0.7))
    return x, durations, events


# ---------------------------------------------------------------------------
# Architecture Tests
# ---------------------------------------------------------------------------

class TestDeepSurvMLP:
    def test_forward_output_shape(self, small_model, batch_tensors):
        x, _, _ = batch_tensors
        small_model.eval()
        with torch.no_grad():
            out = small_model(x)
        assert out.shape == (64, 1), f"Expected (64, 1), got {out.shape}"

    def test_output_is_scalar_per_sample(self, small_model, batch_tensors):
        x, _, _ = batch_tensors
        small_model.eval()
        with torch.no_grad():
            out = small_model(x)
        assert out.squeeze().shape == (64,)

    def test_different_inputs_give_different_outputs(self, small_model):
        small_model.eval()
        x1 = torch.randn(1, 10)
        x2 = torch.randn(1, 10)
        with torch.no_grad():
            o1 = small_model(x1)
            o2 = small_model(x2)
        # With random weights, outputs should differ
        assert not torch.allclose(o1, o2, atol=1e-4), \
            "Different inputs should give different log-hazards."

    def test_gradients_flow(self, small_model, batch_tensors):
        x, durations, events = batch_tensors
        small_model.train()
        out = small_model(x)
        loss = cox_partial_likelihood_loss(out, durations, events)
        loss.backward()
        for name, param in small_model.named_parameters():
            if param.requires_grad and param.grad is not None:
                assert not torch.isnan(param.grad).any(), \
                    f"NaN gradient in {name}"

    def test_deep_architecture(self):
        model = DeepSurvMLP(in_features=50, hidden_sizes=[256, 128, 64, 32])
        x = torch.randn(8, 50)
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == (8, 1)


# ---------------------------------------------------------------------------
# Cox Loss Tests
# ---------------------------------------------------------------------------

class TestCoxPartialLikelihoodLoss:
    def test_returns_scalar(self, small_model, batch_tensors):
        x, durations, events = batch_tensors
        small_model.eval()
        with torch.no_grad():
            log_h = small_model(x)
        loss = cox_partial_likelihood_loss(log_h, durations, events)
        assert loss.shape == torch.Size([]), "Loss should be a scalar."

    def test_loss_is_finite(self, small_model, batch_tensors):
        x, durations, events = batch_tensors
        small_model.eval()
        with torch.no_grad():
            log_h = small_model(x)
        loss = cox_partial_likelihood_loss(log_h, durations, events)
        assert torch.isfinite(loss), f"Loss should be finite, got {loss.item()}"

    def test_loss_decreases_with_training(self):
        """Verify that a single gradient step reduces the loss."""
        torch.manual_seed(0)
        model = DeepSurvMLP(in_features=10, hidden_sizes=[32], dropout_rate=0.0)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

        x = torch.randn(32, 10)
        durations = torch.randint(1, 100, (32,)).float()
        events = torch.ones(32)

        model.train()
        log_h = model(x)
        loss_before = cox_partial_likelihood_loss(log_h, durations, events).item()

        optimizer.zero_grad()
        log_h = model(x)
        loss = cox_partial_likelihood_loss(log_h, durations, events)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            log_h_after = model(x)
        loss_after = cox_partial_likelihood_loss(log_h_after, durations, events).item()

        assert loss_after <= loss_before + 1e-4, \
            f"Loss should decrease after gradient step: {loss_before:.4f} → {loss_after:.4f}"

    def test_zero_events_returns_zero_loss(self, small_model, batch_tensors):
        x, durations, _ = batch_tensors
        events = torch.zeros(len(durations))
        small_model.eval()
        with torch.no_grad():
            log_h = small_model(x)
        loss = cox_partial_likelihood_loss(log_h, durations, events)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Concordance Index Tests
# ---------------------------------------------------------------------------

class TestConcordanceIndex:
    def test_perfect_c_index(self):
        """Perfect discriminator: hazard perfectly inversely correlated with duration."""
        durations = np.array([100, 80, 60, 40, 20], dtype=float)
        log_hazards = np.array([-2, -1, 0, 1, 2], dtype=float)  # higher hazard = shorter duration
        events = np.ones(5)
        c = fast_concordance_index(durations, log_hazards, events)
        assert c == pytest.approx(1.0, abs=1e-6)

    def test_random_c_index_near_half(self):
        """Random predictions should yield C-index ≈ 0.5."""
        rng = np.random.default_rng(42)
        durations = rng.uniform(10, 200, size=200)
        log_hazards = rng.normal(0, 1, size=200)
        events = np.ones(200)
        c = fast_concordance_index(durations, log_hazards, events)
        assert 0.35 < c < 0.65, f"Random C-index should be ≈0.5, got {c:.3f}"

    def test_c_index_in_valid_range(self):
        rng = np.random.default_rng(7)
        durations = rng.integers(1, 100, size=50).astype(float)
        log_hazards = rng.normal(0, 1, size=50)
        events = rng.binomial(1, 0.7, size=50).astype(float)
        c = fast_concordance_index(durations, log_hazards, events)
        assert 0.0 <= c <= 1.0
