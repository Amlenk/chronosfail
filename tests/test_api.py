"""
ChronosFail | Tests: FastAPI Endpoints
========================================
Integration tests for src/api/main.py using httpx async test client.

These tests mock the model cache so no trained weights are required.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.api.main import DeepSurvMLP, MODEL_CACHE, app

# ---------------------------------------------------------------------------
# Test Client Setup
# ---------------------------------------------------------------------------

N_FEATURES = 66  # 3 op_settings + 21 sensors + 21 roll_mean + 21 roll_std


@pytest.fixture(autouse=True)
def mock_model_cache():
    """
    Inject a mock model into MODEL_CACHE so API tests run without a trained .pt file.
    """
    # Build a minimal real model for deterministic outputs
    model = DeepSurvMLP(in_features=N_FEATURES, hidden_sizes=[32, 16], dropout_rate=0.0)
    model.eval()

    MODEL_CACHE["model"] = model
    MODEL_CACHE["scaler_mean"] = np.zeros(N_FEATURES, dtype=np.float32)
    MODEL_CACHE["scaler_scale"] = np.ones(N_FEATURES, dtype=np.float32)
    MODEL_CACHE["feature_cols"] = [f"feat_{i}" for i in range(N_FEATURES)]
    MODEL_CACHE["model_version"] = "deepsurv-v1.0-test"
    MODEL_CACHE["training_meta"] = {"best_c_index": 0.72, "best_epoch": 30}
    MODEL_CACHE["n_features"] = N_FEATURES
    MODEL_CACHE["loaded_at"] = "2026-01-01T00:00:00Z"

    yield

    # Cleanup
    MODEL_CACHE.clear()


@pytest.fixture
def client():
    return TestClient(app)


def _valid_readings():
    """Return N_FEATURES valid sensor readings."""
    return [float(i % 10) * 0.1 for i in range(N_FEATURES)]


# ---------------------------------------------------------------------------
# Root & Health Endpoints
# ---------------------------------------------------------------------------

class TestHealthEndpoints:
    def test_root_returns_200(self, client):
        response = client.get("/")
        assert response.status_code == 200

    def test_root_contains_service_name(self, client):
        data = client.get("/").json()
        assert "ChronosFail" in data["service"]

    def test_root_model_loaded_true(self, client):
        data = client.get("/").json()
        assert data["model_loaded"] is True

    def test_health_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True

    def test_health_includes_uptime(self, client):
        data = client.get("/health").json()
        assert "uptime_s" in data
        assert data["uptime_s"] >= 0.0

    def test_health_model_version(self, client):
        data = client.get("/health").json()
        assert data["model_version"] == "deepsurv-v1.0-test"


# ---------------------------------------------------------------------------
# Model Info Endpoint
# ---------------------------------------------------------------------------

class TestModelInfoEndpoint:
    def test_model_info_200(self, client):
        response = client.get("/model/info")
        assert response.status_code == 200

    def test_model_info_fields(self, client):
        data = client.get("/model/info").json()
        assert "model_version" in data
        assert "n_features" in data
        assert "feature_cols" in data
        assert data["n_features"] == N_FEATURES


# ---------------------------------------------------------------------------
# /predict/rul Endpoint
# ---------------------------------------------------------------------------

class TestPredictRULEndpoint:
    def test_valid_request_returns_200(self, client):
        payload = {
            "engine_id": "ENG-TEST-001",
            "sensor_readings": _valid_readings(),
        }
        response = client.post("/predict/rul", json=payload)
        assert response.status_code == 200

    def test_response_has_required_fields(self, client):
        payload = {
            "engine_id": "ENG-TEST-002",
            "sensor_readings": _valid_readings(),
        }
        data = client.post("/predict/rul", json=payload).json()
        required = [
            "engine_id", "predicted_hazard_ratio", "log_hazard",
            "median_rul_cycles", "survival_probability_30_cycles",
            "survival_probability_60_cycles", "risk_level",
            "recommendation", "model_version", "inference_time_ms",
        ]
        for field in required:
            assert field in data, f"Missing field: {field}"

    def test_engine_id_preserved(self, client):
        payload = {
            "engine_id": "TURBOFAN-007",
            "sensor_readings": _valid_readings(),
        }
        data = client.post("/predict/rul", json=payload).json()
        assert data["engine_id"] == "TURBOFAN-007"

    def test_risk_level_is_valid(self, client):
        payload = {
            "engine_id": "ENG-003",
            "sensor_readings": _valid_readings(),
        }
        data = client.post("/predict/rul", json=payload).json()
        assert data["risk_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}

    def test_survival_probabilities_in_range(self, client):
        payload = {
            "engine_id": "ENG-004",
            "sensor_readings": _valid_readings(),
        }
        data = client.post("/predict/rul", json=payload).json()
        assert 0.0 <= data["survival_probability_30_cycles"] <= 1.0
        assert 0.0 <= data["survival_probability_60_cycles"] <= 1.0

    def test_60_cycle_survival_lte_30_cycle(self, client):
        payload = {
            "engine_id": "ENG-005",
            "sensor_readings": _valid_readings(),
        }
        data = client.post("/predict/rul", json=payload).json()
        # P(survive 60) should be ≤ P(survive 30)
        assert data["survival_probability_60_cycles"] <= data["survival_probability_30_cycles"] + 1e-6

    def test_wrong_feature_count_returns_422(self, client):
        payload = {
            "engine_id": "ENG-BAD",
            "sensor_readings": [1.0, 2.0, 3.0],  # wrong number
        }
        response = client.post("/predict/rul", json=payload)
        assert response.status_code == 422

    def test_empty_readings_returns_422(self, client):
        payload = {
            "engine_id": "ENG-EMPTY",
            "sensor_readings": [],
        }
        response = client.post("/predict/rul", json=payload)
        assert response.status_code == 422

    def test_blank_engine_id_returns_422(self, client):
        payload = {
            "engine_id": "   ",
            "sensor_readings": _valid_readings(),
        }
        response = client.post("/predict/rul", json=payload)
        assert response.status_code == 422

    def test_missing_sensor_readings_returns_422(self, client):
        payload = {"engine_id": "ENG-NO-SENSORS"}
        response = client.post("/predict/rul", json=payload)
        assert response.status_code == 422

    def test_inference_time_is_positive(self, client):
        payload = {
            "engine_id": "ENG-TIMING",
            "sensor_readings": _valid_readings(),
        }
        data = client.post("/predict/rul", json=payload).json()
        assert data["inference_time_ms"] >= 0.0


# ---------------------------------------------------------------------------
# /predict/rul/batch Endpoint
# ---------------------------------------------------------------------------

class TestBatchPredictEndpoint:
    def test_batch_request_returns_200(self, client):
        payload = {
            "engines": [
                {"engine_id": f"ENG-{i:03d}", "sensor_readings": _valid_readings()}
                for i in range(5)
            ]
        }
        response = client.post("/predict/rul/batch", json=payload)
        assert response.status_code == 200

    def test_batch_count_matches_input(self, client):
        n = 7
        payload = {
            "engines": [
                {"engine_id": f"ENG-{i:03d}", "sensor_readings": _valid_readings()}
                for i in range(n)
            ]
        }
        data = client.post("/predict/rul/batch", json=payload).json()
        assert data["total_engines"] == n
        assert len(data["predictions"]) == n

    def test_batch_engine_ids_preserved(self, client):
        payload = {
            "engines": [
                {"engine_id": "ALPHA", "sensor_readings": _valid_readings()},
                {"engine_id": "BETA", "sensor_readings": _valid_readings()},
            ]
        }
        data = client.post("/predict/rul/batch", json=payload).json()
        ids = [p["engine_id"] for p in data["predictions"]]
        assert "ALPHA" in ids
        assert "BETA" in ids

    def test_empty_engines_returns_422(self, client):
        payload = {"engines": []}
        response = client.post("/predict/rul/batch", json=payload)
        assert response.status_code == 422
