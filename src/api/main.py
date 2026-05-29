"""
ChronosFail | Stage 5: FastAPI Prediction Service
===================================================
Production-grade REST API for DeepSurv inference.

Endpoints:
  GET  /                   → Health check & model metadata
  GET  /health             → Liveness / readiness probe
  POST /predict/rul        → Predict hazard ratio & median RUL
  POST /predict/rul/batch  → Batch prediction for multiple engines
  GET  /model/info         → Model version, feature list, training stats

Launch:
    uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

API Docs (auto-generated):
    http://localhost:8000/docs      ← Swagger UI
    http://localhost:8000/redoc     ← ReDoc
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "deepsurv.pt"

# ---------------------------------------------------------------------------
# Global Model Cache
# ---------------------------------------------------------------------------
MODEL_CACHE: Dict[str, Any] = {}


# ===========================================================================
# Model Architecture (must match train_deepsurv.py exactly)
# ===========================================================================

class DeepSurvMLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_sizes: List[int],
        dropout_rate: float = 0.3,
        batch_norm: bool = True,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        prev_size = in_features

        for h_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, h_size))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h_size))
            layers.append(nn.SELU())
            layers.append(nn.AlphaDropout(p=dropout_rate))
            prev_size = h_size

        layers.append(nn.Linear(prev_size, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# ===========================================================================
# Model Loading
# ===========================================================================

def load_model(model_path: Path) -> None:
    """Load model weights, scaler, and metadata into the global cache."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Run `python src/models/train_deepsurv.py` to train the model first."
        )

    logger.info(f"Loading model from {model_path} ...")
    artefact = torch.load(model_path, map_location="cpu", weights_only=False)

    cfg = artefact["model_config"]
    model = DeepSurvMLP(
        in_features=cfg["in_features"],
        hidden_sizes=cfg["hidden_sizes"],
        dropout_rate=cfg["dropout_rate"],
        batch_norm=cfg.get("batch_norm", True),
    )
    model.load_state_dict(artefact["model_state_dict"])
    model.eval()

    MODEL_CACHE["model"] = model
    MODEL_CACHE["scaler_mean"] = np.array(artefact["scaler_mean"], dtype=np.float32)
    MODEL_CACHE["scaler_scale"] = np.array(artefact["scaler_scale"], dtype=np.float32)
    MODEL_CACHE["feature_cols"] = artefact["feature_cols"]
    MODEL_CACHE["model_version"] = artefact.get("model_version", "deepsurv-v1.0")
    MODEL_CACHE["training_meta"] = artefact.get("training_meta", {})
    MODEL_CACHE["n_features"] = cfg["in_features"]
    MODEL_CACHE["loaded_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    logger.success(
        f"Model loaded: {MODEL_CACHE['model_version']} | "
        f"C-Index: {MODEL_CACHE['training_meta'].get('best_c_index', 'N/A'):.4f}"
    )


# ===========================================================================
# Lifespan (replaces on_event startup/shutdown in FastAPI 0.103+)
# ===========================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model at startup, cleanup at shutdown."""
    try:
        load_model(MODEL_PATH)
        logger.success("✅ ChronosFail API is ready.")
    except FileNotFoundError as e:
        logger.warning(f"Model not loaded at startup: {e}")
        logger.warning("API will start without a model — /predict endpoints will return 503.")
    yield
    logger.info("ChronosFail API shutting down.")
    MODEL_CACHE.clear()


# ===========================================================================
# FastAPI Application
# ===========================================================================

app = FastAPI(
    title="ChronosFail – Predictive Maintenance API",
    description=(
        "Deep Time-to-Event Survival Analysis for Industrial IoT.\n\n"
        "Predicts the **hazard ratio** and **median remaining useful life (RUL)** "
        "of machine assets using a DeepSurv Cox Proportional Hazards model.\n\n"
        "**Model**: Deep MLP trained with negative Cox partial log-likelihood\n"
        "**Evaluation metric**: Harrell's Concordance Index (C-statistic)"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS – allow all origins for development; restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ===========================================================================
# Request / Response Schemas
# ===========================================================================

class SensorPayload(BaseModel):
    """Single-engine prediction request."""

    engine_id: str = Field(
        default="ENG-001",
        description="Unique identifier for the engine asset.",
        examples=["ENG-007", "TURBOFAN-042"],
    )
    sensor_readings: List[float] = Field(
        ...,
        description=(
            "Flat array of sensor feature values. Must match the model's "
            "expected feature count (op_settings + sensor channels + rolling stats). "
            "Values should be in the original (un-scaled) sensor units."
        ),
        examples=[[0.12, -0.34, 0.55, 0.22, -0.10, 0.03, 0.77, -0.41,
                   0.29, 0.65, -0.18, 0.44, 0.31, -0.27, 0.08, 0.52,
                   -0.35, 0.19, 0.67, 0.13, 0.38, -0.09, 0.71, 0.24, -0.46]],
    )
    current_cycle: Optional[int] = Field(
        default=None,
        description="Current operational cycle (optional, for context only).",
        ge=0,
    )

    @field_validator("sensor_readings")
    @classmethod
    def validate_readings(cls, v: List[float]) -> List[float]:
        if len(v) == 0:
            raise ValueError("sensor_readings cannot be empty.")
        return v

    @field_validator("engine_id")
    @classmethod
    def validate_engine_id(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("engine_id cannot be blank.")
        return v


class BatchSensorPayload(BaseModel):
    """Batch prediction request for multiple engines."""
    engines: List[SensorPayload] = Field(
        ..., description="List of engine sensor payloads.", min_length=1, max_length=100
    )


class RULPrediction(BaseModel):
    """Single-engine prediction response."""
    engine_id: str
    predicted_hazard_ratio: float = Field(
        description="exp(log-hazard) — relative risk compared to baseline. "
                    "Higher = more likely to fail soon."
    )
    log_hazard: float = Field(description="Raw log-partial-hazard output from the network.")
    median_rul_cycles: int = Field(description="Estimated median remaining useful life in cycles.")
    survival_probability_30_cycles: float = Field(
        description="Estimated probability of surviving the next 30 cycles."
    )
    survival_probability_60_cycles: float = Field(
        description="Estimated probability of surviving the next 60 cycles."
    )
    risk_level: str = Field(
        description="Categorical risk assessment: LOW | MEDIUM | HIGH | CRITICAL"
    )
    recommendation: str = Field(description="Maintenance action recommendation.")
    model_version: str
    inference_time_ms: float


class BatchRULPrediction(BaseModel):
    """Batch prediction response."""
    predictions: List[RULPrediction]
    total_engines: int
    inference_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str]
    uptime_s: float


class ModelInfoResponse(BaseModel):
    model_version: str
    n_features: int
    feature_cols: List[str]
    training_meta: Dict[str, Any]
    loaded_at: str


# ===========================================================================
# Inference Helpers
# ===========================================================================

_START_TIME = time.perf_counter()


def _check_model_loaded() -> None:
    """Raise 503 if model is not in cache."""
    if "model" not in MODEL_CACHE:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Model not loaded. "
                "Run `python src/models/train_deepsurv.py` and restart the API."
            ),
        )


def _preprocess(sensor_readings: List[float]) -> np.ndarray:
    """Standardise input using training scaler parameters."""
    expected = MODEL_CACHE["n_features"]
    got = len(sensor_readings)

    if got != expected:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Expected {expected} sensor features, got {got}. "
                f"Feature columns: {MODEL_CACHE['feature_cols']}"
            ),
        )

    x = np.array(sensor_readings, dtype=np.float32)
    x = (x - MODEL_CACHE["scaler_mean"]) / (MODEL_CACHE["scaler_scale"] + 1e-8)
    return x


def _infer_single(x_scaled: np.ndarray) -> float:
    """Run forward pass, return log-hazard as Python float."""
    model: DeepSurvMLP = MODEL_CACHE["model"]
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        # Switch to eval; BatchNorm needs at least 2 samples in training mode
        model.eval()
        log_h = model(x_tensor).item()

    return log_h


def _compute_survival_estimates(log_hazard: float) -> Dict[str, Any]:
    """
    Derive interpretable predictions from the log-hazard output.

    Uses an exponential baseline hazard approximation:
        S(t) ≈ exp(-λ · t · exp(log_hazard))
    where λ is a calibrated baseline hazard rate.
    """
    # Calibrated baseline from training data (median survival ~120 cycles)
    # S(120) = 0.5  →  λ = log(2) / 120
    BASELINE_LAMBDA = np.log(2) / 120.0

    hazard_ratio = float(np.exp(log_hazard))

    # Effective hazard rate for this engine
    eff_lambda = BASELINE_LAMBDA * hazard_ratio

    # Median RUL: S(t) = 0.5 → t = log(2) / eff_lambda
    if eff_lambda > 0:
        median_rul = int(np.ceil(np.log(2) / eff_lambda))
    else:
        median_rul = 9999

    # Cap to reasonable bounds
    median_rul = min(max(median_rul, 0), 500)

    # Survival probabilities at horizons
    surv_30 = float(np.exp(-eff_lambda * 30))
    surv_60 = float(np.exp(-eff_lambda * 60))
    surv_30 = max(0.0, min(1.0, surv_30))
    surv_60 = max(0.0, min(1.0, surv_60))

    # Risk tier
    if median_rul <= 15:
        risk_level = "CRITICAL"
        recommendation = "Immediate shutdown and inspection required."
    elif median_rul <= 30:
        risk_level = "HIGH"
        recommendation = "Schedule maintenance within 30 cycles."
    elif median_rul <= 60:
        risk_level = "MEDIUM"
        recommendation = "Plan maintenance in the next 30–60 cycles."
    else:
        risk_level = "LOW"
        recommendation = "Asset is healthy. Continue regular monitoring."

    return {
        "hazard_ratio": round(hazard_ratio, 4),
        "median_rul": median_rul,
        "surv_30": round(surv_30, 4),
        "surv_60": round(surv_60, 4),
        "risk_level": risk_level,
        "recommendation": recommendation,
    }


# ===========================================================================
# Route Handlers
# ===========================================================================

@app.get(
    "/",
    summary="Root – service identity & quickstart",
    tags=["Health"],
)
async def root() -> Dict[str, Any]:
    """Returns service identity and links to documentation."""
    return {
        "service": "ChronosFail – Deep Survival Analysis API",
        "description": "Predicts failure probability distributions for industrial IoT assets.",
        "version": "1.0.0",
        "model_loaded": "model" in MODEL_CACHE,
        "model_version": MODEL_CACHE.get("model_version"),
        "docs": "/docs",
        "redoc": "/redoc",
        "endpoints": {
            "health": "GET /health",
            "predict_single": "POST /predict/rul",
            "predict_batch": "POST /predict/rul/batch",
            "model_info": "GET /model/info",
        },
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness / readiness probe",
    tags=["Health"],
)
async def health() -> HealthResponse:
    """Kubernetes-compatible liveness + readiness probe."""
    return HealthResponse(
        status="ok" if "model" in MODEL_CACHE else "degraded",
        model_loaded="model" in MODEL_CACHE,
        model_version=MODEL_CACHE.get("model_version"),
        uptime_s=round(time.perf_counter() - _START_TIME, 1),
    )


@app.get(
    "/model/info",
    response_model=ModelInfoResponse,
    summary="Model metadata and feature schema",
    tags=["Model"],
)
async def model_info() -> ModelInfoResponse:
    """Returns model version, feature list, and training statistics."""
    _check_model_loaded()
    return ModelInfoResponse(
        model_version=MODEL_CACHE["model_version"],
        n_features=MODEL_CACHE["n_features"],
        feature_cols=MODEL_CACHE["feature_cols"],
        training_meta=MODEL_CACHE["training_meta"],
        loaded_at=MODEL_CACHE["loaded_at"],
    )


@app.post(
    "/predict/rul",
    response_model=RULPrediction,
    summary="Predict Remaining Useful Life for a single engine",
    tags=["Prediction"],
    status_code=status.HTTP_200_OK,
)
async def predict_rul(payload: SensorPayload) -> RULPrediction:
    """
    Accepts current sensor telemetry for one engine and returns:

    - **predicted_hazard_ratio** – relative failure risk vs. baseline
    - **median_rul_cycles** – estimated median remaining operational cycles
    - **survival_probability_30/60_cycles** – P(survive next N cycles)
    - **risk_level** – LOW | MEDIUM | HIGH | CRITICAL
    - **recommendation** – actionable maintenance guidance
    """
    _check_model_loaded()

    t_start = time.perf_counter()

    try:
        x_scaled = _preprocess(payload.sensor_readings)
        log_h = _infer_single(x_scaled)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(f"Inference error for engine {payload.engine_id}: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {exc}",
        ) from exc

    estimates = _compute_survival_estimates(log_h)
    inference_ms = round((time.perf_counter() - t_start) * 1000, 2)

    return RULPrediction(
        engine_id=payload.engine_id,
        predicted_hazard_ratio=estimates["hazard_ratio"],
        log_hazard=round(log_h, 6),
        median_rul_cycles=estimates["median_rul"],
        survival_probability_30_cycles=estimates["surv_30"],
        survival_probability_60_cycles=estimates["surv_60"],
        risk_level=estimates["risk_level"],
        recommendation=estimates["recommendation"],
        model_version=MODEL_CACHE["model_version"],
        inference_time_ms=inference_ms,
    )


@app.post(
    "/predict/rul/batch",
    response_model=BatchRULPrediction,
    summary="Batch predict RUL for multiple engines",
    tags=["Prediction"],
    status_code=status.HTTP_200_OK,
)
async def predict_rul_batch(payload: BatchSensorPayload) -> BatchRULPrediction:
    """
    Accepts up to 100 engine sensor payloads in a single request and returns
    individual RUL predictions for each engine.
    """
    _check_model_loaded()
    t_start = time.perf_counter()
    predictions = []

    for engine_payload in payload.engines:
        try:
            x_scaled = _preprocess(engine_payload.sensor_readings)
            log_h = _infer_single(x_scaled)
            estimates = _compute_survival_estimates(log_h)
            predictions.append(
                RULPrediction(
                    engine_id=engine_payload.engine_id,
                    predicted_hazard_ratio=estimates["hazard_ratio"],
                    log_hazard=round(log_h, 6),
                    median_rul_cycles=estimates["median_rul"],
                    survival_probability_30_cycles=estimates["surv_30"],
                    survival_probability_60_cycles=estimates["surv_60"],
                    risk_level=estimates["risk_level"],
                    recommendation=estimates["recommendation"],
                    model_version=MODEL_CACHE["model_version"],
                    inference_time_ms=0.0,
                )
            )
        except HTTPException as he:
            # Include error record inline rather than aborting whole batch
            predictions.append(
                RULPrediction(
                    engine_id=engine_payload.engine_id,
                    predicted_hazard_ratio=-1.0,
                    log_hazard=0.0,
                    median_rul_cycles=-1,
                    survival_probability_30_cycles=0.0,
                    survival_probability_60_cycles=0.0,
                    risk_level="ERROR",
                    recommendation=he.detail,
                    model_version=MODEL_CACHE.get("model_version", "unknown"),
                    inference_time_ms=0.0,
                )
            )

    total_ms = round((time.perf_counter() - t_start) * 1000, 2)
    return BatchRULPrediction(
        predictions=predictions,
        total_engines=len(predictions),
        inference_time_ms=total_ms,
    )


# ===========================================================================
# Global Exception Handler
# ===========================================================================

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception(f"Unhandled exception on {request.url}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"},
    )


# ===========================================================================
# Dev entrypoint
# ===========================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
