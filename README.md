# ⚙️ ChronosFail
### Deep Time-to-Event Survival Analysis for Industrial IoT Predictive Maintenance

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## 🧠 Project Summary

**ChronosFail** is a production-grade, end-to-end machine learning pipeline that predicts the **exact probability distribution of machine asset failures over time** using Deep Survival Analysis.

Rather than producing a single point-in-time failure prediction, ChronosFail models **the full survival function** — giving operators the probability that an engine/asset will survive past any future time horizon. This enables nuanced, risk-weighted maintenance scheduling instead of reactive break-fix operations.

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         ChronosFail Pipeline                         │
│                                                                       │
│  Raw Sensor Data                                                      │
│       │                                                               │
│       ▼                                                               │
│  ┌─────────────┐    Rolling Stats     ┌──────────────────────────┐   │
│  │  CMAPSS     │ ──────────────────► │   Feature Engineering    │   │
│  │  Synthetic  │    RUL Calc          │   (mean/std windows)     │   │
│  │  Generator  │    Event Flags       └────────────┬─────────────┘   │
│  └─────────────┘                                   │                  │
│                                                    ▼                  │
│                                         ┌──────────────────┐         │
│                                         │  Parquet Store   │         │
│                                         │  (processed)     │         │
│                                         └────────┬─────────┘         │
│                                                  │                   │
│                          ┌───────────────────────┼───────────┐       │
│                          ▼                       ▼           ▼       │
│                   ┌─────────────┐      ┌──────────────┐  ┌───────┐  │
│                   │  EDA Plots  │      │  DeepSurv    │  │  KM   │  │
│                   │  (Seaborn)  │      │  (pycox/Cox) │  │ Curve │  │
│                   └─────────────┘      └──────┬───────┘  └───────┘  │
│                                               │                      │
│                                               ▼                      │
│                                      ┌────────────────┐             │
│                                      │  deepsurv.pt   │             │
│                                      │  (model weights│             │
│                                      └───────┬────────┘             │
│                                              │                       │
│                                              ▼                       │
│                                   ┌───────────────────┐             │
│                                   │  FastAPI Service  │             │
│                                   │  /predict/rul     │             │
│                                   └───────────────────┘             │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🔬 The Science: DeepSurv & Cox Proportional Hazards

### Traditional Cox Model
The Cox Proportional Hazards model defines the hazard function as:

```
h(t | x) = h₀(t) · exp(β · x)
```

Where `h₀(t)` is the baseline hazard and `exp(β · x)` is the partial hazard learned from covariates **x**.

### DeepSurv Extension
**DeepSurv** (Katzman et al., 2018) replaces the linear term `β · x` with a deep neural network `f_θ(x)`:

```
h(t | x) = h₀(t) · exp(f_θ(x))
```

The network `f_θ` is a Multi-Layer Perceptron trained to minimize the **negative log Cox partial likelihood**:

```
L(θ) = -Σᵢ [ f_θ(xᵢ) - log( Σⱼ∈R(tᵢ) exp(f_θ(xⱼ)) ) ]
```

Where `R(tᵢ)` is the **risk set** — all subjects still at risk at time `tᵢ`. This allows the model to capture **non-linear interactions** between sensor covariates that the linear Cox model cannot express.

### Evaluation: Concordance Index (C-Index)
The model is evaluated using Harrell's **C-statistic**:
- **C = 0.5** → random predictor
- **C = 1.0** → perfect discrimination
- **C > 0.7** → clinically/operationally useful

---

## 📁 Project Structure

```
ChronosFail/
├── data/
│   ├── raw/                    # Raw simulated sensor readings
│   └── processed/              # Engineered features (Parquet)
│       └── train_engineered.parquet
├── models/
│   └── deepsurv.pt             # Trained model weights
├── notebooks/
│   └── eda_analysis.py         # Exploratory data analysis script
├── reports/
│   └── figures/                # Publication-quality plots
│       ├── 01_rul_distribution.png
│       ├── 02_sensor_degradation.png
│       ├── 03_correlation_heatmap.png
│       ├── 04_sensor_outliers.png
│       └── 05_kaplan_meier.png
├── src/
│   ├── data/
│   │   └── make_dataset.py     # Synthetic data generation & feature engineering
│   ├── models/
│   │   └── train_deepsurv.py   # DeepSurv training script
│   └── api/
│       └── main.py             # FastAPI serving endpoint
├── tests/
│   ├── test_data_pipeline.py
│   ├── test_model.py
│   └── test_api.py
├── requirements.txt
├── README.md
└── CONTRIBUTING.md
```

---

## 🚀 Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/your-org/chronosfail.git
cd chronosfail

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Generate Data

```bash
python src/data/make_dataset.py
```

Generates synthetic NASA CMAPSS-style turbofan sensor data with exponential degradation, computes RUL and censoring indicators, engineers rolling statistics, and writes to `data/processed/train_engineered.parquet`.

### 3. Run EDA

```bash
python notebooks/eda_analysis.py
```

Saves 5 publication-quality figures to `reports/figures/`.

### 4. Train DeepSurv

```bash
python src/models/train_deepsurv.py
```

Trains the MLP-based Cox model using the `pycox` framework. Saves model weights to `models/deepsurv.pt`. Prints Concordance Index on the test split.

### 5. Launch the API

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

The prediction endpoint will be live at `http://localhost:8000/predict/rul`.

### 6. Query the API

```bash
curl -X POST "http://localhost:8000/predict/rul" \
  -H "Content-Type: application/json" \
  -d '{
    "engine_id": "ENG-007",
    "sensor_readings": [0.12, -0.34, 0.55, 0.22, -0.10, 0.03, 0.77, -0.41,
                         0.29, 0.65, -0.18, 0.44, 0.31, -0.27, 0.08, 0.52,
                         -0.35, 0.19, 0.67, 0.13, 0.38, -0.09, 0.71, 0.24, -0.46]
  }'
```

**Response:**

```json
{
  "engine_id": "ENG-007",
  "predicted_hazard_ratio": 1.847,
  "median_rul_cycles": 43,
  "survival_probability_30_cycles": 0.712,
  "survival_probability_60_cycles": 0.341,
  "risk_level": "HIGH",
  "recommendation": "Schedule maintenance within 30 cycles",
  "model_version": "deepsurv-v1.0"
}
```

---

## 🧪 Testing

```bash
pytest tests/ -v --cov=src --cov-report=html
```

---

## 📊 Dataset

The synthetic dataset mimics NASA's **Commercial Modular Aero-Propulsion System Simulation (CMAPSS)** dataset structure:
- **N engines** each operating until failure
- **21 sensor channels** (temperature, pressure, vibration, fan speeds, etc.)
- **3 operational settings** (altitude, throttle, Mach number)
- Exponential degradation injected after a random stable period

---

## 📚 References

1. Katzman, J. L., et al. (2018). *DeepSurv: Personalized Treatment Recommender System Using A Cox Proportional Hazards Deep Neural Network*. BMC Medical Research Methodology.
2. NASA (2008). *Turbofan Engine Degradation Simulation Data Set*. Prognostics Center of Excellence.
3. Kvamme, H., et al. (2019). *Time-to-event prediction with neural networks and Cox regression*. JMLR.
4. Pölsterl, S. (2020). *scikit-survival: A Library for Time-to-Event Analysis Built on Top of scikit-learn*. JMLR.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built with ⚙️ for critical infrastructure reliability.*
