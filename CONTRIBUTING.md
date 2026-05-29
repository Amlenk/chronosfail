# Contributing to ChronosFail

Thank you for your interest in contributing to **ChronosFail**! This document provides guidelines and best practices to make your contribution as smooth as possible.

---

## 📋 Table of Contents

1. [Code of Conduct](#code-of-conduct)
2. [Getting Started](#getting-started)
3. [Development Workflow](#development-workflow)
4. [Project Architecture](#project-architecture)
5. [Coding Standards](#coding-standards)
6. [Testing Requirements](#testing-requirements)
7. [Submitting Changes](#submitting-changes)
8. [Issue Reporting](#issue-reporting)

---

## Code of Conduct

This project is governed by the [Contributor Covenant](https://www.contributor-covenant.org/version/2/1/code_of_conduct/).
By participating, you agree to abide by its terms. Be respectful, constructive, and inclusive.

---

## Getting Started

### Prerequisites

- Python 3.10 or higher
- Git
- (Optional) CUDA-compatible GPU for accelerated training

### Local Setup

```bash
# 1. Fork and clone
git clone https://github.com/your-username/chronosfail.git
cd chronosfail

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install all dependencies (including dev extras)
pip install -r requirements.txt

# 4. Verify installation
pytest tests/ -v
```

---

## Development Workflow

We use **GitHub Flow**:

```
main
 └─ feature/your-feature-name     ← branch from main
 └─ bugfix/issue-123-fix-rul-nan  ← prefix with bugfix/
 └─ docs/update-api-schema        ← prefix with docs/
```

### Step-by-step

1. **Create a branch** from `main`:
   ```bash
   git checkout -b feature/add-weibull-baseline
   ```

2. **Make your changes** following the [Coding Standards](#coding-standards).

3. **Run the full pipeline** end-to-end to ensure nothing is broken:
   ```bash
   python src/data/make_dataset.py
   python notebooks/eda_analysis.py
   python src/models/train_deepsurv.py --epochs 5  # quick smoke test
   ```

4. **Run tests** and ensure 100% pass rate:
   ```bash
   pytest tests/ -v --cov=src --cov-report=term-missing
   ```

5. **Lint and format** your code:
   ```bash
   black src/ tests/ notebooks/
   isort src/ tests/ notebooks/
   flake8 src/ tests/
   ```

6. **Commit with a conventional commit message**:
   ```bash
   git commit -m "feat(model): add Weibull baseline hazard estimation"
   ```

7. **Push and open a Pull Request**.

---

## Project Architecture

Understanding the pipeline is essential for contributing effectively:

```
src/data/make_dataset.py   →  Generates + engineers features → Parquet
notebooks/eda_analysis.py  →  Loads Parquet → 5 saved figures
src/models/train_deepsurv.py → Loads Parquet → trains DeepSurv → saves .pt
src/api/main.py            →  Loads .pt → serves FastAPI predictions
```

If you change the **feature schema** in `make_dataset.py`, you **must** update `train_deepsurv.py` feature lists and `main.py` inference schema to match.

---

## Coding Standards

### Python Style

- **Formatter**: [Black](https://black.readthedocs.io/) (line length 100)
- **Import sorter**: [isort](https://pycqa.github.io/isort/) with Black profile
- **Linter**: [flake8](https://flake8.pycqa.org/) (E501 ignored due to Black)

### Type Annotations

All public functions **must** include type hints:

```python
# ✅ Good
def compute_rul(df: pd.DataFrame, max_cap: int = 125) -> pd.DataFrame:
    ...

# ❌ Bad
def compute_rul(df, max_cap=125):
    ...
```

### Docstrings

Use Google-style docstrings:

```python
def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
) -> float:
    """
    Run one training epoch and return mean batch loss.

    Args:
        model: DeepSurv MLP model in training mode.
        loader: DataLoader yielding (X, duration, event) tuples.
        optimizer: PyTorch optimizer instance.

    Returns:
        Mean Cox partial likelihood loss across all batches.
    """
```

### Logging

Use `loguru` — **never** `print()`:

```python
from loguru import logger

logger.info("Starting training ...")
logger.success("Model saved.")
logger.warning("Low C-index detected.")
logger.error("File not found.")
```

### Configuration

- Never hardcode file paths — always resolve relative to `PROJECT_ROOT`.
- Expose tunable hyperparameters via CLI arguments using `argparse`.
- Secrets and environment-specific config → `.env` file (use `python-dotenv`).

---

## Testing Requirements

All new code **must** be accompanied by tests in the `tests/` directory.

### Test Categories

| Category | Naming | Coverage Target |
|---|---|---|
| Unit tests | `test_<module>.py` | All public functions |
| Integration | `test_integration_*.py` | Pipeline end-to-end |
| API | `test_api.py` | All endpoints |

### Running Tests

```bash
# All tests with coverage
pytest tests/ -v --cov=src --cov-report=html

# Single module
pytest tests/test_model.py -v

# Fast smoke tests only
pytest tests/ -v -m "not slow"
```

### Test Fixtures

Use `conftest.py` for shared fixtures:

```python
# tests/conftest.py
import pytest
import pandas as pd

@pytest.fixture(scope="session")
def sample_df():
    """Minimal dataset for fast unit tests."""
    ...
```

---

## Submitting Changes

### Pull Request Checklist

Before opening a PR, verify:

- [ ] Branch is up-to-date with `main`
- [ ] All tests pass locally (`pytest tests/ -v`)
- [ ] Code is formatted (`black`, `isort`)
- [ ] Linter passes (`flake8`)
- [ ] New public functions have type hints and docstrings
- [ ] `CONTRIBUTING.md` and `README.md` updated if behaviour changed
- [ ] No sensitive data, secrets, or large binary files committed

### PR Title Format

Use [Conventional Commits](https://www.conventionalcommits.org/):

| Type | Example |
|---|---|
| `feat` | `feat(api): add /predict/rul/batch endpoint` |
| `fix` | `fix(model): handle zero-event batches in Cox loss` |
| `docs` | `docs(readme): add quickstart GIF` |
| `test` | `test(data): add rolling feature edge cases` |
| `refactor` | `refactor(data): extract degradation model to class` |
| `perf` | `perf(model): vectorise C-index computation` |
| `ci` | `ci: add GitHub Actions workflow` |

---

## Issue Reporting

When reporting a bug, please include:

1. **Steps to reproduce** (minimal example preferred)
2. **Expected behaviour**
3. **Actual behaviour / error output** (full traceback)
4. **Environment** (Python version, OS, GPU, key package versions)

```bash
python --version
pip show torch pycox scikit-survival fastapi
```

### Feature Requests

Open a GitHub Issue with the label `enhancement` and describe:
- The ML/engineering motivation
- How it fits the existing pipeline
- Any relevant literature or prior art

---

*Thank you for making ChronosFail better. Every contribution matters.* 🔧
