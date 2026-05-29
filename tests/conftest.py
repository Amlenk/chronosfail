"""
ChronosFail | pytest configuration and shared fixtures.
"""

import sys
from pathlib import Path

import pytest

# Ensure src is importable from all test modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
