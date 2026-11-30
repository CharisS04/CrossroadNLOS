"""Default paths for DENALI raw captures and the benchmark saved bundle.

Override with environment variables:
  ``DENALI_DATA_DIR``          raw ``*_NLOSdata`` tree (default: ``E:/denali-data/data``)
  ``DENALI_SAVED_DATASET``     joblib + ``.npy`` bundle (default: ``E:/denali-data/saved_dataset``)
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = PACKAGE_DIR.parent
REPO_ROOT = BENCHMARK_DIR.parent

# Windows install path requested by the user; override via DENALI_DATA_DIR.
_USER_DATA_ROOT = Path(r"E:\denali-data")

RAW_DATA_DIR_ENV = "DENALI_DATA_DIR"
SAVED_DATASET_ENV = "DENALI_SAVED_DATASET"


def resolve_raw_data_dir(explicit: Path | str | None = None) -> Path:
    """Return the directory containing ``*_NLOSdata`` capture folders."""
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    if raw := os.environ.get(RAW_DATA_DIR_ENV):
        return Path(raw).expanduser().resolve()
    user_data = _USER_DATA_ROOT / "data"
    if user_data.is_dir():
        return user_data.resolve()
    fallback = REPO_ROOT / "denali-data" / "data"
    return fallback.resolve()


def resolve_saved_dataset_dir(explicit: Path | str | None = None) -> Path:
    """Return the joblib + ``.npy`` bundle directory used by ``build_query``."""
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    if raw := os.environ.get(SAVED_DATASET_ENV):
        return Path(raw).expanduser().resolve()
    if _USER_DATA_ROOT.is_dir():
        return (_USER_DATA_ROOT / "saved_dataset").resolve()
    return (BENCHMARK_DIR / "saved_dataset").resolve()


__all__ = [
    "RAW_DATA_DIR_ENV",
    "SAVED_DATASET_ENV",
    "resolve_raw_data_dir",
    "resolve_saved_dataset_dir",
]
