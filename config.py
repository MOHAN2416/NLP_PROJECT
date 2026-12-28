"""Centralized configuration for the NASA Bioscience Publications Dashboard."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

from dotenv import load_dotenv

# Base paths
BASE_DIR: Final[Path] = Path(__file__).resolve().parent
DATA_DIR: Final[Path] = BASE_DIR / "data"
RAW_DATA_PATH: Final[Path] = DATA_DIR / "nasa_studies.json"
PROCESSED_DATA_PATH: Final[Path] = DATA_DIR / "processed_studies.json"

# Ensure data directory exists at startup
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Load environment variables from the project root .env file
load_dotenv(dotenv_path=BASE_DIR / ".env")

# NVIDIA NIM (OpenAI-compatible) API settings
NVIDIA_API_KEY: Final[str] = os.getenv("NVIDIA_API_KEY", "").strip()
NVIDIA_BASE_URL: Final[str] = os.getenv(
    "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"
).strip()
NVIDIA_MODEL: Final[str] = os.getenv(
    "NVIDIA_MODEL", "meta/llama-3.1-8b-instruct"
).strip()

# NASA OSDR API settings
NASA_OSDR_API_BASE: Final[str] = os.getenv(
    "NASA_OSDR_API_BASE", "https://osdr.nasa.gov/osdr/data/osd"
).strip()

_PLACEHOLDER_KEY: Final[str] = "your_nvapi_key_here"


def validate_config() -> None:
    """Validate that required LLM credentials are configured.

    Raises:
        ValueError: If NVIDIA_API_KEY is missing or still set to the template placeholder.
    """
    if not NVIDIA_API_KEY or NVIDIA_API_KEY == _PLACEHOLDER_KEY:
        raise ValueError(
            "NVIDIA_API_KEY is not configured. Copy .env.example to .env and set "
            "a valid NVIDIA NIM API key before running LLM-powered steps."
        )
