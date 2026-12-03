"""Application configuration and paths."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root is one level above src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"

LEFT_IMAGE_PATH = INPUT_DIR / "left.png"
RIGHT_IMAGE_PATH = INPUT_DIR / "right.png"

LEFT_MARKED_PATH = OUTPUT_DIR / "left_marked.jpg"
RIGHT_MARKED_PATH = OUTPUT_DIR / "right_marked.jpg"
DETECTIONS_JSON_PATH = OUTPUT_DIR / "detections.json"

# Primary vision model. Do not substitute unless the API rejects this name.
OPENAI_MODEL = "gpt-5.6-sol"
# Documented fallback if gpt-5.6-sol is unavailable on the account.
OPENAI_MODEL_FALLBACK = "gpt-5.6"

# High detail preserves original dimensions for coordinate accuracy.
IMAGE_DETAIL = "original"

# API request timeout in seconds
OPENAI_TIMEOUT_SECONDS = 180.0

# Annotation style (OpenCV BGR)
POINT_RADIUS = 4
POINT_COLOR = (0, 0, 255)  # red — tomato center
STEM_POINT_COLOR = (0, 255, 0)  # green — stem / cut point
POINT_OUTLINE_COLOR = (0, 0, 0)  # black
POINT_OUTLINE_THICKNESS = 1
LABEL_COLOR = (0, 255, 255)  # yellow — center label
STEM_LABEL_COLOR = (0, 255, 128)  # light green — stem label
LABEL_OUTLINE_COLOR = (0, 0, 0)
FONT_SCALE = 0.45
FONT_THICKNESS = 1


def load_api_key() -> str:
    """Load OPENAI_API_KEY from .env / environment."""
    # Prefer local .env, then parent repo .env (shared key at tomato/.env).
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(PROJECT_ROOT.parent / ".env")
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError(
            "OPENAI_API_KEY is missing or unset. "
            "Set it in tomato/.env or single_cut/.env."
        )
    return api_key
