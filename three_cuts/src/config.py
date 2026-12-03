"""Application configuration and paths — three cut-point test variant."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"

LEFT_IMAGE_PATH = INPUT_DIR / "left.png"
RIGHT_IMAGE_PATH = INPUT_DIR / "right.png"

LEFT_MARKED_PATH = OUTPUT_DIR / "left_marked.jpg"
RIGHT_MARKED_PATH = OUTPUT_DIR / "right_marked.jpg"
DETECTIONS_JSON_PATH = OUTPUT_DIR / "detections.json"

OPENAI_MODEL = "gpt-5.6-sol"
OPENAI_MODEL_FALLBACK = "gpt-5.6"
IMAGE_DETAIL = "original"
OPENAI_TIMEOUT_SECONDS = 180.0

# Small annotation markers (BGR)
POINT_RADIUS = 4
POINT_OUTLINE_COLOR = (0, 0, 0)
POINT_OUTLINE_THICKNESS = 1

POINT_COLOR = (0, 0, 255)  # red — tomato center
CUT_LEFT_COLOR = (255, 128, 0)  # blue-ish — left branch cut
CUT_MIDDLE_COLOR = (0, 255, 0)  # green — middle branch cut
CUT_RIGHT_COLOR = (0, 255, 255)  # yellow — right branch cut

LABEL_COLOR = (0, 255, 255)
CUT_LEFT_LABEL_COLOR = (255, 200, 100)
CUT_MIDDLE_LABEL_COLOR = (0, 255, 128)
CUT_RIGHT_LABEL_COLOR = (0, 220, 255)
LABEL_OUTLINE_COLOR = (0, 0, 0)
FONT_SCALE = 0.45
FONT_THICKNESS = 1


def load_api_key() -> str:
    """Load OPENAI_API_KEY from .env / environment."""
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(PROJECT_ROOT.parent / ".env")
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError(
            "OPENAI_API_KEY is missing or unset. "
            "Set it in tomato/.env or three_cuts/.env."
        )
    return api_key
