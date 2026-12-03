"""OpenAI Vision detector — tomato center + 3 spaced branch cut points."""

from __future__ import annotations

import logging
from pathlib import Path

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, OpenAIError

from config import (
    IMAGE_DETAIL,
    OPENAI_MODEL,
    OPENAI_MODEL_FALLBACK,
    OPENAI_TIMEOUT_SECONDS,
    load_api_key,
)
from image_processor import encode_image_base64
from models import StereoDetectionResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a high-precision computer vision system analyzing a stereo camera pair.

IMAGE 1 = LEFT camera. IMAGE 2 = RIGHT camera.
The scene contains tomatoes on a vine / branch.

For every clearly visible tomato:
1. Assign a shared stereo object ID.
2. Bounding box around the RED FRUIT BODY only.
3. Fruit center = bbox midpoint.
4. Also return THREE distinct harvest CUT points on the green vine/branch
   associated with this tomato:
   - cut_left:   on the LEFT side of the branch (smaller x)
   - cut_middle: near the MIDDLE, typically near this fruit's own pedicel/attachment
   - cut_right:  on the RIGHT side of the branch (larger x)

Coordinate system:
- Origin top-left, x right, y down, integer pixels, original image size.
- No normalized coordinates.

========================
THREE CUT POINTS — CRITICAL
========================
These are TEST candidates for cutting at different places along the branch.

Requirements:
- All three points MUST land on green vine / branch / pedicel tissue.
- They MUST be spatially SEPARATED along the branch (not stacked on the same pixel).
- Prefer clearly distant positions: left stretch of the vine, middle near the fruit
  attachment, right stretch of the vine.
- Ordering in the image: cut_left.x < cut_middle.x < cut_right.x whenever possible.
- Do NOT place cuts on the red fruit skin.
- Do NOT place cuts in empty air / background.
- Do NOT use the table reflection.
- Do NOT put all three points on the tiny calyx only — spread them along the branch.
- cut_middle should be the most natural harvest joint for THIS fruit
  (short pedicel / attachment near the fruit).
- cut_left and cut_right should be farther along the same vine, left and right of
  the fruit, still on real green tissue of this truss/branch.

If a side of the branch is short/occluded, still pick the best visible green pixel
in that direction and set cuts_uncertain=true.

Stereo matching:
Same physical tomato in left and right images MUST share the same id.
If ambiguous, id=null and uncertain=true.

Do not hallucinate tomatoes.
Do not generate or modify images.
Return structured JSON only.
"""


def _user_prompt(
    left_width: int, left_height: int, right_width: int, right_height: int
) -> str:
    return f"""Detect tomatoes and return THREE spaced cut points per tomato.

For EACH tomato return:
- bbox (red fruit only)
- center
- cut_left   (branch, image-left side, away from fruit if possible)
- cut_middle (branch near THIS fruit's attachment)
- cut_right  (branch, image-right side, away from fruit if possible)

Spread cut_left / cut_middle / cut_right clearly apart along the vine.
Keep cut_left.x < cut_middle.x < cut_right.x when the geometry allows.

LEFT CAMERA IMAGE (IMAGE 1): {left_width}x{left_height}
RIGHT CAMERA IMAGE (IMAGE 2): {right_width}x{right_height}

Use original integer pixel coordinates (origin top-left).
Match the same physical tomatoes across left/right with shared IDs.
"""


def _data_url(path: Path) -> str:
    b64, mime = encode_image_base64(path)
    return f"data:{mime};base64,{b64}"


def _is_model_unavailable(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(
        token in text
        for token in (
            "model_not_found",
            "does not exist",
            "invalid model",
            "not available",
            "unknown model",
        )
    )


def _wrap_openai_error(exc: Exception, model: str) -> RuntimeError:
    if isinstance(exc, APITimeoutError):
        return RuntimeError(
            f"OpenAI API timed out after {OPENAI_TIMEOUT_SECONDS}s (model={model}): {exc}"
        )
    if isinstance(exc, APIConnectionError):
        return RuntimeError(f"OpenAI API connection failed (model={model}): {exc}")
    if isinstance(exc, APIStatusError):
        return RuntimeError(
            f"OpenAI API HTTP {exc.status_code} failure (model={model}): {exc}"
        )
    return RuntimeError(f"OpenAI API failure (model={model}): {exc}")


def _parse_response(client: OpenAI, model: str, input_messages: list) -> object:
    return client.responses.parse(
        model=model,
        input=input_messages,
        text_format=StereoDetectionResult,
    )


def detect_tomatoes(
    left_path: Path,
    right_path: Path,
    left_width: int,
    left_height: int,
    right_width: int,
    right_height: int,
) -> StereoDetectionResult:
    """Analyze stereo pair; return tomato centers + 3 branch cut points each."""
    api_key = load_api_key()
    client = OpenAI(api_key=api_key, timeout=OPENAI_TIMEOUT_SECONDS)

    left_url = _data_url(left_path)
    right_url = _data_url(right_path)

    input_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": _user_prompt(
                        left_width, left_height, right_width, right_height
                    ),
                },
                {"type": "input_text", "text": "IMAGE 1 — LEFT CAMERA:"},
                {
                    "type": "input_image",
                    "image_url": left_url,
                    "detail": IMAGE_DETAIL,
                },
                {"type": "input_text", "text": "IMAGE 2 — RIGHT CAMERA:"},
                {
                    "type": "input_image",
                    "image_url": right_url,
                    "detail": IMAGE_DETAIL,
                },
            ],
        },
    ]

    model = OPENAI_MODEL
    logger.info(
        "Calling OpenAI Responses API with model=%s detail=%s (three_cuts)",
        model,
        IMAGE_DETAIL,
    )

    try:
        response = _parse_response(client, model, input_messages)
    except OpenAIError as exc:
        if model == OPENAI_MODEL and _is_model_unavailable(exc):
            logger.warning(
                "Model %s unavailable (%s). Falling back to %s.",
                OPENAI_MODEL,
                exc,
                OPENAI_MODEL_FALLBACK,
            )
            model = OPENAI_MODEL_FALLBACK
            try:
                response = _parse_response(client, model, input_messages)
            except OpenAIError as fallback_exc:
                raise _wrap_openai_error(fallback_exc, model) from fallback_exc
        else:
            raise _wrap_openai_error(exc, model) from exc

    parsed = response.output_parsed
    if parsed is None:
        refusal = getattr(response, "output_text", None)
        raise RuntimeError(
            "OpenAI returned no structured detection payload "
            f"(refusal or empty parse). Raw text: {refusal!r}"
        )

    if not isinstance(parsed, StereoDetectionResult):
        try:
            parsed = StereoDetectionResult.model_validate(parsed)
        except Exception as exc:
            raise RuntimeError(f"Invalid structured response from OpenAI: {exc}") from exc

    logger.info(
        "OpenAI returned %d left and %d right tomato objects (model=%s)",
        len(parsed.left_image.objects),
        len(parsed.right_image.objects),
        model,
    )
    for side, image in (("LEFT", parsed.left_image), ("RIGHT", parsed.right_image)):
        for obj in image.objects:
            logger.debug(
                "OpenAI %s id=%s center=(%s,%s) "
                "cut_L=(%s,%s) cut_M=(%s,%s) cut_R=(%s,%s)",
                side,
                obj.id,
                obj.center.x,
                obj.center.y,
                obj.cut_left.x,
                obj.cut_left.y,
                obj.cut_middle.x,
                obj.cut_middle.y,
                obj.cut_right.x,
                obj.cut_right.y,
            )

    return parsed
