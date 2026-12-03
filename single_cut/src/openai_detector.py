"""OpenAI Vision detector for stereo tomato localization."""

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

You will receive two images of approximately the same physical scene.

IMAGE 1 is the LEFT camera image.
IMAGE 2 is the RIGHT camera image.

The scene contains tomatoes.

Your task is to detect every clearly visible tomato in both images.

For every detected tomato:
1. Assign an object ID.
2. Identify its bounding box around the RED FRUIT BODY only (not the whole vine).
3. Calculate the center point of that fruit bounding box.
4. Locate the STEM / CUT point (stem_point) for harvesting that tomato.
5. Return BOTH points as integer pixel coordinates in the original image.
6. Origin: top-left. X right, Y down. Integer pixels only. No normalized coords.

========================
stem_point — CRITICAL
========================
stem_point is the harvest cut location for THIS tomato.

If the tomato is still attached to a vine / truss:
- Start at the top of the RED fruit and move only a short distance upward.
- Place stem_point on THIS fruit's own short green pedicel / calyx junction —
  the green attachment directly above the fruit where you would snip to harvest it.
- Prefer the center of that short attachment, usually only a few to ~40 pixels
  above the top of the red fruit.
- The point MUST land on green plant tissue belonging to THIS tomato.
- Do NOT place stem_point on the red fruit skin.
- Do NOT climb far up to distant vine tips, upward stubs, or leftover empty nodes.
- Do NOT use neighboring dried calyxes or other fruits' stems.
- Do NOT place the point in empty background / air beside the stem.
- Do NOT use the table reflection.

If the tomato is detached (no vine visible):
- Place stem_point on the calyx / stem scar on the fruit (where the stem was cut).

Accuracy checklist before returning stem_point:
1. Is this pixel on green stem tissue belonging to THIS tomato?
2. Is it the joint used to detach THIS fruit from the vine (or the cut scar if detached)?
3. Is it NOT on the red fruit body and NOT on a different vine node?
If any answer is no, refine the coordinate.

If the exact cut joint is hard to see, choose the closest visible green attachment
pixel for THIS fruit and set stem_uncertain=true.

========================
Stereo ID matching
========================
The same physical tomato in left and right must share the same object ID.
Example:
LEFT:  id 1 -> center (320,234), stem_point (318,176)
RIGHT: id 1 -> center (396,251), stem_point (394,195)

If matching is ambiguous, set id=null and uncertain=true.

Do not hallucinate tomatoes.
Ignore table reflections, leaves-only regions, and non-tomato red objects.

Do not modify or generate any image.
Do not draw anything.
Do not return base64 images.
Return structured JSON only matching the required schema.
"""


def _user_prompt(
    left_width: int, left_height: int, right_width: int, right_height: int
) -> str:
    return f"""Analyze this stereo pair and detect all tomatoes.

For EACH tomato return:
- bbox around the red fruit body only
- center = bbox midpoint
- stem_point = harvest cut pixel on THIS tomato's own short green pedicel/calyx
  immediately above the fruit (on green tissue, not red skin, not distant vine tips)

Be especially careful with stem_point accuracy. Zoom your attention onto the
green junction above each fruit and pick one precise pixel there.

LEFT CAMERA IMAGE (IMAGE 1):
- Original width: {left_width} pixels
- Original height: {left_height} pixels

RIGHT CAMERA IMAGE (IMAGE 2):
- Original width: {right_width} pixels
- Original height: {right_height} pixels

All coordinates MUST be integer pixels in each image's ORIGINAL coordinate system
(origin top-left, x right, y down). Width/height fields must match the dimensions above.

Match the same physical tomatoes across left and right with shared IDs when confident.
Set id=null when a tomato cannot be confidently matched to the other view.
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
    """
    Send both stereo images to OpenAI Vision and return structured detections.

    OpenAI is used ONLY for analysis — never for image generation or annotation.
    """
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
        "Calling OpenAI Responses API with model=%s detail=%s", model, IMAGE_DETAIL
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
                "OpenAI %s id=%s center=(%s,%s) stem=(%s,%s) bbox=(%s,%s)-(%s,%s) conf=%.3f",
                side,
                obj.id,
                obj.center.x,
                obj.center.y,
                obj.stem_point.x,
                obj.stem_point.y,
                obj.bbox.x_min,
                obj.bbox.y_min,
                obj.bbox.x_max,
                obj.bbox.y_max,
                obj.confidence,
            )

    return parsed
