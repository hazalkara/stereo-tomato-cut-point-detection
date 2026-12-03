#!/usr/bin/env python3
"""Stereo camera tomato detection — CLI entry point."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Allow running as `python src/main.py` from the project root.
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (  # noqa: E402
    DETECTIONS_JSON_PATH,
    LEFT_IMAGE_PATH,
    LEFT_MARKED_PATH,
    OUTPUT_DIR,
    RIGHT_IMAGE_PATH,
    RIGHT_MARKED_PATH,
)
from image_processor import (  # noqa: E402
    ImageLoadError,
    annotate_image,
    count_matched_ids,
    image_dimensions,
    load_image,
    sanitize_stereo_result,
    save_detections_json,
    save_image,
)
from openai_detector import detect_tomatoes  # noqa: E402


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def print_console_report(result) -> None:
    print("\nStereo Tomato Detection\n")

    print("LEFT IMAGE")
    if not result.left_image.objects:
        print("(no tomatoes detected)\n")
    else:
        for obj in result.left_image.objects:
            label = f"Tomato #{obj.id}" if obj.id is not None else "Tomato (unmatched)"
            print(label)
            print(f"Center:     ({obj.center.x}, {obj.center.y})")
            print(f"Stem/Cut:   ({obj.stem_point.x}, {obj.stem_point.y})")
            print(f"Confidence: {obj.confidence:.2f}")
            if obj.uncertain:
                print("Status: uncertain")
            if obj.stem_uncertain:
                print("Stem status: uncertain")
            print()

    print("RIGHT IMAGE")
    if not result.right_image.objects:
        print("(no tomatoes detected)\n")
    else:
        for obj in result.right_image.objects:
            label = f"Tomato #{obj.id}" if obj.id is not None else "Tomato (unmatched)"
            print(label)
            print(f"Center:     ({obj.center.x}, {obj.center.y})")
            print(f"Stem/Cut:   ({obj.stem_point.x}, {obj.stem_point.y})")
            print(f"Confidence: {obj.confidence:.2f}")
            if obj.uncertain:
                print("Status: uncertain")
            if obj.stem_uncertain:
                print("Stem status: uncertain")
            print()

    print("Output:")
    print(f"  {LEFT_MARKED_PATH}")
    print(f"  {RIGHT_MARKED_PATH}")
    print(f"  {DETECTIONS_JSON_PATH}")


def print_debug_summary(result) -> None:
    matched = count_matched_ids(result)
    left_n = len(result.left_image.objects)
    right_n = len(result.right_image.objects)
    print(f"\nDetected tomatoes: left={left_n}, right={right_n}")
    print(f"Matched left/right object IDs: {matched}")

    left_by_id = {o.id: o for o in result.left_image.objects if o.id is not None}
    right_by_id = {o.id: o for o in result.right_image.objects if o.id is not None}
    for obj_id in sorted(set(left_by_id) | set(right_by_id)):
        left = left_by_id.get(obj_id)
        right = right_by_id.get(obj_id)
        print(f"Tomato #{obj_id}")
        if left:
            print(
                f"  LEFT:  center=({left.center.x},{left.center.y})  "
                f"cut=({left.stem_point.x},{left.stem_point.y})"
            )
        else:
            print("  LEFT:  —")
        if right:
            print(
                f"  RIGHT: center=({right.center.x},{right.center.y})  "
                f"cut=({right.stem_point.x},{right.stem_point.y})"
            )
        else:
            print("  RIGHT: —")


def run() -> int:
    setup_logging()
    logger = logging.getLogger("main")

    print("Stereo Tomato Detection", flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        left_image = load_image(LEFT_IMAGE_PATH)
        right_image = load_image(RIGHT_IMAGE_PATH)
    except ImageLoadError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1

    left_w, left_h = image_dimensions(left_image)
    right_w, right_h = image_dimensions(right_image)
    print(f"Loaded LEFT image:  {left_w}x{left_h}  ({LEFT_IMAGE_PATH})")
    print(f"Loaded RIGHT image: {right_w}x{right_h}  ({RIGHT_IMAGE_PATH})")

    try:
        raw_result = detect_tomatoes(
            left_path=LEFT_IMAGE_PATH,
            right_path=RIGHT_IMAGE_PATH,
            left_width=left_w,
            left_height=left_h,
            right_width=right_w,
            right_height=right_h,
        )
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001 — surface unexpected API/SDK errors clearly
        logger.error("Unexpected OpenAI / detection failure: %s", exc)
        return 1

    try:
        result = sanitize_stereo_result(
            raw_result, left_w, left_h, right_w, right_h
        )
    except Exception as exc:
        logger.error("Failed to validate detection coordinates: %s", exc)
        return 1

    if not result.left_image.objects and not result.right_image.objects:
        logger.error(
            "Empty detection result: no valid tomatoes found in either image. "
            "Nothing to annotate."
        )
        # Still write JSON for debugging empty responses
        save_detections_json(DETECTIONS_JSON_PATH, result)
        print(f"Wrote empty detections to {DETECTIONS_JSON_PATH}")
        return 1

    print_debug_summary(result)

    print("\nSaving annotated images...")
    try:
        left_marked = annotate_image(left_image, result.left_image)
        right_marked = annotate_image(right_image, result.right_image)
        save_image(LEFT_MARKED_PATH, left_marked)
        save_image(RIGHT_MARKED_PATH, right_marked)
        save_detections_json(DETECTIONS_JSON_PATH, result)
    except OSError as exc:
        logger.error("Failed to write output: %s", exc)
        return 1

    print_console_report(result)
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
