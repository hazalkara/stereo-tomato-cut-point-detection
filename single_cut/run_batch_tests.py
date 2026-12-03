#!/usr/bin/env python3
"""Run single_cut on tomato/test1, test2, test3 into separate output folders."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from image_processor import (  # noqa: E402
    ImageLoadError,
    annotate_image,
    image_dimensions,
    load_image,
    sanitize_stereo_result,
    save_detections_json,
    save_image,
)
from openai_detector import detect_tomatoes  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
SINGLE_CUT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = SINGLE_CUT_ROOT / "output"

TEST_SPECS = (
    ("test1", "aydinlik"),
    ("test2", "karanlik"),
    ("test3", "masa_lambali"),
)


def find_stereo_pair(test_dir: Path) -> tuple[Path, Path]:
    left_candidates = sorted(test_dir.glob("left*.png")) + sorted(
        test_dir.glob("left*.jpg")
    )
    right_candidates = sorted(test_dir.glob("right*.png")) + sorted(
        test_dir.glob("right*.jpg")
    )
    if not left_candidates:
        raise FileNotFoundError(f"No left image in {test_dir}")
    if not right_candidates:
        raise FileNotFoundError(f"No right image in {test_dir}")
    return left_candidates[0], right_candidates[0]


def run_one(test_name: str, label: str) -> int:
    test_dir = REPO_ROOT / test_name
    out_dir = OUTPUT_ROOT / test_name
    out_dir.mkdir(parents=True, exist_ok=True)

    left_path, right_path = find_stereo_pair(test_dir)
    left_marked = out_dir / "left_marked.jpg"
    right_marked = out_dir / "right_marked.jpg"
    detections_json = out_dir / "detections.json"

    print(f"\n===== {test_name} ({label}) =====", flush=True)
    print(f"LEFT:  {left_path.name}")
    print(f"RIGHT: {right_path.name}")
    print(f"OUT:   {out_dir}")

    try:
        left_image = load_image(left_path)
        right_image = load_image(right_path)
    except ImageLoadError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    left_w, left_h = image_dimensions(left_image)
    right_w, right_h = image_dimensions(right_image)
    print(f"Loaded LEFT  {left_w}x{left_h}")
    print(f"Loaded RIGHT {right_w}x{right_h}")

    try:
        raw = detect_tomatoes(
            left_path=left_path,
            right_path=right_path,
            left_width=left_w,
            left_height=left_h,
            right_width=right_w,
            right_height=right_h,
        )
        result = sanitize_stereo_result(raw, left_w, left_h, right_w, right_h)
    except Exception as exc:  # noqa: BLE001
        logging.error("%s failed: %s", test_name, exc)
        return 1

    if not result.left_image.objects and not result.right_image.objects:
        logging.error("%s: empty detections", test_name)
        save_detections_json(detections_json, result)
        return 1

    for side_name, objs in (
        ("LEFT", result.left_image.objects),
        ("RIGHT", result.right_image.objects),
    ):
        print(side_name)
        for obj in objs:
            print(
                f"  Tomato #{obj.id}  center=({obj.center.x},{obj.center.y})  "
                f"cut=({obj.stem_point.x},{obj.stem_point.y})  "
                f"conf={obj.confidence:.2f}"
            )

    save_image(left_marked, annotate_image(left_image, result.left_image))
    save_image(right_marked, annotate_image(right_image, result.right_image))
    save_detections_json(detections_json, result)
    print(f"Saved {left_marked.name}, {right_marked.name}, {detections_json.name}")
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    print("single_cut batch: test1 / test2 / test3", flush=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    failures = 0
    for test_name, label in TEST_SPECS:
        try:
            failures += run_one(test_name, label)
        except Exception as exc:  # noqa: BLE001
            logging.error("%s crashed: %s", test_name, exc)
            failures += 1

    print(f"\nBatch done. failures={failures}")
    print(f"Outputs under: {OUTPUT_ROOT}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
