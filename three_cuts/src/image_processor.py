"""Load images, validate detections, draw annotations, and save outputs."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from config import (
    CUT_LEFT_COLOR,
    CUT_LEFT_LABEL_COLOR,
    CUT_MIDDLE_COLOR,
    CUT_MIDDLE_LABEL_COLOR,
    CUT_RIGHT_COLOR,
    CUT_RIGHT_LABEL_COLOR,
    FONT_SCALE,
    FONT_THICKNESS,
    LABEL_COLOR,
    LABEL_OUTLINE_COLOR,
    POINT_COLOR,
    POINT_OUTLINE_COLOR,
    POINT_OUTLINE_THICKNESS,
    POINT_RADIUS,
)
from models import ImageDetections, Point, StereoDetectionResult, TomatoObject

logger = logging.getLogger(__name__)


class ImageLoadError(Exception):
    """Raised when an input image cannot be loaded."""


def load_image(path: Path) -> np.ndarray:
    if not path.exists():
        raise ImageLoadError(f"Image not found: {path}")
    if not path.is_file():
        raise ImageLoadError(f"Path is not a file: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ImageLoadError(
            f"Failed to decode image (corrupt or unsupported format): {path}"
        )
    return image


def image_dimensions(image: np.ndarray) -> tuple[int, int]:
    height, width = image.shape[:2]
    return width, height


def encode_image_base64(path: Path) -> tuple[str, str]:
    import base64

    suffix = path.suffix.lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }
    mime_type = mime_map.get(suffix, "image/jpeg")
    data = path.read_bytes()
    if not data:
        raise ImageLoadError(f"Image file is empty: {path}")
    return base64.b64encode(data).decode("utf-8"), mime_type


def validate_bbox_in_image(
    obj: TomatoObject, width: int, height: int, side: str
) -> bool:
    b = obj.bbox
    if b.x_min < 0 or b.y_min < 0 or b.x_max > width or b.y_max > height:
        logger.warning(
            "%s tomato id=%s: bbox outside %sx%s — rejecting",
            side,
            obj.id,
            width,
            height,
        )
        return False
    return True


def validate_point_in_image(
    point: Point,
    width: int,
    height: int,
    side: str,
    obj_id: int | None,
    point_name: str,
) -> bool:
    if not (0 <= point.x < width and 0 <= point.y < height):
        logger.warning(
            "%s tomato id=%s: %s (%s, %s) outside %sx%s — rejecting",
            side,
            obj_id,
            point_name,
            point.x,
            point.y,
            width,
            height,
        )
        return False
    return True


def _draw_labeled_point(
    image: np.ndarray,
    point: Point,
    fill_color: tuple[int, int, int],
    label: str,
    label_color: tuple[int, int, int],
    text_offset: tuple[int, int],
) -> None:
    x, y = point.x, point.y
    cv2.circle(
        image,
        (x, y),
        POINT_RADIUS + POINT_OUTLINE_THICKNESS,
        POINT_OUTLINE_COLOR,
        -1,
    )
    cv2.circle(image, (x, y), POINT_RADIUS, fill_color, -1)
    text_origin = (x + text_offset[0], y + text_offset[1])
    cv2.putText(
        image,
        label,
        text_origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        FONT_SCALE,
        LABEL_OUTLINE_COLOR,
        FONT_THICKNESS + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        label,
        text_origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        FONT_SCALE,
        label_color,
        FONT_THICKNESS,
        cv2.LINE_AA,
    )


def sanitize_image_detections(
    detections: ImageDetections,
    actual_width: int,
    actual_height: int,
    side: str,
) -> ImageDetections:
    if detections.width != actual_width or detections.height != actual_height:
        logger.warning(
            "%s: model reported %sx%s but actual image is %sx%s.",
            side,
            detections.width,
            detections.height,
            actual_width,
            actual_height,
        )

    valid_objects: list[TomatoObject] = []
    for obj in detections.objects:
        if obj.label.lower() != "tomato":
            logger.warning(
                "%s: skipping non-tomato label %r (id=%s)", side, obj.label, obj.id
            )
            continue

        if not validate_bbox_in_image(obj, actual_width, actual_height, side):
            continue

        center = obj.center_from_bbox()
        if not validate_point_in_image(
            center, actual_width, actual_height, side, obj.id, "center"
        ):
            continue

        cuts = {
            "cut_left": obj.cut_left,
            "cut_middle": obj.cut_middle,
            "cut_right": obj.cut_right,
        }
        if any(
            not validate_point_in_image(
                pt, actual_width, actual_height, side, obj.id, name
            )
            for name, pt in cuts.items()
        ):
            continue

        cuts_uncertain = obj.cuts_uncertain

        # Prefer left < middle < right along x; warn only.
        if not (obj.cut_left.x < obj.cut_middle.x < obj.cut_right.x):
            logger.warning(
                "%s id=%s: cut x-order is not left<middle<right "
                "(L=%s M=%s R=%s) — marking cuts_uncertain",
                side,
                obj.id,
                obj.cut_left.x,
                obj.cut_middle.x,
                obj.cut_right.x,
            )
            cuts_uncertain = True

        # Soft proximity: cuts should not be absurdly far from the fruit.
        pad_x = 220
        pad_above = 120
        pad_below = 80
        for name, pt in cuts.items():
            near = (
                obj.bbox.x_min - pad_x <= pt.x <= obj.bbox.x_max + pad_x
                and obj.bbox.y_min - pad_above <= pt.y <= obj.bbox.y_max + pad_below
            )
            if not near:
                logger.warning(
                    "%s id=%s: %s (%s,%s) far from fruit — marking cuts_uncertain",
                    side,
                    obj.id,
                    name,
                    pt.x,
                    pt.y,
                )
                cuts_uncertain = True

        valid_objects.append(
            obj.model_copy(
                update={
                    "center": center,
                    "label": "tomato",
                    "cuts_uncertain": cuts_uncertain,
                }
            )
        )

    return ImageDetections(
        width=actual_width,
        height=actual_height,
        objects=valid_objects,
    )


def sanitize_stereo_result(
    result: StereoDetectionResult,
    left_width: int,
    left_height: int,
    right_width: int,
    right_height: int,
) -> StereoDetectionResult:
    left = sanitize_image_detections(result.left_image, left_width, left_height, "LEFT")
    right = sanitize_image_detections(
        result.right_image, right_width, right_height, "RIGHT"
    )
    return StereoDetectionResult(left_image=left, right_image=right)


def annotate_image(image: np.ndarray, detections: ImageDetections) -> np.ndarray:
    """Draw tomato center + 3 cut points (no connecting lines)."""
    marked = image.copy()
    for obj in detections.objects:
        tid = obj.id if obj.id is not None else "?"
        logger.debug(
            "OpenCV id=%s center=(%s,%s) L=(%s,%s) M=(%s,%s) R=(%s,%s)",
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

        center_label = f"Tomato #{tid}"
        if obj.uncertain:
            center_label += " ?"
        _draw_labeled_point(
            marked,
            obj.center,
            POINT_COLOR,
            center_label,
            LABEL_COLOR,
            text_offset=(POINT_RADIUS + 4, -4),
        )

        suffix = " ?" if obj.cuts_uncertain else ""
        _draw_labeled_point(
            marked,
            obj.cut_left,
            CUT_LEFT_COLOR,
            f"CutL #{tid}{suffix}",
            CUT_LEFT_LABEL_COLOR,
            text_offset=(POINT_RADIUS + 4, -10),
        )
        _draw_labeled_point(
            marked,
            obj.cut_middle,
            CUT_MIDDLE_COLOR,
            f"CutM #{tid}{suffix}",
            CUT_MIDDLE_LABEL_COLOR,
            text_offset=(POINT_RADIUS + 4, 4),
        )
        _draw_labeled_point(
            marked,
            obj.cut_right,
            CUT_RIGHT_COLOR,
            f"CutR #{tid}{suffix}",
            CUT_RIGHT_LABEL_COLOR,
            text_offset=(POINT_RADIUS + 4, 18),
        )
    return marked


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise OSError(f"Failed to write image: {path}")


def save_detections_json(path: Path, result: StereoDetectionResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.model_dump(), indent=2) + "\n", encoding="utf-8")


def count_matched_ids(result: StereoDetectionResult) -> int:
    left_ids = {o.id for o in result.left_image.objects if o.id is not None}
    right_ids = {o.id for o in result.right_image.objects if o.id is not None}
    return len(left_ids & right_ids)
