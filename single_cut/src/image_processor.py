"""Load images, validate detections, draw annotations, and save outputs."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from config import (
    FONT_SCALE,
    FONT_THICKNESS,
    LABEL_COLOR,
    LABEL_OUTLINE_COLOR,
    POINT_COLOR,
    POINT_OUTLINE_COLOR,
    POINT_OUTLINE_THICKNESS,
    POINT_RADIUS,
    STEM_LABEL_COLOR,
    STEM_POINT_COLOR,
)
from models import ImageDetections, Point, StereoDetectionResult, TomatoObject

logger = logging.getLogger(__name__)


class ImageLoadError(Exception):
    """Raised when an input image cannot be loaded."""


def load_image(path: Path) -> np.ndarray:
    """Load an image with OpenCV (BGR). Raises ImageLoadError on failure."""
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
    """Return (width, height) for an OpenCV image."""
    height, width = image.shape[:2]
    return width, height


def encode_image_base64(path: Path) -> tuple[str, str]:
    """Read file bytes and return (base64_str, mime_type)."""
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
    """Return True if bbox is fully inside the image."""
    b = obj.bbox
    if b.x_min < 0 or b.y_min < 0 or b.x_max > width or b.y_max > height:
        logger.warning(
            "%s tomato id=%s: bbox (%s,%s)-(%s,%s) outside %sx%s — rejecting",
            side,
            obj.id,
            b.x_min,
            b.y_min,
            b.x_max,
            b.y_max,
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
    """Return True if point is inside [0, width) x [0, height)."""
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
    """
    Recompute centers from bboxes, validate stem points,
    clamp metadata to actual image size, and drop invalid objects.
    """
    if detections.width != actual_width or detections.height != actual_height:
        logger.warning(
            "%s: model reported %sx%s but actual image is %sx%s. "
            "Using actual dimensions and validating coordinates against them.",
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

        # Prefer deterministic center from bbox over model-estimated center.
        center = obj.center_from_bbox()
        if obj.center.x != center.x or obj.center.y != center.y:
            logger.debug(
                "%s id=%s: model center (%s,%s) -> bbox center (%s,%s)",
                side,
                obj.id,
                obj.center.x,
                obj.center.y,
                center.x,
                center.y,
            )

        if not validate_point_in_image(
            center, actual_width, actual_height, side, obj.id, "center"
        ):
            continue

        stem = obj.stem_point
        if not validate_point_in_image(
            stem, actual_width, actual_height, side, obj.id, "stem_point"
        ):
            continue

        # Soft check: stem should be near the fruit. Allow extra room ABOVE the
        # fruit because the harvest cut sits on the pedicel/vine junction.
        pad_x = 50
        pad_below = 40
        pad_above = 90
        near_bbox = (
            obj.bbox.x_min - pad_x <= stem.x <= obj.bbox.x_max + pad_x
            and obj.bbox.y_min - pad_above <= stem.y <= obj.bbox.y_max + pad_below
        )
        stem_uncertain = obj.stem_uncertain
        if not near_bbox:
            logger.warning(
                "%s id=%s: stem_point (%s,%s) is far from fruit bbox — marking stem_uncertain",
                side,
                obj.id,
                stem.x,
                stem.y,
            )
            stem_uncertain = True

        valid_objects.append(
            obj.model_copy(
                update={
                    "center": center,
                    "stem_point": stem,
                    "label": "tomato",
                    "stem_uncertain": stem_uncertain,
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
    """Validate and normalize a full stereo detection result."""
    left = sanitize_image_detections(result.left_image, left_width, left_height, "LEFT")
    right = sanitize_image_detections(
        result.right_image, right_width, right_height, "RIGHT"
    )
    return StereoDetectionResult(left_image=left, right_image=right)


def annotate_image(image: np.ndarray, detections: ImageDetections) -> np.ndarray:
    """
    Draw tomato center + stem/cut points and IDs on a copy of the original image.
    Does not alter the input array.
    """
    marked = image.copy()
    for obj in detections.objects:
        tid = obj.id if obj.id is not None else "?"
        logger.debug(
            "OpenCV drawing id=%s center=(%s,%s) stem=(%s,%s) on %sx%s image",
            obj.id,
            obj.center.x,
            obj.center.y,
            obj.stem_point.x,
            obj.stem_point.y,
            detections.width,
            detections.height,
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

        stem_label = f"Cut #{tid}"
        if obj.stem_uncertain:
            stem_label += " ?"
        _draw_labeled_point(
            marked,
            obj.stem_point,
            STEM_POINT_COLOR,
            stem_label,
            STEM_LABEL_COLOR,
            text_offset=(POINT_RADIUS + 4, POINT_RADIUS + 16),
        )
    return marked


def save_image(path: Path, image: np.ndarray) -> None:
    """Write an image to disk, preserving dimensions (JPEG quality 95)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise OSError(f"Failed to write image: {path}")


def save_detections_json(path: Path, result: StereoDetectionResult) -> None:
    """Save validated detections as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = result.model_dump()
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def count_matched_ids(result: StereoDetectionResult) -> int:
    """Count object IDs present in both left and right images."""
    left_ids = {o.id for o in result.left_image.objects if o.id is not None}
    right_ids = {o.id for o in result.right_image.objects if o.id is not None}
    return len(left_ids & right_ids)
