"""Pydantic models for stereo tomato detection with 3 branch cut points."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class Point(BaseModel):
    x: int
    y: int


class BoundingBox(BaseModel):
    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @model_validator(mode="after")
    def validate_box_order(self) -> BoundingBox:
        if self.x_min >= self.x_max:
            raise ValueError(
                f"Invalid bbox: x_min ({self.x_min}) must be < x_max ({self.x_max})"
            )
        if self.y_min >= self.y_max:
            raise ValueError(
                f"Invalid bbox: y_min ({self.y_min}) must be < y_max ({self.y_max})"
            )
        return self


class TomatoObject(BaseModel):
    """Tomato detection with three spatially distinct branch cut candidates.

    cut_left / cut_middle / cut_right are three harvest-candidate points on the
    vine/branch of THIS tomato, spaced apart (image-left, middle, image-right).
    """

    id: Optional[int] = Field(
        default=None,
        description="Shared stereo object ID, or null if unmatched/uncertain",
    )
    label: str = "tomato"
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    center: Point
    cut_left: Point = Field(description="Cut candidate on the LEFT side of the branch")
    cut_middle: Point = Field(
        description="Cut candidate near the MIDDLE / fruit attachment on the branch"
    )
    cut_right: Point = Field(description="Cut candidate on the RIGHT side of the branch")
    uncertain: bool = False
    cuts_uncertain: bool = False

    def center_from_bbox(self) -> Point:
        cx = round((self.bbox.x_min + self.bbox.x_max) / 2)
        cy = round((self.bbox.y_min + self.bbox.y_max) / 2)
        return Point(x=cx, y=cy)


class ImageDetections(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    objects: list[TomatoObject] = Field(default_factory=list)

    @field_validator("objects")
    @classmethod
    def ensure_list(cls, value: list[TomatoObject]) -> list[TomatoObject]:
        return value or []


class StereoDetectionResult(BaseModel):
    left_image: ImageDetections
    right_image: ImageDetections
