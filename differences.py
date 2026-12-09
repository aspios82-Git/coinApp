from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


DIFFERENCE_THRESHOLD = 20
MIN_DIFFERENCE_AREA = 100


@dataclass(frozen=True)
class DifferenceCandidate:
    x: int
    y: int
    width: int
    height: int
    area: float


@dataclass(frozen=True)
class DifferenceDetection:
    aligned_image_b: np.ndarray
    difference_mask: np.ndarray
    candidates: Tuple[DifferenceCandidate, ...]
    alignment_score: float


def _validate_image(image: np.ndarray, name: str) -> None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("{} must be a non-empty image.".format(name))
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("{} must have three BGR color channels.".format(name))
    if image.dtype != np.uint8:
        raise ValueError("{} must use 8-bit color values.".format(name))


def _match_dimensions(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if image.shape[1] == width and image.shape[0] == height:
        return image
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def _align_image(
    image_a: np.ndarray,
    image_b: np.ndarray,
) -> Tuple[np.ndarray, float]:
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        200,
        1e-7,
    )
    try:
        score, warp = cv2.findTransformECC(
            gray_a,
            gray_b,
            warp,
            cv2.MOTION_EUCLIDEAN,
            criteria,
            None,
            5,
        )
    except cv2.error as error:
        raise ValueError("이미지 정렬에 실패했습니다. 두 사진을 확인해 주세요.") from error

    height, width = gray_a.shape
    aligned = cv2.warpAffine(
        image_b,
        warp,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned, float(score)


def _find_candidates(mask: np.ndarray) -> Tuple[DifferenceCandidate, ...]:
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    candidates = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < MIN_DIFFERENCE_AREA:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        candidates.append(
            DifferenceCandidate(
                x=x,
                y=y,
                width=width,
                height=height,
                area=area,
            )
        )
    return tuple(sorted(candidates, key=lambda item: (item.y, item.x)))


def detect_differences(
    image_a: np.ndarray,
    image_b: np.ndarray,
) -> DifferenceDetection:
    """Align B to A, then return thresholded difference regions."""
    _validate_image(image_a, "Image A")
    _validate_image(image_b, "Image B")

    height, width = image_a.shape[:2]
    resized_b = _match_dimensions(image_b, width, height)
    aligned_b, alignment_score = _align_image(image_a, resized_b)

    channel_difference = cv2.absdiff(image_a, aligned_b)
    difference_strength = np.max(channel_difference, axis=2).astype(np.uint8)
    _, mask = cv2.threshold(
        difference_strength,
        DIFFERENCE_THRESHOLD,
        255,
        cv2.THRESH_BINARY,
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    return DifferenceDetection(
        aligned_image_b=aligned_b,
        difference_mask=mask,
        candidates=_find_candidates(mask),
        alignment_score=alignment_score,
    )
