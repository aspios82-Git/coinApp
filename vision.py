from math import isfinite
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


COPPER_SATURATION_THRESHOLD = 80.0
SAMPLE_PIXELS_PER_MM = 9.0
COIN_DIAMETERS_MM = {50: 21.6, 100: 24.0, 500: 26.5}
MIN_COIN_RADIUS = 65
MAX_COIN_RADIUS = 130
MIN_COIN_DISTANCE = 130


@dataclass(frozen=True)
class CoinCandidate:
    x: int
    y: int
    radius: int
    denomination: Optional[int]
    mean_saturation: float


def calibrate_pixels_per_mm(reference_radius_px: float, reference_diameter_mm: float) -> float:
    if not isfinite(reference_radius_px) or reference_radius_px <= 0:
        raise ValueError("Reference coin radius must be a positive finite number.")
    if not isfinite(reference_diameter_mm) or reference_diameter_mm <= 0:
        raise ValueError("Reference coin diameter must be a positive finite number.")
    return 2 * reference_radius_px / reference_diameter_mm


def _classify_coin(
    radius: float,
    mean_saturation: float,
    pixels_per_mm: Optional[float],
) -> Optional[int]:
    if mean_saturation >= COPPER_SATURATION_THRESHOLD:
        return 10
    if pixels_per_mm is None:
        return None

    radius_targets = {
        denomination: diameter_mm * pixels_per_mm / 2
        for denomination, diameter_mm in COIN_DIAMETERS_MM.items()
    }
    ranked = sorted(
        (abs(radius - expected_radius), denomination)
        for denomination, expected_radius in radius_targets.items()
    )
    minimum_margin = max(2.0, pixels_per_mm * 0.3)
    if ranked[1][0] - ranked[0][0] < minimum_margin:
        return None
    return ranked[0][1]


def _mean_center_saturation(
    hsv_image: np.ndarray,
    x: int,
    y: int,
    radius: float,
) -> float:
    image_height, image_width = hsv_image.shape[:2]
    sample_radius = max(1, round(radius * 0.45))
    left = max(0, x - sample_radius)
    right = min(image_width, x + sample_radius + 1)
    top = max(0, y - sample_radius)
    bottom = min(image_height, y + sample_radius + 1)

    y_coords, x_coords = np.ogrid[top:bottom, left:right]
    circle_mask = (x_coords - x) ** 2 + (y_coords - y) ** 2 <= sample_radius**2
    saturation = hsv_image[top:bottom, left:right, 1]
    return float(np.mean(saturation[circle_mask]))


def _refine_radius(
    gray_image: np.ndarray,
    x: float,
    y: float,
    hough_radius: float,
) -> float:
    start_radius = round(hough_radius) + max(3, round(hough_radius * 0.04))
    stop_radius = round(hough_radius) + max(8, round(hough_radius * 0.20))
    if stop_radius <= start_radius:
        return hough_radius

    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False, dtype=np.float32)
    radii = np.arange(start_radius, stop_radius, dtype=np.float32)
    map_x = x + radii[:, None] * np.cos(angles)[None, :]
    map_y = y + radii[:, None] * np.sin(angles)[None, :]
    samples = cv2.remap(
        gray_image.astype(np.float32),
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    edge_strength = np.abs(np.gradient(samples.mean(axis=1)))
    peak_index = int(np.argmax(edge_strength))
    if edge_strength[peak_index] < 5.0:
        return hough_radius
    return float(radii[peak_index])


def detect_coins(
    image_bgr: np.ndarray,
    pixels_per_mm: Optional[float] = None,
) -> Tuple[CoinCandidate, ...]:
    """Detect candidates in an 8-bit BGR image; pass scale for silver-coin classes."""
    if not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise ValueError("A non-empty BGR image is required.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("The image must have three BGR color channels.")
    if image_bgr.dtype != np.uint8:
        raise ValueError("The image must use 8-bit color values.")
    if pixels_per_mm is not None and (
        not isfinite(pixels_per_mm) or pixels_per_mm <= 0
    ):
        raise ValueError("Pixels per millimeter must be a positive finite number.")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(contrast, (7, 7), 1.5)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=MIN_COIN_DISTANCE,
        param1=80,
        param2=35,
        minRadius=MIN_COIN_RADIUS,
        maxRadius=MAX_COIN_RADIUS,
    )
    if circles is None:
        return ()

    hsv_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    candidates = []
    for circle_x, circle_y, radius in circles[0]:
        x = round(float(circle_x))
        y = round(float(circle_y))
        hough_radius = float(radius)
        refined_radius = _refine_radius(gray, float(circle_x), float(circle_y), hough_radius)
        mean_saturation = _mean_center_saturation(hsv_image, x, y, refined_radius)
        candidates.append(
            CoinCandidate(
                x=x,
                y=y,
                radius=round(refined_radius),
                denomination=_classify_coin(refined_radius, mean_saturation, pixels_per_mm),
                mean_saturation=mean_saturation,
            )
        )

    return tuple(sorted(candidates, key=lambda candidate: (candidate.y, candidate.x)))
