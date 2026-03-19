from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np


Rect = Tuple[int, int, int, int]

_board_rect_cache: Dict[str, Dict[str, float]] = {}


def _window_signature(window_bounds: dict) -> Tuple[int, int, int, int]:
    return (
        int(window_bounds["x"]),
        int(window_bounds["y"]),
        int(window_bounds["width"]),
        int(window_bounds["height"]),
    )


def get_cached_board_rect(game_version: str, window_bounds: dict) -> Optional[Rect]:
    cached = _board_rect_cache.get(game_version)
    if not cached:
        return None

    if cached["window_signature"] != _window_signature(window_bounds):
        return None

    return cached["rect"]


def set_cached_board_rect(game_version: str, window_bounds: dict, rect: Rect) -> Rect:
    _board_rect_cache[game_version] = {
        "window_signature": _window_signature(window_bounds),
        "rect": rect,
    }
    return rect


def get_default_board_rect(window_bounds: dict, game_version: str) -> Rect:
    width = int(window_bounds["width"])
    height = int(window_bounds["height"])
    origin_x = int(window_bounds["x"])
    origin_y = int(window_bounds["y"])

    if game_version == "4x4":
        start_y = int(height * 0.47)
        end_y = int(height * 0.79)
        start_x = int(width * 0.11)
        end_x = int(width * 0.89)
    else:
        start_y = int(height * 0.44)
        end_y = int(height * 0.82)
        start_x = int(width * 0.06)
        end_x = int(width * 0.94)

    return (
        origin_x + start_x,
        origin_y + start_y,
        origin_x + end_x,
        origin_y + end_y,
    )


def detect_word_hunt_board_rect(
    image_bgr: np.ndarray,
) -> Optional[Rect]:
    height, width = image_bgr.shape[:2]
    roi_start_y = int(height * 0.35)
    roi_end_y = int(height * 0.92)
    roi = image_bgr[roi_start_y:roi_end_y, :]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # The tile faces are consistently bright beige across Word Hunt variants.
    wood_mask = cv2.inRange(
        hsv,
        np.array([5, 20, 120], dtype=np.uint8),
        np.array([40, 180, 255], dtype=np.uint8),
    )

    kernel_size = max(9, int(min(height, width) * 0.04))
    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    wood_mask = cv2.morphologyEx(wood_mask, cv2.MORPH_CLOSE, kernel)
    wood_mask = cv2.dilate(wood_mask, kernel, iterations=1)

    contours, _ = cv2.findContours(wood_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    min_area = width * height * 0.03
    best_rect = None
    best_area = 0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        x, y, rect_w, rect_h = cv2.boundingRect(contour)
        aspect_ratio = rect_w / max(rect_h, 1)
        if not 0.75 <= aspect_ratio <= 1.35:
            continue

        if area > best_area:
            best_area = area
            best_rect = (x, y + roi_start_y, rect_w, rect_h)

    if not best_rect:
        return None

    x, y, rect_w, rect_h = best_rect
    # Keep only a tiny safety margin. Larger padding pulls in the green frame,
    # which then contaminates the edge cell crops.
    padding = int(min(rect_w, rect_h) * 0.01)

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(width, x + rect_w + padding)
    y2 = min(height, y + rect_h + padding)

    return (x1, y1, x2, y2)


def project_image_rect_to_screen_rect(
    image_rect: Rect,
    capture_origin: Tuple[int, int],
    capture_size: Tuple[int, int],
    image_size: Tuple[int, int],
) -> Rect:
    x1, y1, x2, y2 = image_rect
    capture_x, capture_y = capture_origin
    capture_width, capture_height = capture_size
    image_width, image_height = image_size

    scale_x = capture_width / max(image_width, 1)
    scale_y = capture_height / max(image_height, 1)

    return (
        int(round(capture_x + (x1 * scale_x))),
        int(round(capture_y + (y1 * scale_y))),
        int(round(capture_x + (x2 * scale_x))),
        int(round(capture_y + (y2 * scale_y))),
    )


def project_screen_rect_to_image_rect(
    screen_rect: Rect,
    capture_origin: Tuple[int, int],
    capture_size: Tuple[int, int],
    image_size: Tuple[int, int],
) -> Rect:
    x1, y1, x2, y2 = screen_rect
    capture_x, capture_y = capture_origin
    capture_width, capture_height = capture_size
    image_width, image_height = image_size

    scale_x = image_width / max(capture_width, 1)
    scale_y = image_height / max(capture_height, 1)

    return (
        int(round((x1 - capture_x) * scale_x)),
        int(round((y1 - capture_y) * scale_y)),
        int(round((x2 - capture_x) * scale_x)),
        int(round((y2 - capture_y) * scale_y)),
    )
