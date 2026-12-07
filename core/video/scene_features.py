"""Lightweight adjacent-frame detection for installations without DINOv2."""
from collections import deque
from math import isfinite

import cv2
import numpy as np

SCENE_DETECT_VERSION = 'dino-v1'
SCENE_CUT_THRESHOLD = 25.0


def frame_signature(frame: np.ndarray, bins: int = 16) -> np.ndarray:
    """Keep the layout of area-averaged BGR cells, including for tiny source frames."""
    return cv2.resize(frame, (bins, bins), interpolation=cv2.INTER_AREA).astype(np.float32)


def scene_change_score(previous: np.ndarray, current: np.ndarray) -> float:
    # Average magnitudes so that changes in opposite directions do not cancel.
    return float(np.linalg.norm(current - previous, axis=2).mean())


class SceneBoundaryDetector:
    """Check frame differences with one frame of lookahead for a uniform flash."""

    def __init__(self, threshold: float = SCENE_CUT_THRESHOLD):
        if not isfinite(threshold) or threshold < 0:
            raise ValueError('切镜阈值必须为非负有限值')
        self.threshold = threshold
        self._frames = deque(maxlen=3)
        self._pending = False
        self._finished = False

    def push(self, time: float, image: np.ndarray) -> list[float]:
        if self._finished:
            raise ValueError('判定器已结束')
        if not isfinite(time) or (self._frames and time <= self._frames[-1][0]):
            raise ValueError('帧时间必须有限且严格递增')

        # Coarse cells reduce sensitivity to small shifts in a textured picture.
        signature = frame_signature(image, bins=8)
        next_cut = bool(self._frames and scene_change_score(self._frames[-1][1], signature) > self.threshold)
        self._frames.append((time, signature))
        cuts = []
        if self._pending:
            (_, before), (at, middle), (_, after) = self._frames
            if next_cut and time - at <= .1 + 1e-9 and self._is_flash(before, middle, after):
                next_cut = False
                if scene_change_score(before, after) > self.threshold:
                    cuts.append(at)
            else:
                cuts.append(at)
        self._pending = next_cut
        return cuts

    def _is_flash(self, before, middle, after):
        color = middle.mean(axis=(0, 1))
        if scene_change_score(middle, color) > 8:
            return False
        left, right = before.mean(axis=(0, 1)), after.mean(axis=(0, 1))
        outside = np.maximum(0, np.maximum(np.minimum(left, right) - color, color - np.maximum(left, right)))
        return float(np.linalg.norm(outside)) > self.threshold

    def finish(self) -> list[float]:
        if self._finished:
            return []
        self._finished = True
        return [self._frames[-1][0]] if self._pending else []
