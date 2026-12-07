"""Stream display frames through DINOv2 and apply the validated A1 cut rules."""
import logging
import os
from functools import lru_cache
from math import isfinite
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

BATCH_SIZE = 64
MIN_JUMP = 0.14
PEAK_RATIO = 1.4
FULL_FRAME_JUMP = 0.46
RETURN_SIMILARITY = 0.84
STRUCTURE_SIMILARITY = 0.62
RETAINED_REGIONS = 3

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_PROVIDERS = ('DmlExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider')
_SESSION_LOCK = Lock()
_RUN_LOCK = Lock()  # DirectML requires serial Run calls on a shared session.
_LOG = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_session(path: Path):
    try:
        import onnxruntime as ort
    except (ImportError, OSError):
        return None

    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    available = ort.get_available_providers()
    for provider in _PROVIDERS:
        if provider not in available:
            continue
        try:
            session = ort.InferenceSession(str(path), sess_options=options, providers=[provider])
            if session.get_providers()[0] == provider:
                return session
        except Exception as exc:
            _LOG.warning('DINOv2 session initialization failed on %s: %s', provider, exc)
    return None


def dino_session():
    if os.getenv('MRA_SCENE_ENGINE') == 'fallback':
        return None
    override = os.getenv('MRA_DINO_ONNX_PATH')
    paths = [Path(override).expanduser()] if override else []
    paths.append(Path.home() / '.cache/mra-v21-dino/dinov2-s14-fp16.onnx')
    for path in paths:
        if path.is_file():
            with _SESSION_LOCK:
                return _load_session(path.resolve())
    return None


def _image_similarity(cosine: np.ndarray) -> np.ndarray:
    # Give CLS, global patch mean, and the nine spatial regions equal weight.
    return (cosine[:, 0] + cosine[:, 1] + cosine[:, 2:].mean(axis=1)) / 3


def dino_cuts(features: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """Return frame indices of A1 cuts. Features are L2-normalized per token."""
    count = len(features)
    if count < 2:
        return np.empty(0, dtype=np.intp)

    cosine = {lag: np.einsum('nrd,nrd->nr', features[:-lag], features[lag:])
              for lag in range(1, 5)}
    similarity = _image_similarity(cosine[1])
    jump = np.r_[0, np.clip(1 - similarity, 0, 2), 0]
    before, edge, after = jump[:-2], jump[1:-1], jump[2:]
    strong = (edge >= MIN_JUMP) & (edge >= PEAK_RATIO * (before + after) / 2)
    peaks = (edge > before) & (edge >= after)
    flashes = np.zeros(count, dtype=bool)
    inserts = np.zeros_like(flashes)
    for length in (1, 2):
        first = np.arange(1, count - length)
        last = first + length
        middle = flat[first] if length == 1 else flat[first] & flat[first + 1]
        flash = middle & ~flat[first - 1] & ~flat[last]
        flashes[first[flash]] = flashes[last[flash]] = True

        weakest_edge = np.minimum(jump[first], jump[last])
        nearby = (jump[first - 1] + jump[last + 1]) / 2
        if length == 2:
            nearby = np.maximum(nearby, jump[first + 1])
        textured = ~flat[first] & ~flat[last - 1]
        short = textured & (weakest_edge >= np.maximum(MIN_JUMP, PEAK_RATIO * nearby))
        inserts[first[short]] = inserts[last[short]] = True

    candidates = (np.r_[False, strong & peaks] & ~flashes) | inserts
    # Large jumps between textured frames survive even in a run of rapid cuts.
    direct = np.r_[False, (edge >= FULL_FRAME_JUMP) & ~flat[:-1] & ~flat[1:]]
    suppress = np.zeros_like(flashes)
    for length in (1, 2, 3):
        first = np.arange(1, count - length)
        last = first + length
        returned = _image_similarity(cosine[length + 1])
        disturbance = (returned >= RETURN_SIMILARITY) & ~flat[first - 1] & ~flat[last]
        for offset in range(length):
            left = cosine[offset + 1][first - 1]
            right = cosine[length - offset][first + offset]
            close = np.maximum(left, right)
            retained = (close[:, 2:] >= RETURN_SIMILARITY).sum(axis=1)
            related = (_image_similarity(close) >= STRUCTURE_SIMILARITY) | (retained >= RETAINED_REGIONS)
            disturbance &= related | flat[first + offset]
        for offset in range(length + 1):
            edge_frame = first + offset
            suppress[edge_frame[disturbance & (jump[edge_frame] > 1 - returned)]] = True

    return np.flatnonzero((candidates | direct) & ~suppress)


class DinoSceneDetector:
    """Retain one input batch plus features, black/white flags and source times."""

    def __init__(self, session):
        self._session = session
        self._batch = np.empty((BATCH_SIZE, 3, 126, 126), dtype=np.float16)
        self._used = 0
        self._features = []
        self._flat = []
        self._times = []
        self._finished = False

    def push(self, time: float, image: np.ndarray) -> list[float]:
        if self._finished:
            raise ValueError('判定器已结束')
        if not isfinite(time) or (self._times and time <= self._times[-1]):
            raise ValueError('帧时间必须有限且严格递增')

        small = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
        black = np.mean(cv2.inRange(small, (0, 0, 0), (8, 8, 8)) != 0)
        white = np.mean(cv2.inRange(small, (247, 247, 247), (255, 255, 255)) != 0)
        self._flat.append(max(black, white) >= 0.98)
        self._times.append(time)
        rgb = cv2.resize(small[:, :, ::-1].astype(np.float32), (126, 126),
                         interpolation=cv2.INTER_LINEAR)
        self._batch[self._used] = ((rgb / 255 - _MEAN) / _STD).transpose(2, 0, 1)
        self._used += 1
        if self._used == BATCH_SIZE:
            self._flush()
        return []

    def _flush(self):
        with _RUN_LOCK:
            features, = self._session.run(['features'], {'pixel_values': self._batch[:self._used]})
        self._features.append(features)
        self._used = 0

    def finish(self) -> list[float]:
        if self._finished:
            return []
        self._finished = True
        if self._used:
            self._flush()
        if not self._features:
            return []
        features = np.concatenate(self._features)
        self._features.clear()
        return [self._times[i] for i in dino_cuts(features, np.asarray(self._flat, dtype=bool))]
