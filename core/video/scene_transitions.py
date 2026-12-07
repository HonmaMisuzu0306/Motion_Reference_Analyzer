"""Conservative transition episodes, separate from the adjacent-frame hard-cut detector.

Only supplied pictures are examined. A stable source, intermediate evidence and a
stable destination are required; finishing a partial selection never invents one.
The working buffer holds at most 96 small signatures spanning at most 1.5 seconds.
"""
from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

from video.scene_camera_transition import camera_transition
from video.scene_light_transition import light_transition
from video.scene_transition_profile import has_blended_transition

_SIZE = 32
_MAX_FRAMES = 96
_MAX_SECONDS = 1.5
_STABLE_SECONDS = .08
_STILL = 2.5


@dataclass(frozen=True)
class _Sample:
    time: float
    image: np.ndarray


def _distance(a, b):
    return float(np.linalg.norm(a - b, axis=2).mean())


def _photometric(a, b):
    """Fit one achromatic exposure change while requiring the same fixed artwork."""
    centered = a - a.mean()
    power = float(np.square(centered).sum())
    if power < 1:
        return None
    gain = float(np.sum(centered * (b - b.mean())) / power)
    bias = float(b.mean() - gain * a.mean())
    if not -.02 <= gain <= 1.2:
        return None
    return _distance(b, gain * a + bias)


def _progress(images, a, b):
    """A fixed pair of endpoints must explain every image with one global mixture."""
    delta = b - a
    power = float(np.square(delta).sum())
    if power < 1:
        return None
    limit = max(3.5, .06 * _distance(a, b))
    values = []
    for image in images:
        alpha = float(np.sum((image - a) * delta) / power)
        if not -.03 <= alpha <= 1.03 or _distance(image, a + alpha * delta) > limit:
            return None
        values.append(alpha)
    if np.min(np.diff(values), initial=0) < -.025:
        return None
    middle = [value for value in values if .025 < value < .975]
    if len(set(round(value, 2) for value in middle)) < 2:
        return None
    return values


def _wipe(images, a, b):
    delta = b - a
    power = np.square(delta).sum(axis=2)
    valid = power > 20 ** 2
    if valid.mean() < .35:
        return False
    stages, coverage = [], []
    limit = max(4, .06 * _distance(a, b))
    for image in images:
        alpha = np.sum((image - a) * delta, axis=2) / np.maximum(1, power)
        selected = alpha[valid]
        if np.mean((selected < -.08) | (selected > 1.08)) > .04:
            return False
        if _distance(image, a + np.clip(alpha, 0, 1)[..., None] * delta) > limit:
            return False
        # A moving mask reveals endpoint pixels; a new drawing cannot merely
        # have a similar global average or an arbitrary per-cell blend.
        if np.mean((selected < .12) | (selected > .88)) < .78:
            return False
        stages.append(np.clip(selected, 0, 1))
        coverage.append(float(np.clip(selected, 0, 1).mean()))
    if np.mean(np.min(np.diff(stages, axis=0), axis=0) < -.12) > .04:
        return False
    if np.min(np.diff(coverage), initial=0) < -.025:
        return False
    return len(set(round(value, 2) for value in coverage if .025 < value < .975)) >= 2


def _fade(images):
    brightness = [float(image.mean()) for image in images]
    for pivot in (int(np.argmin(brightness)), int(np.argmax(brightness))):
        extreme = images[pivot]
        if (8 < extreme.mean() < 247 or extreme.std() > 4
                or pivot < 3 or len(images) - pivot < 4):
            continue
        if (_progress(images[:pivot + 1], images[0], extreme) is not None
                and _progress(images[pivot:], extreme, images[-1]) is not None):
            return True
    return False


def _exposure_levels(images):
    a = images[0]
    levels = []
    for image in images:
        error = _photometric(a, image)
        if error is None or error > 4:
            return None
        levels.append(float(image.mean() - a.mean()))
    return np.array(levels)


def _flash(images):
    if len(images) < 5 or _distance(images[0], images[-1]) > _STILL:
        return False
    levels = _exposure_levels(images)
    if levels is None:
        return False
    sign = 1 if abs(levels.max()) >= abs(levels.min()) else -1
    amount = sign * levels
    peak = int(np.argmax(amount))
    # A genuinely shaped rise and fall distinguishes exposure flashes from a
    # one-frame picture insertion or an opaque two-frame white title card.
    distinct = {round(value / 4) for value in amount[1:-1] if value > 5}
    return (amount.max() > 25 and len(distinct) >= 3 and amount.min() >= -3
            and np.min(np.diff(amount[:peak + 1]), initial=0) >= -3
            and np.max(np.diff(amount[peak:]), initial=0) <= 3)


def _boundary_evidence(images):
    """Return whether to confirm a transition, or suppress a same-picture flash."""
    a, b = images[0], images[-1]
    if _distance(a, b) <= _STILL:
        return 'flash' if _flash(images) else None
    if _distance(a, b) < 25:
        return None
    exposure = _photometric(a, b)
    if exposure is not None and exposure <= 4:
        return None
    if (_fade(images) or _progress(images, a, b) is not None or _wipe(images, a, b)
            or has_blended_transition(images) or light_transition(images) or camera_transition(images)):
        return 'transition'
    return None


class TransitionReview:
    """Collect independent events; ``finish()`` returns all confirmed events.

    ``end`` is the first picture of the stable destination, even though later
    observations confirm its stability. ``cut`` is an observed PTS in [start,end)
    nearest the time midpoint, or None for a same-content exposure flash.
    """

    def __init__(self):
        self.events = []
        self._last = None
        self._anchor = None
        self._stable = None
        self._episode = []
        self._finished = False

    def push(self, time, image):
        if self._finished:
            raise ValueError('转场复核已结束')
        if not isfinite(time) or (self._last is not None and time <= self._last.time):
            raise ValueError('帧时间必须有限且严格递增')
        sample = _Sample(time, cv2.resize(image, (_SIZE, _SIZE), interpolation=cv2.INTER_AREA).astype(np.float32))
        same = self._last is not None and _distance(sample.image, self._last.image) <= _STILL
        if not same or _distance(sample.image, self._stable.image) > _STILL:
            self._stable = sample
        stable = same and time - self._stable.time >= _STABLE_SECONDS - 1e-9
        if self._anchor is None:
            if stable:
                self._anchor = sample
        elif not self._episode:
            if _distance(sample.image, self._anchor.image) <= _STILL:
                self._anchor = sample
            else:
                self._episode = [self._anchor, sample]
        else:
            self._episode.append(sample)
            if len(self._episode) > _MAX_FRAMES or time - self._episode[0].time > _MAX_SECONDS:
                self._episode = []
                self._anchor = sample if stable else None
            elif stable:
                endpoint = next(i for i, value in enumerate(self._episode) if value is self._stable)
                observations = self._episode[:endpoint + 1]
                images = [value.image for value in observations]
                kind = _boundary_evidence(images)
                if kind is not None:
                    start, end = observations[1].time, observations[-1].time
                    middle = min(observations[1:-1], key=lambda value: (round(abs(value.time - (start + end) / 2), 12), value.time))
                    self.events.append({'kind': kind, 'start': start, 'end': end,
                                        'cut': None if kind == 'flash' else middle.time})
                # A smooth exposure rise can pause at its peak before returning.
                # Keep it pending, but never confirm a flash without that return.
                levels = _exposure_levels(images) if kind is None else None
                waiting_for_return = (levels is not None
                                      and len({round(abs(value) / 4) for value in levels if abs(value) > 5}) >= 2)
                if not waiting_for_return:
                    self._episode = []
                    self._anchor = sample
        self._last = sample

    def finish(self):
        self._finished = True
        self._episode = []
        return list(self.events)
