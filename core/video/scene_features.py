"""Bounded, shared hard-cut detection with motion and single-frame flash evidence."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from math import isfinite

import cv2
import numpy as np
from scenedetect.detectors import AdaptiveDetector

from video.scene_continuity import (
    FEATURE_SIZE,
    continuous_tracks,
    describe_features,
    match_features,
)
from video.scene_effects import (
    FLOW_SIZE,
    continuous_deformation,
    continuous_light,
    deformation,
    light_support,
)
from video.scene_ink_motion import continuous_ink, ink_flow
from video.scene_light_transition import (
    spatial_light_change,
    textured_light_flash,
    uniform_exposure_ramp,
)
from video.scene_local_insert import (
    confirms_local_insert,
    local_insert_region,
    same_insert_location,
)
from video.scene_matte import opening_letterbox, same_matte_picture
from video.scene_refocus import held_detail, refocus

SCENE_DETECT_VERSION = 'spatial-transition-ranges-v18'
SCENE_CUT_THRESHOLD = 25.0
_MAX_FLASH_SECONDS = .1
_MAX_LOCAL_INSERT_SECONDS = .1
MOTION_SIZE = FLOW_SIZE
_WINDOW = cv2.createHanningWindow((MOTION_SIZE, MOTION_SIZE), cv2.CV_32F)
_PROBES = np.array([[12, 12], [52, 12], [12, 52], [52, 52], [32, 32]], np.float32)


def frame_signature(frame: np.ndarray, bins: int = 16) -> np.ndarray:
    """Keep the layout of area-averaged BGR cells, including for tiny source frames."""
    return cv2.resize(frame, (bins, bins), interpolation=cv2.INTER_AREA).astype(np.float32)


def scene_change_score(previous: np.ndarray, current: np.ndarray) -> float:
    # Average magnitudes, not signed differences: swapped regions must not cancel out.
    return float(np.linalg.norm(current - previous, axis=2).mean())


@dataclass(frozen=True)
class _Frame:
    time: float
    signature: np.ndarray
    rgb: np.ndarray
    detail: np.ndarray

    @cached_property
    def features(self):
        return describe_features(self.detail)

    @cached_property
    def gray(self) -> np.ndarray:
        return cv2.cvtColor(self.rgb, cv2.COLOR_BGR2GRAY)

    @cached_property
    def color(self) -> np.ndarray:
        return self.rgb.mean(axis=(0, 1))

    @cached_property
    def contrast(self) -> float:
        return float(np.linalg.norm(self.rgb - self.color, axis=2).mean())


@dataclass(frozen=True)
class _Motion:
    displacement: np.ndarray
    elapsed: float


def _describe(time: float, image: np.ndarray, resize_pool: ThreadPoolExecutor | None = None) -> _Frame:
    if not isfinite(time):
        raise ValueError('帧时间必须为有限值')
    # Always sample the original pixels. Cascading the resizes can move a
    # low-contrast cut or flash across its threshold through uint8 rounding.
    if resize_pool is not None and image.shape[0] * image.shape[1] >= 1280 * 720:
        signature = resize_pool.submit(frame_signature, image)
        detail_task = resize_pool.submit(cv2.resize, image, (FEATURE_SIZE, FEATURE_SIZE),
                                         interpolation=cv2.INTER_AREA)
        rgb = frame_signature(image, MOTION_SIZE)
        return _Frame(time, signature.result(), rgb, detail_task.result())
    detail = cv2.resize(image, (FEATURE_SIZE, FEATURE_SIZE), interpolation=cv2.INTER_AREA)
    return _Frame(time, frame_signature(image), frame_signature(image, MOTION_SIZE), detail)


def _translation(previous: _Frame, current: _Frame) -> _Motion | None:
    """Accept only textured, well-overlapped small translations with low RGB residual.

    Phase correlation proposes the shift; the color residual verifies it. This is
    intentionally bounded to avoid matching unrelated half-frame/layout swaps.
    """
    if previous.gray.std() < 5 or current.gray.std() < 5:
        return None
    shift, response = cv2.phaseCorrelate(
        previous.gray - previous.gray.mean(), current.gray - current.gray.mean(), _WINDOW)
    dx, dy = shift
    if not all(isfinite(value) for value in (dx, dy, response)) or response < .6:
        return None
    if max(abs(dx), abs(dy)) > MOTION_SIZE * .2:
        return None
    overlap = (1 - abs(dx) / MOTION_SIZE) * (1 - abs(dy) / MOTION_SIZE)
    if overlap < .75:
        return None
    matrix = np.array([[1, 0, -dx], [0, 1, -dy]], np.float32)
    aligned = cv2.warpAffine(current.rgb, matrix, (MOTION_SIZE, MOTION_SIZE))
    valid = cv2.warpAffine(np.ones((MOTION_SIZE, MOTION_SIZE), np.float32), matrix,
                           (MOTION_SIZE, MOTION_SIZE)) > .999
    valid[:2] = valid[-2:] = False
    valid[:, :2] = valid[:, -2:] = False
    residual = float(np.linalg.norm(previous.rgb - aligned, axis=2)[valid].mean())
    if residual > 18:
        return None
    return _Motion(np.tile([dx, dy], (len(_PROBES), 1)), current.time - previous.time)


def _affine(previous: _Frame, current: _Frame) -> _Motion | None:
    """Verify a bounded global warp with distributed tracks and RGB agreement.

    Full affine coordinates compensate for the non-square source being resized
    to a square descriptor. Forward/backward tracks and spatial support prevent
    a small moving object from explaining an unrelated whole-frame change.
    """
    a, b = previous.gray.astype(np.uint8), current.gray.astype(np.uint8)
    points = cv2.goodFeaturesToTrack(a, 100, .01, 4, blockSize=3)
    if points is None or len(points) < 12:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(15, 15), maxLevel=2)
    if moved is None:
        return None
    returned, back_status, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, winSize=(15, 15), maxLevel=2)
    if returned is None:
        return None
    good = ((status.ravel() == 1) & (back_status.ravel() == 1)
            & (np.linalg.norm(returned - points, axis=2).ravel() < .8))
    source, target = points.reshape(-1, 2)[good], moved.reshape(-1, 2)[good]
    if len(source) < 12 or len(source) < .6 * len(points):
        return None
    matrix, inliers = cv2.estimateAffine2D(source, target, method=cv2.RANSAC,
                                         ransacReprojThreshold=.75, maxIters=300)
    if matrix is None or not np.isfinite(matrix).all() or inliers.mean() < .8:
        return None
    supported = source[inliers.ravel().astype(bool)]
    if cv2.contourArea(cv2.convexHull(supported)) < .3 * MOTION_SIZE ** 2:
        return None
    singular = np.linalg.svd(matrix[:, :2], compute_uv=False)
    if np.linalg.det(matrix[:, :2]) <= 0 or singular.min() < .8 or singular.max() > 1.25:
        return None
    displacement = _PROBES @ matrix[:, :2].T + matrix[:, 2] - _PROBES
    if np.linalg.norm(displacement, axis=1).max() > .2 * MOTION_SIZE:
        return None
    inverse = cv2.invertAffineTransform(matrix)
    aligned = cv2.warpAffine(current.rgb, inverse, (MOTION_SIZE, MOTION_SIZE))
    valid = cv2.warpAffine(np.ones_like(current.gray), inverse, (MOTION_SIZE, MOTION_SIZE)) > .999
    valid[:2] = valid[-2:] = False
    valid[:, :2] = valid[:, -2:] = False
    if valid.mean() < .7:
        return None
    residual = float(np.linalg.norm(previous.rgb - aligned, axis=2)[valid].mean())
    if residual > 25:
        return None
    return _Motion(displacement, current.time - previous.time)


def _motion(previous: _Frame, current: _Frame) -> _Motion | None:
    return _affine(previous, current) or _translation(previous, current)


def _consistent(first: _Motion | None, second: _Motion | None) -> bool:
    if first is None or second is None:
        return False
    # A static neighbor does not explain an isolated crop/jump cut as continuous pan.
    first_size = float(np.linalg.norm(first.displacement, axis=1).mean())
    second_size = float(np.linalg.norm(second.displacement, axis=1).mean())
    if min(first_size, second_size) < .2:
        return False
    # Compare velocities over the shorter observed interval, preserving VFR timing.
    interval = min(first.elapsed, second.elapsed)
    a = first.displacement * interval / first.elapsed
    b = second.displacement * interval / second.elapsed
    difference = float(np.linalg.norm(a - b, axis=1).max())
    magnitude = max(float(np.linalg.norm(a, axis=1).max()), float(np.linalg.norm(b, axis=1).max()))
    return difference <= .5 + .3 * magnitude


@dataclass(frozen=True)
class _Pair:
    before: _Frame
    current: _Frame

    @cached_property
    def score(self) -> float:
        return scene_change_score(self.before.signature, self.current.signature)

    @cached_property
    def motion(self) -> _Motion | None:
        return _motion(self.before, self.current)

    @cached_property
    def tracks(self):
        return match_features(self.before.features, self.current.features,
                              self.current.time - self.before.time,
                              (self.before.detail, self.current.detail))

    @cached_property
    def light(self):
        return light_support(self.before.detail, self.current.detail)

    @cached_property
    def ink(self):
        return ink_flow(self.before, self.current)

    @cached_property
    def deformation(self):
        return deformation(self.before.rgb, self.current.rgb)


def _continuous_effect(first: _Pair, second: _Pair) -> bool:
    if first.light is not None and second.light is not None:
        if continuous_light(first.light, second.light):
            return True
    if first.deformation is None or second.deformation is None:
        return False
    return continuous_deformation(
        first.deformation, second.deformation,
        first.current.time - first.before.time, second.current.time - second.before.time)


def _gradual_change(first: _Pair | None, second: _Pair | None) -> bool:
    """Require matching spatial change directions, not just similar magnitudes."""
    if first is None or second is None:
        return False
    a = (first.current.signature - first.before.signature).ravel()
    b = (second.current.signature - second.before.signature).ravel()
    a_size, b_size = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if min(a_size, b_size) < .5 * max(a_size, b_size) or a_size * b_size == 0:
        return False
    return float(np.dot(a, b)) > .9 * a_size * b_size


def _flash_color(before: _Frame, current: _Frame, after: _Frame, threshold: float) -> bool:
    if current.contrast > max(8.0, .25 * min(before.contrast, after.contrast)):
        return False
    # A near-uniform extreme outside both neighboring color ranges is flash-like.
    low, high = np.minimum(before.color, after.color), np.maximum(before.color, after.color)
    outside = np.maximum(np.maximum(low - current.color, current.color - high), 0)
    return bool(np.linalg.norm(outside) > threshold)


class SceneBoundaryDetector:
    """Use adjacent frames for edits and up to three distinct poses to verify effects.

    For A -> flash -> A, publish no cut. For A -> flash -> B, publish one cut
    at the flash PTS (first observed change), not B's later PTS. Only provided
    frames are examined, so callers can enforce a strict half-open selection.
    """

    def __init__(self, threshold: float = SCENE_CUT_THRESHOLD, *, resize_pool: ThreadPoolExecutor | None = None):
        if not isfinite(threshold) or threshold < 0:
            raise ValueError('切镜阈值必须为非负有限值')
        self.threshold = threshold
        self._resize_pool = resize_pool
        self._latest: _Frame | None = None
        self._previous: _Pair | None = None
        self._pending: _Pair | None = None
        self._previous_region: tuple[int, int, int, int] | None = None
        self._pending_region: tuple[int, int, int, int] | None = None
        self._queued_cuts: set[float] = set()
        self._recent_frames: deque[_Frame] = deque(maxlen=8)
        self._matte_candidate: tuple[_Frame, tuple[int, int]] | None = None
        self._last_cut = float('-inf')
        self._skip_next_boundary = False
        self._finished = False
        self._pose: _Frame | None = None
        self._pose_change: _Pair | None = None
        self._pose_cut = False
        # PySceneDetect's local contrast ratio rejects sustained visual changes.
        # A one-frame window preserves adjacent two-frame edits without imposing
        # a minimum shot duration. Spatial and flash checks still verify cuts.
        # Keep the existing RGB threshold; an additional HSV threshold would
        # discard low-contrast grayscale cuts even when they are isolated.
        self._adaptive = AdaptiveDetector(min_scene_len=0, window_width=1, min_content_val=0)
        self._frame_index = -1
        self._adaptive_cut = False

    def push(self, time: float, image: np.ndarray) -> list[float]:
        if self._finished:
            raise ValueError('判定器已结束')
        frame = _describe(time, image, self._resize_pool)
        if self._latest is not None and time <= self._latest.time:
            raise ValueError('帧时间必须严格递增')
        self._frame_index += 1
        self._adaptive_cut = bool(self._adaptive.process_frame(
            self._frame_index, frame.rgb.astype(np.uint8)))
        following = _Pair(self._latest, frame) if self._latest is not None else None
        cuts = self._review_poses(self._decide(following))
        self._review_letterbox(frame, cuts)
        self._review_refocus(frame)
        region = None
        if following is not None and following.score <= self.threshold:
            region = local_insert_region(following.before, frame, self.threshold)
        if following is not None:
            cuts.extend(self._local_insert_cuts(following, region))
        # A short insert can reveal its exit before the ordinary detector has
        # reviewed that boundary. Keep it behind any older unresolved cut.
        through = self._pending.current.time if self._pending is not None else time
        published = self._publish_cuts(cuts, through=through)
        self._previous, self._pending = self._pending, following
        self._previous_region, self._pending_region = self._pending_region, region
        self._latest = frame
        return published

    def _review_refocus(self, current: _Frame) -> None:
        # A held cut can still be released if either subsequent picture diverges.
        # Inspect both and a prior picture beyond a possible two-frame insert.
        self._recent_frames.append(current)
        if not self._pose_cut or len(self._recent_frames) < 8:
            return
        first, second, prior, _, blurred, sharp, following, later = self._recent_frames
        if self._pose_change.current.time != sharp.time or later.time - first.time > .35 + 1e-9:
            return
        if (held_detail(sharp.detail, following.detail) and held_detail(sharp.detail, later.detail)
                and refocus(first.detail, second.detail, prior.detail, blurred.detail, sharp.detail)):
            self._pose_cut = False

    def _review_letterbox(self, current: _Frame, cuts: list[float]) -> None:
        # A shared center cannot verify newly uncovered pixels. Require those
        # pixels to survive two more observations on the wider side, including
        # the possible exit from a one- or two-picture insert.
        if self._matte_candidate is not None:
            candidate, aperture = self._matte_candidate
            if (current.time - candidate.time > _MAX_LOCAL_INSERT_SECONDS + 1e-9
                    or not same_matte_picture(candidate.detail, current.detail, aperture)):
                cuts.append(candidate.time)
            self._matte_candidate = None
        pair = self._pending
        if pair is not None and pair.current.time in cuts:
            aperture = opening_letterbox(pair.before.detail, pair.current.detail)
            if aperture is not None and same_matte_picture(pair.current.detail, current.detail, aperture):
                cuts.remove(pair.current.time)
                self._matte_candidate = pair.current, aperture

    def _local_insert_cuts(
        self, following: _Pair, exit_region: tuple[int, int, int, int] | None,
    ) -> list[float]:
        cuts = []
        # The pending pair begins a one-picture insert, or lies inside a
        # two-picture insert when the previous pair supplies the entry.
        for entry, entry_region in (
            (self._pending, self._pending_region),
            (self._previous, self._previous_region),
        ):
            if entry is None or following.current.time - entry.current.time > _MAX_LOCAL_INSERT_SECONDS + 1e-9:
                continue
            if entry_region is None and exit_region is None:
                continue
            if (entry.score <= self.threshold and following.score <= self.threshold
                    and not same_insert_location(entry_region, exit_region)):
                continue
            # A moving outline can return within one crop while its other edge
            # moves on. Verify both observed footprints before publishing either.
            boxes = dict.fromkeys(box for box in (entry_region, exit_region) if box is not None)
            if all(confirms_local_insert(entry.before, entry.current, following.before, following.current, box)
                   for box in boxes):
                if entry_region is not None:
                    cuts.append(entry.current.time)
                if exit_region is not None:
                    cuts.append(following.current.time)
        return cuts

    def _publish_cuts(self, cuts: list[float], *, through: float | None = None) -> list[float]:
        self._queued_cuts.update(cut for cut in cuts if cut > self._last_cut)
        if through is None:
            ready = sorted(self._queued_cuts)
        else:
            deferred = self._pose_change.current.time if self._pose_cut else float('inf')
            ready = sorted(cut for cut in self._queued_cuts if cut <= through and cut < deferred)
        self._queued_cuts.difference_update(ready)
        if ready:
            self._last_cut = ready[-1]
        return ready

    def _review_poses(self, cuts: list[float]) -> list[float]:
        """Confirm a proposed boundary against other observed poses in this range."""
        pair = self._pending
        if pair is None:
            return cuts
        before = self._pose or pair.before
        current = pair.current
        if before is not pair.before:
            pair = _Pair(before, current)
        previous = self._pose_change
        same_pose = (not cuts and pair.score <= 2
                     and cv2.norm(before.rgb, current.rgb, cv2.NORM_L1) <= 1.5 * before.rgb.size)
        elapsed = current.time - before.time
        # Held drawings and light effects can advance only every six source frames.
        # Keep globally rigid crop steps on the shorter window so repeated edits
        # cannot confirm one another as a slowly animated deformation.
        within_window = (elapsed <= .16 + 1e-9
                         or (elapsed <= .25 + 1e-9 and (same_pose or pair.motion is None)))
        if same_pose or not within_window:
            # A held drawing keeps its first PTS whether the stream repeats
            # pixels or represents the same hold as one long VFR picture.
            self._pose = before if same_pose else current
            if within_window:
                return []
            published = [previous.current.time] if self._pose_cut else []
            self._pose_change, self._pose_cut = None, False
            return published + cuts

        # A verified flash at a real edit already carries the first observable
        # boundary. It must retain its timestamp and must not confirm another pose.
        flash_cut = bool(cuts and self._skip_next_boundary)
        continuous = (previous is not None and (self._pose_cut or bool(cuts))
                      and not flash_cut and _continuous_effect(previous, pair))
        published = [previous.current.time] if self._pose_cut and not continuous else []
        self._pose, self._pose_change = current, pair
        self._pose_cut = False
        if cuts and not continuous:
            if not flash_cut and (pair.light is not None or pair.deformation is not None):
                self._pose_cut = True
            else:
                published.extend(cuts)
        return published

    def _decide(self, following: _Pair | None) -> list[float]:
        if self._skip_next_boundary:
            self._skip_next_boundary = False
            return []
        pair = self._pending
        if pair is None or pair.score <= self.threshold:
            return []
        before, current = pair.before, pair.current
        # A single decoded VFR picture can remain visible for an entire shot.
        if (following is not None and following.current.time - current.time <= _MAX_FLASH_SECONDS + 1e-9
                and following.score > self.threshold):
            after = following.current
            neighbor_score = scene_change_score(before.signature, after.signature)
            if _flash_color(before, current, after, self.threshold):
                self._skip_next_boundary = True
                if neighbor_score <= self.threshold or _motion(before, after) is not None:
                    return []
                return [current.time]
            if (neighbor_score <= self.threshold
                    and textured_light_flash(before.rgb, current.rgb, after.rgb)):
                self._skip_next_boundary = True
                return []

        if spatial_light_change(before.rgb, current.rgb):
            return []

        if (self._previous is not None and following is not None
                and uniform_exposure_ramp(self._previous.before, before, current, following.current)):
            return []

        # The first boundary and final boundary lack a full adaptive window.
        # Keep their existing evidence rules within the caller's actual range.
        if following is not None and self._frame_index >= 3 and not self._adaptive_cut:
            # Equal neighboring scores alone cannot distinguish a dissolve
            # from a one-frame montage. Require continuous spatial evidence.
            if (_gradual_change(self._previous, pair) or _gradual_change(pair, following)):
                return []

        # A low-score neighbor can confirm continuous motion. Estimate it only
        # when this candidate has a usable transform, then retain it for reuse.
        if pair.motion is not None:
            if self._previous is not None and _consistent(self._previous.motion, pair.motion):
                return []
            if following is not None and _consistent(pair.motion, following.motion):
                return []
        # Isolated temporal spikes already carry hard-cut evidence. Spend the
        # extra feature-matching work on sustained changes, where motion can
        # make the spatial detector repeatedly report cuts.
        if not self._adaptive_cut and pair.tracks is not None:
            if self._previous is not None and continuous_tracks(self._previous.tracks, pair.tracks):
                return []
            if following is not None and continuous_tracks(pair.tracks, following.tracks):
                return []
        if pair.ink is not None:
            if self._previous is not None and continuous_ink(self._previous.ink, pair.ink):
                return []
            if following is not None and continuous_ink(pair.ink, following.ink):
                return []
        return [current.time]

    def finish(self) -> list[float]:
        if self._finished:
            return []
        self._finished = True
        cuts = self._review_poses(self._decide(None))
        if self._pose_cut:
            cuts.append(self._pose_change.current.time)
        if self._matte_candidate is not None:
            cuts.append(self._matte_candidate[0].time)
        return self._publish_cuts(cuts)
