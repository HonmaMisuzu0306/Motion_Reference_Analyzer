"""Three-pose evidence for a moving dark brush over a visible drawing."""
from dataclasses import dataclass

import cv2
import numpy as np

from video.scene_effects import FLOW_SIZE, deformation_flows

_GRID = np.dstack(np.meshgrid(np.arange(FLOW_SIZE, dtype=np.float32), np.arange(FLOW_SIZE, dtype=np.float32)))
_KERNEL = np.ones((3, 3), np.uint8)


@dataclass
class InkFlow:
    elapsed: float
    forward: np.ndarray
    backward: np.ndarray
    source: np.ndarray
    target: np.ndarray
    before_dark: np.ndarray
    after_dark: np.ndarray


def _visible_tracks(source, target, flow, reverse, changed):
    destination = _GRID + flow
    aligned = cv2.remap(target, destination, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    back = cv2.remap(reverse, destination, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    seen = ((destination >= 0) & (destination < FLOW_SIZE - 1)).all(axis=2)
    consistent = np.linalg.norm(flow + back, axis=2) < 1
    visible = source.max(axis=2) > 65
    retained = seen & consistent & visible & (cv2.absdiff(source, aligned).max(axis=2) < 14)
    structure = cv2.morphologyEx(source, cv2.MORPH_GRADIENT, _KERNEL).max(axis=2) > 36
    tracks = retained & structure & (np.linalg.norm(flow, axis=2) > .6)
    tiles = cv2.resize(tracks.astype(np.float32), (4, 4), interpolation=cv2.INTER_AREA)
    if (tiles > .03).sum() < 3 or np.mean(changed & tracks) < .01:
        return None
    unexplained = changed & ~retained & (np.minimum(source.max(axis=2), target.max(axis=2)) > 50)
    if unexplained.mean() > .10 or cv2.erode(unexplained.astype(np.uint8), _KERNEL).mean() > .004:
        return None
    return tracks


def ink_flow(first, second):
    if second.time - first.time > .1 + 1e-9:
        return None
    a, b = first.rgb, second.rgb
    source_level, target_level = (image.max(axis=2) for image in (a, b))
    dark_a, dark_b = source_level < 33, target_level < 33
    # Both pictures must show a dark foreground covering and revealing bright art.
    if (min(dark_a.mean(), dark_b.mean()) < .35
            or min(np.mean(dark_a & (target_level > 78)), np.mean(dark_b & (source_level > 78))) < .05):
        return None
    a, b = a.astype(np.uint8), b.astype(np.uint8)
    forward, backward = deformation_flows(a, b)
    changed = cv2.absdiff(a, b).max(axis=2) > 42
    source = _visible_tracks(a, b, forward, backward, changed)
    if source is None:
        return None
    target = _visible_tracks(b, a, backward, forward, changed)
    if target is not None:
        return InkFlow(second.time - first.time, forward, backward, source, target, dark_a, dark_b)
    return None


def continuous_ink(first, second):
    if first is None or second is None:
        return False
    common = first.target & second.source
    if common.sum() < 12:
        return False
    # A brief insert can change and restore the entire silhouette at once.
    gap = np.mean(first.before_dark != second.after_dark)
    if gap < .65 * min(np.mean(first.before_dark != first.after_dark),
                       np.mean(second.before_dark != second.after_dark)):
        return False
    interval = min(first.elapsed, second.elapsed)
    if max(first.elapsed, second.elapsed) > 1.5 * interval:
        return False
    a = first.backward[common] * (interval / first.elapsed)
    b = second.forward[common] * (interval / second.elapsed)
    speed = np.maximum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
    agreement = np.linalg.norm(a + b, axis=1) < 1 + .6 * speed
    if agreement.mean() < .6 or agreement.sum() < 8:
        return False
    points = np.column_stack(np.nonzero(common))[agreement].astype(np.float32)
    return cv2.contourArea(cv2.convexHull(points)) >= .04 * common.size
