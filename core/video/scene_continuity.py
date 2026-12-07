"""Bounded local feature tracks for cuts unexplained by one global transform."""
from dataclasses import dataclass

import cv2
import numpy as np

FEATURE_SIZE = 256


def describe_features(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    # SIFT tolerates scale/rotation and keeps descriptors local to each layer.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = cv2.SIFT_create(
        nfeatures=300, contrastThreshold=.025).detectAndCompute(gray, None)
    points = np.array([point.pt for point in keypoints], np.float32).reshape(-1, 2)
    return points, descriptors


@dataclass(frozen=True)
class LocalTracks:
    source_ids: np.ndarray
    target_ids: np.ndarray
    source: np.ndarray
    target: np.ndarray
    elapsed: float


def _explains_change(source, target, before, after) -> bool:
    """Verify motion models on changed BGR pixels, including featureless areas."""
    before, after = [cv2.GaussianBlur(image, (3, 3), 0) for image in (before, after)]
    original = np.linalg.norm(before.astype(np.float32) - after, axis=2)
    changed = original > 25
    if not changed.any():
        return False
    error = original.copy()
    moving = np.linalg.norm(target - source, axis=1) > 1.5
    source, target = source[moving], target[moving]
    corners = np.float32([[0, 0], [255, 0], [255, 255], [0, 255]]).reshape(-1, 1, 2)
    # A small fixed number handles independent foreground/background layers.
    for _ in range(3):
        if len(source) < 8:
            break
        matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, 2.5, maxIters=400)
        if matrix is None or mask is None:
            break
        inliers = mask.ravel().astype(bool)
        supported = source[inliers]
        if len(supported) < 8 or cv2.contourArea(cv2.convexHull(supported)) < .03 * FEATURE_SIZE ** 2:
            break
        quad = cv2.perspectiveTransform(corners, matrix)
        area = cv2.contourArea(quad, oriented=True)
        if not np.isfinite(quad).all() or not .3 * FEATURE_SIZE ** 2 < area < 3 * FEATURE_SIZE ** 2:
            break
        warped = cv2.warpPerspective(before, matrix, (FEATURE_SIZE, FEATURE_SIZE))
        valid = cv2.warpPerspective(np.ones(before.shape[:2], np.uint8), matrix,
                                    (FEATURE_SIZE, FEATURE_SIZE)) > 0
        residual = np.linalg.norm(warped.astype(np.float32) - after, axis=2)
        error = np.minimum(error, np.where(valid, residual, original))
        source, target = source[~inliers], target[~inliers]
    # A large unexplained region can be a real subject replacement even if
    # motion compensation improves the rest of the frame substantially.
    unexplained = (changed & (error > 50) & (error > .75 * original)).astype(np.uint8)
    unexplained = cv2.morphologyEx(unexplained, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, _, components, _ = cv2.connectedComponentsWithStats(unexplained)
    areas = components[1:, cv2.CC_STAT_AREA]
    if areas[areas >= .01 * FEATURE_SIZE ** 2].sum() > .05 * FEATURE_SIZE ** 2:
        return False
    return float(error[changed].sum()) <= .6 * float(original[changed].sum())


def match_features(before, after, elapsed: float, images: tuple[np.ndarray, np.ndarray]) -> LocalTracks | None:
    source, a = before
    target, b = after
    if a is None or b is None or min(len(a), len(b)) < 16:
        return None
    matcher = cv2.BFMatcher()
    forward = {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(a, b, k=2)
               if m.distance < .65 * n.distance}
    # Only a forward destination can give a mutual match. Keep the original
    # target IDs so the next frame pair can follow the same feature.
    targets = sorted(set(forward.values()))
    if len(targets) < 16:
        return None
    reverse = {targets[m.queryIdx]: m.trainIdx for m, n in matcher.knnMatch(b[targets], a, k=2)
               if m.distance < .65 * n.distance}
    matches = [(i, j) for i, j in forward.items() if reverse.get(j) == i]
    if len(matches) < 16:
        return None
    source_ids, target_ids = np.array(matches).T
    p, q = source[source_ids], target[target_ids]
    # A tiny retained logo must not explain a whole-frame content replacement.
    if min(cv2.contourArea(cv2.convexHull(points)) for points in (p, q)) < .25 * FEATURE_SIZE ** 2:
        return None
    if not _explains_change(p, q, *images):
        return None
    return LocalTracks(source_ids, target_ids, p, q, elapsed)


def continuous_tracks(first: LocalTracks | None, second: LocalTracks | None) -> bool:
    if first is None or second is None:
        return False
    _, a_ids, b_ids = np.intersect1d(first.target_ids, second.source_ids, return_indices=True)
    if len(a_ids) < 12:
        return False
    interval = min(first.elapsed, second.elapsed)
    a = (first.target[a_ids] - first.source[a_ids]) * interval / first.elapsed
    b = (second.target[b_ids] - second.source[b_ids]) * interval / second.elapsed
    a_size, b_size = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    moving = np.minimum(a_size, b_size) > .8
    consistent = np.linalg.norm(a - b, axis=1) <= 1.0 + .65 * np.maximum(a_size, b_size)
    supported = first.target[a_ids][moving & consistent]
    if len(supported) < 8 or np.count_nonzero(moving & consistent) < .6 * np.count_nonzero(moving):
        return False
    return cv2.contourArea(cv2.convexHull(supported)) >= .03 * FEATURE_SIZE ** 2
