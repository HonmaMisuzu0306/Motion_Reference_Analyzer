"""Verify short camera moves on both sides of a change of picture."""
import cv2
import numpy as np

_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 32, 1e-5)


def _gray(image):
    return cv2.cvtColor(image * (1 / 255), cv2.COLOR_BGR2GRAY)


def _fit(anchor, current, gray_anchor, seed, corners):
    h, w = anchor.shape[:2]
    try:
        score, matrix = cv2.findTransformECC(
            gray_anchor, _gray(current), seed.copy(), cv2.MOTION_HOMOGRAPHY, _CRITERIA, None, 3)
    except cv2.error:
        return None
    if score < .82 or not np.isfinite(matrix).all():
        return None
    mapped = cv2.perspectiveTransform(corners, matrix)
    area = cv2.contourArea(mapped, oriented=True)
    original_area = cv2.contourArea(corners, oriented=True)
    if not .45 * original_area < area < 6.5 * original_area:
        return None
    if not cv2.isContourConvex(mapped):
        return None
    aligned = cv2.warpPerspective(current, matrix, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), matrix, (w, h),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > .99
    if mask.mean() < .25 or np.abs(aligned[mask] - anchor[mask]).mean() > 16:
        return None
    return matrix, mapped


def _trace(images, corners):
    anchor = images[0]
    gray_anchor = _gray(anchor)
    if gray_anchor.std() < .045:
        return []
    h, w = anchor.shape[:2]
    seed = np.eye(3, dtype=np.float32)
    trace = [np.zeros((4, 2), np.float32)]
    for current in images[1:]:
        fitted = _fit(anchor, current, gray_anchor, seed, corners)
        if fitted is None:
            break
        seed, mapped = fitted
        trace.append((mapped[:, 0] - corners[:, 0]) / np.hypot(w, h))
    return np.asarray(trace)


def _corner_rms(vectors):
    return np.sqrt(np.square(vectors).sum(axis=2).mean(axis=1))


def _ramps_to_cut(trace):
    if len(trace) < 3:
        return False
    magnitudes = _corner_rms(trace)
    if magnitudes[-1] < .04 or np.count_nonzero(magnitudes >= .01) < 2 or np.min(np.diff(magnitudes)) < -.01:
        return False
    # A large jump to a held crop is an edit even if the crop can be aligned
    # with the preceding picture. Require motion on more than one step.
    steps = np.sort(_corner_rms(np.diff(trace, axis=0)))
    return steps[-1] <= 2.75 * steps[-2] + .012


def _shape_changes(trace):
    return np.max(_corner_rms(trace - trace.mean(axis=1, keepdims=True))) >= .02


def _whip_join(outgoing, incoming):
    """A translation-only joint needs an accelerating sweep through the cut."""
    before, after = [np.diff(trace.mean(axis=1), axis=0) for trace in (outgoing, incoming)]
    for steps in (before, after):
        speeds = np.linalg.norm(steps, axis=1)
        if speeds[-1] < 1.5 * np.median(speeds[:-1]) + .006:
            return False
    a, b = before[-1], -after[-1]
    return np.dot(a, b) >= .8 * np.linalg.norm(a) * np.linalg.norm(b)


def camera_transition(images) -> bool:
    """Find two disjoint trajectories with a change of picture between them."""
    if len(images) < 6:
        return False
    h, w = images[0].shape[:2]
    corners = np.float32([[[0, 0]], [[w - 1, 0]], [[w - 1, h - 1]], [[0, h - 1]]])
    outgoing = _trace(images, corners)
    if not _ramps_to_cut(outgoing) or len(outgoing) >= len(images) - 2:
        return False
    incoming = _trace(images[::-1], corners)
    if not _ramps_to_cut(incoming) or len(outgoing) + len(incoming) != len(images):
        return False
    return bool(_shape_changes(outgoing) or _shape_changes(incoming) or _whip_join(outgoing, incoming))
