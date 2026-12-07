"""Small, bounded image comparisons for deforming artwork and changing light."""
from dataclasses import dataclass

import cv2
import numpy as np

FLOW_SIZE = 64
_GRID = np.dstack(np.meshgrid(np.arange(FLOW_SIZE, dtype=np.float32),
                              np.arange(FLOW_SIZE, dtype=np.float32)))
_KERNEL = np.ones((3, 3), np.uint8)


def _length(vectors):
    return np.sqrt(np.einsum('ijk,ijk->ij', vectors, vectors))


@dataclass(frozen=True)
class Lighting:
    support: np.ndarray
    edge_change: np.ndarray
    strongest_edges: float
    brightness_change: float


def light_support(before, after):
    """Find texture surviving a spatially varying exposure, including in changed areas."""
    a, b = [cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
            for image in (before, after)]
    gray_a, gray_b = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (a, b)]
    difference = b - a
    original = _length(difference)
    changed = original > 22
    if changed.mean() < .04:
        return None
    field = cv2.GaussianBlur(gray_b - gray_a, (0, 0), 2)
    residual = _length(difference - field[:, :, None])
    if residual[changed].sum() > .45 * original[changed].sum():
        return None
    # Distributed chromatic changes and large new contours cannot be explained by light.
    unaccounted = changed & (residual > 30) & (residual > .60 * original)
    if unaccounted.mean() > .12:
        return None
    edges_a, edges_b = [gray - cv2.GaussianBlur(gray, (0, 0), 1.1) for gray in (gray_a, gray_b)]
    power_a, power_b, product = [cv2.GaussianBlur(value, (0, 0), 2)
                                 for value in (edges_a ** 2, edges_b ** 2, edges_a * edges_b)]
    texture = np.minimum(power_a, power_b) > 8
    correlation = product / np.sqrt(np.maximum(1, power_a * power_b))
    # Replacing a dark subject with a bright one can have a smooth interior
    # difference, but reverses the polarity of its enclosing contour.
    if np.mean(texture & changed & (correlation < -.5)) > .025:
        return None
    support = texture & (correlation > .6)
    if support.mean() < .10 or (support & changed).mean() < .015:
        return None
    edge_change = edges_b - edges_a
    magnitude = np.abs(edge_change).ravel()
    tail = max(1, magnitude.size // 100)
    return Lighting(support, edge_change, float(np.partition(magnitude, -tail)[-tail:].mean()),
                    float(np.abs(field).mean()))


def continuous_light(first: Lighting, second: Lighting) -> bool:
    if np.mean(first.support & second.support) < .05:
        return False
    # A retained border can survive the cut to a title card. A newly filled
    # silhouette can also retain its original edges. Check the changes in the
    # light and in the strongest contours against another observed change.
    for a, b in [(first.brightness_change, second.brightness_change),
                 (first.strongest_edges, second.strongest_edges)]:
        if max(a, b) > 3 * min(a, b) + 3:
            return False
    # An inserted pose can produce equally strong, opposite changes on the
    # same contour as it appears and disappears against the moving light.
    a, b = first.edge_change, second.edge_change
    return float(np.vdot(a, b)) >= -.65 * np.linalg.norm(a) * np.linalg.norm(b)


@dataclass(frozen=True)
class Deformation:
    forward: np.ndarray
    backward: np.ndarray
    source_support: np.ndarray
    target_support: np.ndarray


def _support(source, target, original, changed, flow, reverse):
    destination = _GRID + flow
    aligned = cv2.remap(target, destination, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    residual = _length(source - aligned)
    returned = cv2.remap(reverse, destination, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside = ((destination >= 0) & (destination < FLOW_SIZE - 1)).all(axis=2)
    speed = _length(flow)
    verified = inside & (_length(flow + returned) < 1.0 + .22 * speed)
    error = np.where(verified, np.minimum(residual, original), original)
    if error[changed].sum() > .60 * original[changed].sum():
        return None
    # At an occluding limb, thin newly exposed contours are normal. An
    # unexplained region with a substantial interior is evidence of a new subject.
    unexplained = changed & (residual > 38) & (residual > .70 * original)
    if unexplained.mean() > .12 or cv2.erode(unexplained.astype(np.uint8), _KERNEL).mean() > .04:
        return None
    return changed & verified & (residual < .65 * original) & (speed > .35)


def deformation_flows(before, after):
    """Estimate forward and backward displacement on the shared RGB motion grid."""
    # The estimator holds scratch buffers. Keep it local to this comparison
    # since independent videos and selections may run concurrently.
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    estimator.setFinestScale(0)
    estimator.setGradientDescentIterations(12)
    estimator.setVariationalRefinementIterations(1)
    gray_a, gray_b = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.uint8)
                      for image in (before, after)]
    return estimator.calc(gray_a, gray_b, None), estimator.calc(gray_b, gray_a, None)


def deformation(before, after):
    """Validate both directions of a nonrigid motion field against the original colors."""
    a, b = [cv2.GaussianBlur(rgb, (3, 3), .7) for rgb in (before, after)]
    original = _length(b - a)
    changed = original > 22
    if changed.mean() < .03:
        return None
    forward, backward = deformation_flows(before, after)
    first = _support(a, b, original, changed, forward, backward)
    if first is None:
        return None
    second = _support(b, a, original, changed, backward, forward)
    if second is None:
        return None
    return Deformation(forward, backward, first, second)


def continuous_deformation(first, second, first_elapsed, second_elapsed):
    # Both fields are sampled on the common middle pose, with opposite signs.
    common = first.target_support & second.source_support
    if common.mean() < .025:
        return False
    interval = min(first_elapsed, second_elapsed)
    incoming, outgoing = -first.backward[common], second.forward[common]
    a = incoming * (interval / first_elapsed)
    b = outgoing * (interval / second_elapsed)
    magnitude = np.maximum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
    agreement = np.linalg.norm(a - b, axis=1) <= .6 + .55 * magnitude
    if max(first_elapsed, second_elapsed) >= 1.5 * interval:
        # When successive poses have different durations, a drawn step can
        # ease into a hold. Require both displacements to keep the same direction.
        x, y = np.linalg.norm(incoming, axis=1), np.linalg.norm(outgoing, axis=1)
        aligned = np.einsum('ij,ij->i', incoming, outgoing) >= .9 * x * y
        agreement |= aligned & (np.minimum(x, y) >= .25 * np.maximum(x, y))
    return bool(agreement.mean() >= .60)
