"""Verify a return from a blurred moving picture to its previously visible sharp artwork."""
import cv2
import numpy as np


def _agrees_along_lines(target, views):
    # A tall or wide insert can disappear in square area averages. Preserve the
    # signed line color in both axes at the detector's full detail resolution.
    for kernel in ((1, 19), (19, 1)):
        line = cv2.blur(target, kernel)
        errors = [cv2.absdiff(line, cv2.blur(view, kernel)).max(axis=2) for view in views]
        if np.minimum.reduce(errors).max() > 54:
            return False
    return True


def held_detail(reference: np.ndarray, other: np.ndarray) -> bool:
    error = cv2.absdiff(reference, other).max(axis=2).astype(np.float32)
    return error.mean() <= 3 and cv2.blur(error, (9, 9)).max() <= 31 and _agrees_along_lines(reference, [other])


def _registered(source, target):
    def layout(image):
        small = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (0, 0), 2)
    try:
        correlation, warp = cv2.findTransformECC(
            layout(source), layout(target), np.eye(2, 3, dtype=np.float32), cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 45, .001), None, 3)
    except cv2.error:
        return None
    if correlation < .97 or np.max(np.abs(warp[:, 2])) > 12.8:
        return None
    size = (source.shape[1], source.shape[0])
    warp[:, 2] *= source.shape[0] / 128
    return cv2.warpAffine(source, warp, size, borderMode=cv2.BORDER_REPLICATE)


def _fixed_picture_changed(poses, target):
    high = np.maximum.reduce(poses)
    low = np.minimum.reduce(poses)
    fixed = (high - low).max(axis=2) < 16
    difference = np.minimum.reduce([cv2.absdiff(pose, target).max(axis=2) for pose in poses])
    kernel = np.ones((3, 3), np.uint8)
    features = np.minimum.reduce([cv2.morphologyEx(pose, cv2.MORPH_GRADIENT, kernel).max(axis=2) for pose in poses])
    changed = (fixed & (difference > 28) & (features >= 14)).astype(np.float32)
    return any(cv2.blur(changed, size).max() > .30 for size in ((9, 9), (1, 19), (19, 1)))


def refocus(first, second, prior, blurred, sharp) -> bool:
    def thumbnail(im):
        return cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA)
    detail = [cv2.Laplacian(cv2.cvtColor(thumbnail(im), cv2.COLOR_BGR2GRAY), cv2.CV_32F).std()
              for im in (prior, blurred, sharp)]
    if min(detail[:2]) < 8 or detail[2] < 1.5 * max(detail[:2]):
        return False

    earlier = [_registered(pose, sharp) for pose in (first, second, blurred)]
    if any(view is None for view in earlier):
        return False
    if _fixed_picture_changed([first, second, prior, blurred], sharp):
        return False
    if not _agrees_along_lines(sharp, [first, second, blurred, *earlier]):
        return False
    # The registered sharp poses mark areas where the recovered artwork is known.
    a, b = (thumbnail(im) for im in earlier[:2])
    target = thumbnail(sharp)
    agreed = cv2.absdiff(a, b).max(axis=2) < 18
    conflict = (agreed & (cv2.absdiff(a, target).max(axis=2) > 35)
                & (cv2.absdiff(b, target).max(axis=2) > 35)).astype(np.float32)
    if agreed.mean() < .55 or conflict.mean() > .009 or cv2.blur(conflict, (9, 9)).max() > .18:
        return False

    views = []
    for sample in (prior, *(cv2.GaussianBlur(sharp, (0, 0), w) for w in (.8, 1.6, 2.4))):
        aligned = _registered(sample, blurred)
        if aligned is None:
            return False
        views.extend((sample, aligned))
    if not _agrees_along_lines(blurred, views):
        return False
    target = thumbnail(blurred)
    errors = [cv2.blur(cv2.absdiff(thumbnail(view), target).max(axis=2).astype(np.float32), (3, 3))
              for view in views]
    residual = np.minimum.reduce(errors)
    return residual.mean() <= 6 and cv2.blur(residual, (5, 5)).max() <= 27

