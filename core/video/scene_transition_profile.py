"""Bounded endpoint-image evidence for transitions outside the named models."""
import cv2
import numpy as np


def _linear(image):
    values = image / 255
    return np.where(values <= .04045, values / 12.92, ((values + .055) / 1.055) ** 2.4)


def _encoded(image):
    values = np.maximum(0, image)
    return 255 * np.where(values <= .0031308, 12.92 * values,
                          1.055 * values ** (1 / 2.4) - .055)


def _same_artwork(a, b):
    # A color/exposure adjustment of one fixed picture is not a two-scene edit.
    source = np.column_stack((a.reshape(-1, 3), np.ones(a.shape[0] * a.shape[1])))
    target = b.reshape(-1, 3)
    fitted = source @ np.linalg.lstsq(source, target, rcond=None)[0]
    return np.linalg.norm(target - fitted, axis=1).mean() <= 4


def _tiles(values):
    return values.reshape(4, 8, 4, 8).mean(axis=(1, 3))


def _fit(image, source, delta, power, linear, limits):
    values = _linear(image) if linear else image
    alpha = float(np.sum((values - source) * delta) / power)
    if not -.03 <= alpha <= 1.03:
        return None
    prediction = source + np.clip(alpha, 0, 1) * delta
    if linear:
        prediction = _encoded(prediction)
    residual = np.linalg.norm(image - prediction, axis=2)
    global_limit, regional_limit = limits
    if residual.mean() > global_limit or np.any(_tiles(residual) > regional_limit):
        return None
    return float(residual.mean()), float(np.clip(alpha, 0, 1))


def has_blended_transition(images: list[np.ndarray]) -> bool:
    """Confirm a multi-frame transition from endpoint-image evidence.

    Inputs are 32x32 decoded RGB/BGR float images including stable endpoints.
    Mild endpoint blur and sRGB linear-light mixing are alternate image models;
    Every picture must fit across the frame, with at least two substantial mixed
    observations and no large adjacent jump or reversal. Mixture weights remain
    internal evidence of continuity. Unknown episodes retain their original hard
    cuts in the caller.
    """
    if len(images) < 4:
        return False
    a, b = images[0], images[-1]
    distance = np.linalg.norm(b - a, axis=2)
    if distance.mean() < 25 or _same_artwork(a, b):
        return False
    limits = max(3.5, .055 * float(distance.mean())), np.maximum(7, .12 * _tiles(distance))
    models = []
    for sigma in (0, .4, .8, 1.2):
        left, right = ((cv2.GaussianBlur(picture, (0, 0), sigma) for picture in (a, b))
                       if sigma else (a, b))
        delta = right - left
        models.append((left, delta, float(np.square(delta).sum()), False))
    left, right = _linear(a), _linear(b)
    delta = right - left
    models.append((left, delta, float(np.square(delta).sum()), True))
    progress = []
    for image in images:
        fits = [fit for source, delta, power, linear in models if power > 1e-8
                if (fit := _fit(image, source, delta, power, linear, limits)) is not None]
        if not fits:
            return False
        progress.append(min(fits)[1])
    steps = np.diff(progress)
    middle = [value for value in progress if .15 <= value <= .85]
    if (np.min(steps, initial=0) < -.025 or np.max(steps, initial=0) > .4
            or len({round(value, 2) for value in middle}) < 2):
        return False
    return True
