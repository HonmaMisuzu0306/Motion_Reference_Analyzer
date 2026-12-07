"""Pixel evidence for Screen/additive light overlays on small decoded BGR images."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class _Light:
    mode: str
    field: np.ndarray
    strength: float


def _distance(a, b):
    return float(np.linalg.norm(a - b, axis=2).mean())


def _render(reference, field, mode):
    if mode == 'screen':
        return reference + (255 - reference) * field
    return np.minimum(255, reference + field)


def _fit(reference, image):
    difference = image - reference
    change = _distance(reference, image)
    negative = np.maximum(-difference - 5, 0)
    if float(np.linalg.norm(negative, axis=2).mean()) > max(2, .08 * change):
        return None
    strength = float(np.maximum(difference, 0).mean() / 255)
    screen = np.clip(difference / np.maximum(15, 255 - reference), 0, 1)
    screen = cv2.GaussianBlur(screen, (0, 0), .9)
    # Unsaturated samples recover an additive field without treating the
    # endpoint's clipped highlights as darker portions of the light material.
    valid = (image < 249).astype(np.float32)
    weights = cv2.GaussianBlur(valid, (0, 0), .9)
    additive = cv2.GaussianBlur(difference * valid, (0, 0), .9) / np.maximum(.001, weights)
    additive = np.where(weights > .01, additive, 255)
    additive = np.clip(additive, 0, 255)
    candidates = [(mode, field, _distance(image, _render(reference, field, mode)))
                  for mode, field in [('screen', screen), ('additive', additive)]]
    mode, field, error = min(candidates, key=lambda candidate: candidate[2])
    if error > max(4, .12 * change):
        return None
    return _Light(mode, field, strength)


def textured_light_flash(before, flash, after):
    """A bright excursion must retain artwork from both neighboring pictures."""
    flash_gray = cv2.cvtColor(flash, cv2.COLOR_BGR2GRAY)
    flash_edges = flash_gray - cv2.GaussianBlur(flash_gray, (0, 0), 1.1)
    for neighbor in (before, after):
        fit = _fit(neighbor, flash)
        if fit is None or fit.strength < .08:
            return False
        # Compare lit pixels with recoverable texture. Static bars and clipped
        # highlights alone cannot prove that this is an overlay on the same art.
        gray = cv2.cvtColor(neighbor, cv2.COLOR_BGR2GRAY)
        visible = (flash_gray - gray > 20) & (flash.max(axis=2) < 249)
        if visible.mean() < .05:
            return False
        edges = (gray - cv2.GaussianBlur(gray, (0, 0), 1.1)) * visible
        lit_edges = flash_edges * visible
        if np.vdot(edges, lit_edges) <= .65 * np.linalg.norm(edges) * np.linalg.norm(lit_edges):
            return False
        # Agreement over the whole image can hide an inserted subject on a
        # retained background. Also check neighborhoods with usable texture.
        neighborhood = (17, 17)
        coverage = cv2.blur(visible.astype(np.float32), neighborhood)
        reference_power = cv2.blur(edges ** 2, neighborhood)
        lit_power = cv2.blur(lit_edges ** 2, neighborhood)
        correlation = cv2.blur(edges * lit_edges, neighborhood)
        uncovered = ((coverage >= .18) & (reference_power > 12 * coverage)
                     & (correlation <= .30 * np.sqrt(reference_power * lit_power)))
        if uncovered.mean() > .01:
            return False
    return True


def _same_artwork(a, b):
    centered = a - a.mean()
    power = float(np.square(centered).sum())
    if power < 1:
        return False
    gain = float(np.sum(centered * (b - b.mean())) / power)
    return gain > 0 and _distance(b, gain * centered + b.mean()) < 4


def _obscures(fit, a, b):
    original = _distance(a, b)
    remaining = _distance(_render(a, fit.field, fit.mode), _render(b, fit.field, fit.mode))
    return remaining <= .40 * original


def _visible_light_levels(reference, images, fits):
    """Require two separated exposure levels that still carry endpoint texture."""
    gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    edges = gray - cv2.GaussianBlur(gray, (0, 0), 1)
    levels = []
    for image, fit in zip(images, fits):
        if fit.strength <= .015:
            continue
        lit = (np.abs(image - reference).max(axis=2) > 12) & (image.min(axis=2) < 242)
        if np.count_nonzero(lit) < .02 * lit.size:
            continue
        observed = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        texture = (observed - cv2.GaussianBlur(observed, (0, 0), 1))[lit]
        original = edges[lit]
        if min(float(np.mean(texture ** 2)), float(np.mean(original ** 2))) < 1:
            continue
        if np.dot(original, texture) > .5 * np.linalg.norm(original) * np.linalg.norm(texture):
            levels.append(fit.strength)
    # Two nearly identical poses can straddle a rounding boundary.
    return bool(levels and max(levels) - min(levels) >= .01)


def light_transition(images):
    """Confirm a supported transition without decoding again or naming its effect.

    Both sides need at least two distinct intermediate light levels explained
    by smooth positive fields over their own endpoint texture. Near the peak,
    the same field must obscure most of the actual endpoint replacement.
    """
    if len(images) < 7:
        return False
    images = [np.asarray(image, np.float32) for image in images]
    a, b = images[0], images[-1]
    if _distance(a, b) < 10 or _same_artwork(a, b):
        return False
    before = [_fit(a, image) for image in images]
    after = [_fit(b, image) for image in images]
    for pivot in range(3, len(images) - 3):
        if any(fit is None for fit in before[:pivot + 1] + after[pivot:]):
            continue
        if not (_obscures(before[pivot], a, b) or _obscures(after[pivot], a, b)):
            continue
        rising = [fit.strength for fit in before[:pivot]]
        falling = [fit.strength for fit in after[pivot + 1:]]
        peak = max(before[pivot].strength, after[pivot].strength)
        if peak < .08 or peak + .01 < max(rising + falling):
            continue
        if np.min(np.diff(rising), initial=0) < -.01 or np.max(np.diff(falling), initial=0) > .01:
            continue
        if (not _visible_light_levels(a, images[:pivot], before[:pivot])
                or not _visible_light_levels(b, images[pivot + 1:], after[pivot + 1:])):
            continue
        return True
    return False

def spatial_light_change(before, after):
    """Verify strongly textured artwork under a changing, nonuniform light field."""
    a, b = sorted((before, after), key=lambda image: float(image.mean()))
    # Transparent screen light in the active picture can bleed into a partly
    # sampled boundary row. Exclude only the common, demonstrably black bars.
    active = np.flatnonzero(np.mean(np.maximum(a, b).max(axis=2) > 12, axis=1) > .2)
    if not active.size:
        return False
    top, bottom = int(active[0]), int(active[-1]) + 1
    if top >= 3 and np.max(np.abs(a[:top] - b[:top])) <= 12:
        a, b = a[top:], b[top:]
        bottom -= top
    if a.shape[0] - bottom >= 3 and np.max(np.abs(a[bottom:] - b[bottom:])) <= 12:
        a, b = a[:bottom], b[:bottom]
    if a.size < before.size // 2:
        return False
    # Widespread clipping over an already bright surface erases color
    # differences that could have identified a separate, brief picture.
    clipped_highlights = (a.min(axis=2) >= 184) & (b.max(axis=2) >= 248)
    if clipped_highlights.mean() >= .25:
        return False
    fit = _fit(a, b)
    if fit is None or fit.strength < .08:
        return False
    # A uniform bright picture can be an intentional short insert. Require a
    # low-frequency spatial field with distinct high and low exposure regions.
    field = fit.field if fit.mode == 'screen' else fit.field / 255
    if np.ptp(cv2.blur(field.mean(axis=2), (13, 13))) < .25:
        return False
    error = np.linalg.norm(b - _render(a, fit.field, fit.mode), axis=2)
    # A single unexplained textured patch can be an inserted subject, even
    # when nearly all of the background still follows the light model.
    if float(cv2.blur(error, (5, 5)).max()) > 12:
        return False
    visible = (np.linalg.norm(b - a, axis=2) > 25) & (b.min(axis=2) < 230)
    if visible.mean() < .15:
        return False
    edges = []
    for image in (a, b):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges.append((gray - cv2.GaussianBlur(gray, (0, 0), 1.1))[visible])
    x, y = edges
    if min(float(np.mean(x ** 2)), float(np.mean(y ** 2))) < 7:
        return False
    return bool(np.dot(x, y) > .85 * np.linalg.norm(x) * np.linalg.norm(y))


def uniform_exposure_ramp(previous, before, current, following):
    """Confirm a global exposure step inside a continuing rise or fall."""
    if following.time - previous.time > .30 + 1e-9:
        return False
    levels = [float(f.signature.mean()) for f in (previous, before, current, following)]
    left, step, right = (b - a for a, b in zip(levels, levels[1:]))
    if abs(step) < 10 or not (.4 <= left / step <= 2.5 and .4 <= right / step <= 2.5):
        return False

    p, a, b, n = (frame.detail.astype(np.float32) for frame in (previous, before, current, following))
    # Fit the active picture, then verify the complete frame, including any
    # letterbox, watermark, clipped highlight or small foreground insert.
    margin = len(a) // 6
    source, target = a[margin:-margin], b[margin:-margin]
    mean_a, mean_b = source.mean(), target.mean()
    centered = source - mean_a
    variance = np.mean(centered ** 2)
    if variance < 18 ** 2:
        return False
    gain = np.mean(centered * (target - mean_b)) / variance
    if not .65 <= gain <= 1.55:
        return False
    expected = mean_b + gain * (a - mean_a)
    model_error = np.abs(b - expected).max(axis=2) / min(gain, 1)
    if model_error.mean() > 3:
        return False
    # A fixed overlay can attenuate exposure. Accept unexplained pixels only
    # when the two neighboring steps independently predict their color change.
    change = b - a
    left_error = np.abs(change - (a - p) * (step / left)).max(axis=2)
    right_error = np.abs(change - (n - b) * (step / right)).max(axis=2)
    error = np.minimum(model_error, np.maximum(left_error, right_error))
    if error.mean() > 2 or error.max() > 24:
        return False
    # A thin, low-contrast drawing can be visible over a flat color even
    # though its contribution to a square neighborhood is tiny.
    kernel = np.ones((5, 5), np.uint8)
    ranges = [cv2.morphologyEx(frame.detail, cv2.MORPH_GRADIENT, kernel).max(axis=2)
              for frame in (before, current)]
    if np.any((np.minimum(*ranges) <= 4) & (error > 11)):
        return False
    _, _, components, _ = cv2.connectedComponentsWithStats((error > 11).astype(np.uint8))
    return not np.any(components[1:, cv2.CC_STAT_AREA] >= 9)
