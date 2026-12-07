"""Evidence for a one- or two-picture substitution within a mostly still composition."""
import cv2
import numpy as np

from video.scene_effects import FLOW_SIZE

_CLOSE = np.ones((3, 3), np.uint8)


def _stable_panel_edge(before, after, edge, span):
    """Find a shared straight vertical edge in a narrow band."""
    if not 0 < edge < before.shape[1]:
        return False
    top, bottom = span
    trim = round(.10 * (bottom - top))
    left, right = max(1, edge - 4), min(before.shape[1] - 1, edge + 5)
    # Ignore corners and compare signed two-pixel differences on either side
    # of each possible edge. A one-pixel shift allows slight camera motion.
    gradients = []
    for image in (before, after):
        band = image[top + trim:bottom - trim, left - 1:right + 1].astype(np.int16)
        gradients.append(band[:, 2:] - band[:, :-2])
    first, second = gradients
    width = first.shape[1]
    for shift in (0, -1, 1):
        start, end = max(0, -shift), min(width, width - shift)
        if start >= end:
            continue
        a, b = first[:, start:end], second[:, start + shift:end + shift]
        shared = np.any(((a > 25) & (b > 25)) | ((a < -25) & (b < -25)), axis=2)
        if (shared.mean(axis=0) >= .80).any():
            return True
    return False


def _stable_panel_border(before, after, box):
    x, y, right, bottom = box
    return (
        _stable_panel_edge(before, after, x, (y, bottom))
        and _stable_panel_edge(before, after, right, (y, bottom))
        and _stable_panel_edge(before.swapaxes(0, 1), after.swapaxes(0, 1), y, (x, right))
        and _stable_panel_edge(before.swapaxes(0, 1), after.swapaxes(0, 1), bottom, (x, right))
    )


def _stable_shaped_rim(before, after, changed, x, y):
    """Look just outside the changing surface for a persistent enclosing stroke."""
    contours, _ = cv2.findContours(changed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    # Color matches inside the old and new drawings can leave gaps in the
    # apparent edge. Only credit the convex envelope where a real rim exists.
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    filled = np.zeros_like(changed)
    cv2.fillConvexPoly(filled, hull, 1)
    outline = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0][:, 0, :]
    tangent = np.roll(outline, -3, axis=0) - np.roll(outline, 3, axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1)
    points = outline[:, None, :] + (x, y) + np.arange(-1, 8)[None, :, None] * normal[:, None, :]
    xs, ys = np.rint(points).astype(np.int32).transpose(2, 0, 1)
    xs = np.clip(xs, 0, before.shape[1] - 1)
    ys = np.clip(ys, 0, before.shape[0] - 1)
    a, b = (image[ys, xs].astype(np.int16) for image in (before, after))
    # Both ends of the gradient must retain their color. An edge first
    # introduced by an opaque object cannot establish a pre-existing frame.
    quiet = np.abs(a - b).max(axis=2) < 20
    g, h = (band[:, 2:] - band[:, :-2] for band in (a, b))
    shared = np.any(((g > 22) & (h > 22)) | ((g < -22) & (h < -22)), axis=2)
    return np.mean(np.any(shared & quiet[:, 2:] & quiet[:, :-2], axis=1)) >= .82


def local_insert_region(before, current, threshold):
    """Locate a compact area of strong change with a quiet surrounding image."""
    strong = max(25., threshold)
    delta = cv2.absdiff(before.detail, current.detail)
    if delta.max() <= strong:
        return None
    if np.mean(np.max(np.abs(before.signature - current.signature), axis=2) > strong) > .19:
        return None

    # Average the magnitude after taking pixel differences. Two pictures with
    # the same average color can have entirely different marks inside the panel.
    channels = cv2.split(cv2.resize(delta, (FLOW_SIZE, FLOW_SIZE), interpolation=cv2.INTER_AREA))
    energy = cv2.max(cv2.max(channels[0], channels[1]), channels[2])
    floor = max(7., float(np.median(energy)))
    changed = (energy > max(.46 * strong, 3 * floor - 8)).astype(np.uint8)
    if cv2.countNonZero(changed) == 0:
        return None
    mask = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, _CLOSE)
    _, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) < 2:
        return None
    label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x, y, w, h, area = map(int, stats[label])
    if (min(w, h) < 5 or not .012 * mask.size <= area <= .16 * mask.size
            or area < .52 * w * h or changed[y:y + h, x:x + w].mean() < .40
            or np.max(energy[y:y + h, x:x + w]) <= strong):
        return None
    # Small camera drift and codec noise produce weak differences everywhere.
    # Compare excess energy so subpixel motion cannot drown out a real edit.
    excess = np.maximum(energy.astype(np.float32) - floor, 0)
    outside = excess.copy()
    outside[max(0, y - 1):y + h + 1, max(0, x - 1):x + w + 1] = 0
    if outside.sum() > .24 * excess.sum() or np.count_nonzero(outside > 18) > .006 * mask.size:
        return None
    # Sample inside the outline so antialiasing at its edge does not stand in
    # for surviving texture. Return the crop in detail-image coordinates.
    scale = before.detail.shape[0] // FLOW_SIZE
    large_box = w * h > .16 * mask.size
    if area < .85 * w * h or large_box:
        # An irregular solid silhouette can cover and uncover the old art.
        # Require structure inside both changed surfaces for a shaped inset.
        ys, xs = slice(y * scale, (y + h) * scale), slice(x * scale, (x + w) * scale)
        support = (components[y:y + h, x:x + w] == label).astype(np.uint8)
        support = cv2.resize(support, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        active = (delta[ys, xs].max(axis=2) > strong).astype(np.uint8) & support
        core = cv2.erode(active, _CLOSE, iterations=2).astype(bool)
        if not core.any():
            return None
        texture_shares = []
        for image in (before.detail[ys, xs], current.detail[ys, xs]):
            texture = cv2.morphologyEx(image, cv2.MORPH_GRADIENT, _CLOSE).max(axis=2)
            texture_shares.append(np.mean(texture[core] > 28))
        box = (xs.start, ys.start, xs.stop, ys.stop)
        if large_box or (min(texture_shares) < .12 and not _stable_panel_border(before.detail, current.detail, box)):
            # A colored lamp changing between two flat fills has the same rim.
            if max(texture_shares) < .01:
                return None
            boundary = (delta[ys, xs].max(axis=2) > .46 * strong).astype(np.uint8) & support
            boundary = cv2.morphologyEx(boundary, cv2.MORPH_CLOSE, _CLOSE, iterations=2)
            if not _stable_shaped_rim(before.detail, current.detail, boundary, xs.start, ys.start):
                return None
    return ((x + 1) * scale, (y + 1) * scale, (x + w - 1) * scale, (y + h - 1) * scale)


def _retained_art(a, b):
    # Tint, exposure and inversion can preserve the spatial pattern even when
    # the per-pixel color difference is large.
    ac, bc = (image - image.mean(axis=(0, 1)) for image in (a, b))
    pa, pb = ((image * image).sum(axis=(0, 1)) for image in (ac, bc))
    weight = np.minimum(pa, pb)
    if weight.sum() < a.shape[0] * a.shape[1] * 12 ** 2:
        return False
    cross = (ac * bc).sum(axis=(0, 1))
    correlation = cross ** 2 / np.maximum(pa * pb, 1)
    if np.average(correlation, weights=weight) > .82:
        return True

    # A panel panning briefly over its own artwork also keeps its texture.
    gray_a, gray_b = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (ac, bc))
    (dx, dy), response = cv2.phaseCorrelate(gray_a, gray_b)
    if response >= .2 and np.isfinite([dx, dy]).all():
        x, y = round(dx), round(dy)
        h, w = a.shape[:2]
        if abs(x) < w and abs(y) < h and (w - abs(x)) * (h - abs(y)) >= .5 * w * h:
            source = a[max(0, -y):min(h, h - y), max(0, -x):min(w, w - x)]
            target = b[max(0, y):min(h, h + y), max(0, x):min(w, w + x)]
            if np.abs(source - target).mean() < .36 * np.abs(a - b).mean():
                return True
    return _retained_under_rotation(a, b)


def _retained_under_rotation(a, b):
    # Work in panel-relative coordinates. The central disk stays visible
    # through a rotation even when the corners of the picture are cropped.
    size = 48
    center = ((size - 1) / 2, (size - 1) / 2)
    shape = (size, size)
    mask = np.zeros(shape, np.uint8)
    cv2.circle(mask, (size // 2, size // 2), size // 2 - 3, 255, -1)
    a, b = (cv2.resize(image, shape, interpolation=cv2.INTER_AREA) for image in (a, b))
    disk = mask != 0
    for image in (a, b):
        dx = cv2.Sobel(image, cv2.CV_32F, 1, 0)[disk]
        dy = cv2.Sobel(image, cv2.CV_32F, 0, 1)[disk]
        xx, yy, xy = (dx * dx).sum(), (dy * dy).sum(), (dx * dy).sum()
        # Parallel stripes alone cannot establish a two-dimensional match.
        if xx * yy - xy * xy <= .05 * (xx + yy) ** 2:
            return False
    limit = min(12 * 3 * cv2.countNonZero(mask), .36 * cv2.norm(a, b, cv2.NORM_L1, mask))

    def error(angle):
        matrix = cv2.getRotationMatrix2D(center, angle, 1)
        warped = cv2.warpAffine(a, matrix, shape)
        return cv2.norm(warped, b, cv2.NORM_L1, mask)

    best, angle = min((error(tilt), tilt) for tilt in range(15, 360, 15))
    best, angle = min((best, angle), *((error(tilt), tilt) for tilt in range(angle - 6, angle + 7, 2)))
    if best >= limit:
        return False

    # Verify the remaining visible overlap before accepting the rotation.
    # Artwork can share the center while replacing its observable corners.
    matrix = cv2.getRotationMatrix2D(center, angle, 1)
    interior = np.zeros(shape, np.uint8)
    interior[2:-2, 2:-2] = 1
    overlap = cv2.warpAffine(interior, matrix, shape, flags=cv2.INTER_NEAREST) & interior
    residual = np.abs(cv2.warpAffine(a, matrix, shape) - b).max(axis=2)
    return np.mean(residual[overlap != 0] > 42) <= .04


def same_insert_location(left, right):
    """Two localized edges must occupy substantially the same screen area."""
    if left is None or right is None:
        return False
    x, y, u, v = left
    a, b, c, d = right
    overlap = max(0, min(u, c) - max(x, a)) * max(0, min(v, d) - max(y, b))
    return overlap >= .65 * max((u - x) * (v - y), (c - a) * (d - b))


def _palette_returns(before, insert, after):
    left, middle, right = (np.percentile(image.reshape(-1, 3), (10, 50, 90), axis=0)
                           for image in (before, insert, after))
    gap = min(np.abs(left - middle).mean(), np.abs(right - middle).mean())
    return gap >= 12 and np.abs(left - right).mean() <= .5 * gap


def _marks_under_veil(before, insert, changed):
    """Test whether a single opacity gain explains the old drawing's colored edges."""
    inside = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE, _CLOSE, iterations=2)
    inside = cv2.erode(inside, _CLOSE, iterations=3, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    def gradients(image):
        return np.concatenate((cv2.Sobel(image, cv2.CV_32F, 1, 0, scale=.125),
                               cv2.Sobel(image, cv2.CV_32F, 0, 1, scale=.125)), axis=2)

    old = gradients(before)
    power = np.sum(old * old, axis=2)
    marks = (inside != 0) & (power > 10 ** 2)
    if np.count_nonzero(marks) < max(16, .01 * marks.size):
        return False
    first, second, strength = old[marks], gradients(insert)[marks], power[marks]
    gain = np.median(np.sum(first * second, axis=1) / strength)
    if not .2 <= gain <= 1.15:
        return False
    error = np.sum((second - gain * first) ** 2, axis=1)
    if np.mean(error < .12 * strength) < .75:
        return False
    # Matching outlines alone could belong to a newly colored illustration.
    # The same veil must also explain the shift in the visible surface color.
    offset = insert[inside != 0] - gain * before[inside != 0]
    residual = np.abs(offset - np.median(offset, axis=0)).max(axis=1)
    return np.mean(residual < 12) >= .75


def confirms_local_insert(before, first, last, after, box):
    """Check that a short-lived picture occupies the same area on both boundaries."""
    x0, y0, x1, y1 = box
    a, b, c, d = (frame.detail[y0:y1, x0:x1].astype(np.float32)
                  for frame in (before, first, last, after))
    entry, exit_change = np.abs(a - b), np.abs(c - d)
    interior_change = np.abs(b - c).mean() if first is not last else 0.
    if interior_change > 5:
        if interior_change > .4 * min(entry.mean(), exit_change.mean()) or not _retained_art(b, c):
            return False
    entering, leaving = (delta.sum(axis=2) > 44 for delta in (entry, exit_change))
    if min(entering.mean(), leaving.mean()) < .48:
        return False
    color = b.mean(axis=(0, 1))
    if np.abs(b - color).mean() < 8:
        # A flat panel pulsing between two levels provides no evidence of a
        # new drawing. A textured drawing replaced by a colored card still can.
        if (color.min() > 222 or color.max() < 32
                or all(np.abs(image - image.mean(axis=(0, 1))).mean() < 8 for image in (a, d))):
            return False
    if np.abs(a - d).mean() > .65 * min(entry.mean(), exit_change.mean()):
        # Different held poses can resume the same palette at different pixel
        # locations. Require the outer pictures to resemble one another more
        # closely than either resembles the intervening artwork.
        # The whole panel must return, and stationary paper or borders cannot
        # provide the match on behalf of the artwork that actually changed.
        active = entering & leaving
        if not active.any() or not _palette_returns(a, b, d) or not _palette_returns(a[active], b[active], d[active]):
            return False
    return not (_retained_art(a, b) or _retained_art(c, d) or _marks_under_veil(a, b, entering))
