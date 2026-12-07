"""Short changes of artwork inside a persistent rectangular frame."""
from dataclasses import dataclass, field

import cv2
import numpy as np

_SIZE = (320, 180)
_WINDOW = cv2.createHanningWindow(_SIZE, cv2.CV_32F)


def _sides(along, across, minimum):
    first, last = along
    a, b = across
    length = np.abs(first - last)
    selected = (length >= minimum) & (np.abs(a - b) <= np.maximum(1.5, .055 * length))
    order = np.argsort(-length[selected])[:48]
    return np.column_stack((np.minimum(first, last)[selected], np.maximum(first, last)[selected],
                            ((a + b) * .5)[selected]))[order]


def _frames(gray, lines):
    segments = lines.detect(gray)[0]
    if segments is None:
        return []
    height, width = gray.shape
    x, y, u, v = segments[:, 0].T
    horizontal = _sides((x, u), (y, v), width * .065)
    vertical = _sides((y, v), (x, u), height * .085)
    if not len(vertical):
        return []
    vertical = np.vstack((vertical, (0, height, 0), (0, height, width)))
    boxes = []
    for left, right, row in horizontal[:32]:
        aligned = (np.abs(horizontal[:, 0] - left) < 6) & (np.abs(horizontal[:, 1] - right) < 6)
        for other in (0, height, *horizontal[aligned, 2]):
            top, bottom = sorted((row, other))
            w, h = right - left, bottom - top
            if h < .10 * height or not .014 * gray.size <= w * h <= .65 * gray.size:
                continue
            overlap = np.minimum(vertical[:, 1], bottom) - np.maximum(vertical[:, 0], top)
            ends = vertical[overlap > .70 * h, 2]
            if len(ends) and np.min(np.abs(ends - left)) <= 4 and np.min(np.abs(ends - right)) <= 4:
                boxes.append(tuple(round(float(t)) for t in (left, top, right, bottom)))
    # A caption can divide one side of a large frame into several segments.
    # Use the signed-axis gradient coverage along its opposite and adjacent sides.
    if len(horizontal) and horizontal[0, 1] - horizontal[0, 0] > .25 * width:
        gx = np.abs(cv2.Sobel(gray, cv2.CV_16S, 1, 0)) > 46
        gy = np.abs(cv2.Sobel(gray, cv2.CV_16S, 0, 1)) > 46
        for left, r, row in horizontal[:8]:
            left, right, row = (round(float(v)) for v in (left, r, row))
            if right - left < .25 * width or left < 4 or right > width - 5:
                continue
            spans = gy[:, left + 2:right - 2].mean(axis=1)
            choices = np.flatnonzero((spans > .67) & (np.abs(np.arange(height) - row) > .22 * height))
            best, box = .72, None
            for other in choices:
                top, bottom = sorted((row, int(other)))
                sides = gx[top + 1:bottom - 1].mean(axis=0)
                strength = min(spans[other], sides[left - 4:left + 5].max(), sides[right - 4:right + 5].max())
                if strength > best and (bottom - top) * (right - left) < .63 * gray.size:
                    best, box = strength, (left, top, right, bottom)
            if box is not None:
                boxes.append(box)
    # The several bevels of a real molding form nested rectangles.
    return sorted(set(boxes), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))


def _same_box(a, b):
    x, y, u, v = a
    left, t, r, d = b
    overlap = max(0, min(r, u) - max(x, left)) * max(0, min(v, d) - max(y, t))
    return overlap >= .54 * max((u - x) * (v - y), (r - left) * (d - t))


def _unique_replacements(events):
    """Prefer the outer frame when nested tracks describe the same change."""
    def area(event):
        return event['region'][2] * event['region'][3]

    result = []
    for event in sorted(events, key=area, reverse=True):
        x, y, w, h = event['region']
        for accepted in result:
            if (event['start'], event['end']) != (accepted['start'], accepted['end']):
                continue
            left, t, aw, ah = accepted['region']
            overlap = (max(0, min(x + w, left + aw) - max(x, left))
                       * max(0, min(y + h, t + ah) - max(y, t)))
            if overlap >= .80 * w * h:
                break
        else:
            result.append(event)
    return result


@dataclass
class _Image:
    time: float
    pixels: np.ndarray
    gray: np.ndarray
    x: int
    y: int

    def visible(self, box):
        left, t, r, b = box
        w, h = _SIZE
        return max(0, left + self.x), max(0, t + self.y), min(w, r + self.x), min(h, b + self.y)


def _patches(left, right, box):
    x, y, u, v = box
    # Work on the interior that is actually visible in both pictures as the
    # camera pans. Offscreen paper cannot establish a match or a replacement.
    ix, iy = max(2, round(.06 * (u - x))), max(2, round(.06 * (v - y)))
    x = max(x + ix, -left.x, -right.x)
    y = max(y + iy, -left.y, -right.y)
    u = min(u - ix, _SIZE[0] - left.x, _SIZE[0] - right.x)
    v = min(v - iy, _SIZE[1] - left.y, _SIZE[1] - right.y)
    if min(u - x, v - y) < 9:
        return None
    return tuple(cv2.resize(frame.pixels[y + frame.y:v + frame.y, x + frame.x:u + frame.x],
                            (24, 24), interpolation=cv2.INTER_AREA) for frame in (left, right))


def _wall_survives(before, after, box):
    """Require surviving detail outside the picture, including across a proposed cut."""
    w, h = _SIZE
    dx, dy = after.x - before.x, after.y - before.y
    left, top, right, bottom = max(0, dx), max(0, dy), min(w, w + dx), min(h, h + dy)
    a = before.pixels[top - dy:bottom - dy, left - dx:right - dx]
    b = after.pixels[top:bottom, left:right]
    size = ((right - left) // 4, (bottom - top) // 4)
    a, b = (cv2.resize(p, size, interpolation=cv2.INTER_AREA) for p in (a, b))
    panel_left, t, r, d = after.visible(box)
    outside = np.ones((size[1], size[0]), bool)
    outside[max(0, (t - top) // 4 - 2):max(0, (d - top) // 4 + 2),
            max(0, (panel_left - left) // 4 - 2):max(0, (r - left) // 4 + 2)] = False
    gradients = [cv2.morphologyEx(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.MORPH_GRADIENT,
                                  np.ones((3, 3), np.uint8)) for im in (a, b)]
    stable = cv2.absdiff(a, b).max(axis=2) < 28
    old = outside & (gradients[0] > 20)
    new = outside & (gradients[1] > 20)
    matched = stable & (gradients[0] > 15) & (gradients[1] > 15)
    return (np.count_nonzero(old) >= 14 and np.count_nonzero(new) >= 14
            and np.mean(stable[outside]) >= .50 and np.mean(matched[old]) >= .45 and np.mean(matched[new]) >= .45)


def _framing_persists(before, after, box):
    """Verify four stationary sides even if the changing picture dominates registration."""
    def side(a, b, axis, low, high):
        if not 8 <= axis < a.shape[1] - 8 or high - low < 12:
            return 0.
        bands = [im[low + 2:high - 2, axis - 8:axis + 9].astype(np.int16) for im in (a, b)]
        quiet = np.abs(bands[0] - bands[1]).mean(axis=2) < 26
        g, h = (band[:, 2:] - band[:, :-2] for band in bands)
        shared = np.any(((g > 15) & (h > 15)) | ((g < -15) & (h < -15)), axis=2)
        return float((shared & quiet[:, 2:] & quiet[:, :-2]).mean(axis=0).max())

    left, t, r, d = box
    upright = [side(before, after, x, t, d) for x in (left, r)]
    rotated = [side(before.swapaxes(0, 1), after.swapaxes(0, 1), y, left, r) for y in (t, d)]
    sides = sorted(upright + rotated)
    return sides[0] >= .18 and sides[1] >= .53


@dataclass
class _Panel:
    box: tuple
    seen: float
    anchor: _Image
    start: _Image | None = None
    end: _Image | None = None
    changed_times: list = field(default_factory=list)
    stable_since: float = 0.


class PanelReplacementDetector:
    """Review enclosed artwork changes in display order with bounded image state."""

    def __init__(self):
        self.continuous_boundaries = set()
        self._previous = None
        self._panels = []
        self._lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE)
        self._next_search = -1.

    def _discover(self, image):
        for left, t, r, b in reversed(_frames(image.gray, self._lines)):
            box = left - image.x, t - image.y, r - image.x, b - image.y
            found = next((panel for panel in self._panels if _same_box(panel.box, box)), None)
            if found:
                found.seen = image.time
                # A formerly clipped frame can become fully visible. Extend
                # its tracked sides only where more paper has entered view.
                x, y, u, v = found.box
                if (x + image.x > 3 and left < x + image.x - 5 and u + image.x >= _SIZE[0] - 3
                        or u + image.x < _SIZE[0] - 3 and r > u + image.x + 5 and left <= 3):
                    found.box = min(left - image.x, x), y, max(r - image.x, u), v
            elif len(self._panels) < 12:
                self._panels.append(_Panel(box, image.time, image, stable_since=image.time))

    @staticmethod
    def _replacement(panel, frame):
        patches = _patches(panel.anchor, frame, panel.box)
        if patches is None:
            return False
        a, b = patches
        diff = cv2.absdiff(a, b).max(axis=2)
        if np.mean(diff > 27) < .34:
            return False
        gray_a, gray_b = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) for im in (a, b))
        gray_a -= gray_a.mean()
        gray_b -= gray_b.mean()
        scale = np.linalg.norm(gray_a) * np.linalg.norm(gray_b)
        if scale < gray_a.size * 5 ** 2 or abs(np.sum(gray_a * gray_b)) > .80 * scale:
            return False
        return True

    def _review(self, panel, previous, frame, continuous, inverted):
        pair = _patches(previous, frame, panel.box)
        if pair is None:
            return None
        delta = cv2.absdiff(*pair).max(axis=2)
        changed = not inverted and np.mean(delta > 22) > .17 and np.mean(delta) > 13
        if changed:
            if not _wall_survives(previous, frame, panel.box):
                panel.start = None
                panel.stable_since = frame.time
                return None
            if panel.start is None and previous.time - panel.stable_since >= .075 and continuous:
                panel.start = frame
                panel.anchor = previous
                panel.changed_times = []
            if panel.start is not None:
                panel.end = frame
            panel.stable_since = frame.time
        if panel.start is None:
            return None
        if continuous:
            panel.changed_times.append(frame.time)
        if frame.time - panel.start.time > .7 or len(panel.changed_times) > 96 or not continuous:
            panel.start = None
            return None
        if frame.time - panel.end.time < .108:
            return None
        start, end = panel.start, panel.end
        panel.start = None
        if not self._replacement(panel, end):
            return None
        left, t, r, b = start.visible(panel.box)
        w, h = _SIZE
        self.continuous_boundaries.update(t for t in panel.changed_times if t <= end.time)
        end_time = panel.changed_times[1] if start is end else end.time
        return {'type': 'panel_replacement', 'start': start.time, 'end': end_time,
                'region': [left / w, t / h, (r - left) / w, (b - t) / h]}

    def feed(self, time: float, image: np.ndarray) -> list[dict]:
        pixels = cv2.resize(image, _SIZE, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
        previous = self._previous
        dx = dy = 0
        continuous = True
        inverted = False
        if previous is not None:
            if time <= previous.time or time - previous.time > .25:
                self._panels.clear()
                self._next_search = time
            elif cv2.norm(gray, previous.gray, cv2.NORM_L1) > 1.2 * gray.size:
                shift, confidence = cv2.phaseCorrelate(previous.gray.astype(np.float32), gray.astype(np.float32), _WINDOW)
                if confidence >= .14 and max(abs(s) for s in shift) < .12 * min(_SIZE):
                    dx, dy = (round(s) for s in shift)
                a = previous.gray[max(0, -dy):min(_SIZE[1], _SIZE[1] - dy),
                                  max(0, -dx):min(_SIZE[0], _SIZE[0] - dx)]
                b = gray[max(0, dy):min(_SIZE[1], _SIZE[1] + dy), max(0, dx):min(_SIZE[0], _SIZE[0] + dx)]
                continuous = confidence >= .22 and np.mean(cv2.absdiff(a, b) <= 18) >= .59
                if not continuous and self._panels:
                    src, dst = (cv2.resize(gray, (48, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
                                for gray in (a, b))
                    src -= src.mean()
                    dst -= dst.mean()
                    power = np.linalg.norm(src) * np.linalg.norm(dst)
                    inverted = power > src.size * 12 ** 2 and np.sum(src * dst) < -.96 * power
                    continuous = inverted
        frame = _Image(time, pixels, gray, (previous.x if previous else 0) + dx, (previous.y if previous else 0) + dy)
        self._previous = frame
        self._panels = [p for p in self._panels if time - p.seen < .42]
        events = []
        if previous is not None:
            if not continuous:
                # A large moving caption or a new painting can dominate the
                # phase peak even while the frame and visible wall stay put.
                frame.x, frame.y = previous.x, previous.y
                self._panels = [p for p in self._panels
                                if _framing_persists(previous.pixels, pixels, frame.visible(p.box))
                                and _wall_survives(previous, frame, p.box)]
                self._next_search = time
            for panel in self._panels:
                event = self._review(panel, previous, frame, True, inverted)
                if event:
                    events.append(event)
        if time >= self._next_search:
            self._discover(frame)
            self._next_search = time + .095
        return _unique_replacements(events)

    def finish(self) -> list[dict]:
        self._previous = None
        self._panels.clear()
        return []
