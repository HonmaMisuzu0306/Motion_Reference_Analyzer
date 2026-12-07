"""Evaluate scene boundaries with encoded synthetic cases or a local annotation manifest.

Run from the repository root:
    python scripts/benchmark_scenes.py --output-dir work/scene-benchmark
    python scripts/benchmark_scenes.py --manifest labels.json --output-dir results

Manifest example:
    [{"id":"clip","video":"local.mp4","sha256":"<full SHA-256>",
      "split":"holdout","windows":[{"name":"insert","start":20,"stop":33,"cuts":[24,25]}]}]
Paths are relative to the manifest or absolute. Use one split per source
("development" by default, or "holdout"), with non-overlapping half-open windows.
Cuts are zero-based indices of the first displayed frame of each new shot.
Manifest mode writes only report.json and does not start any service or model.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import sys
import time
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np

CORE = Path(__file__).resolve().parents[1] / 'core'
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))

DEFAULT_CASES = {
    'same_color_layout_cut': 'Equal global colors, reversed left/right composition at the hard cut.',
    'brightness_cut': 'A sustained hard cut between dark and bright rendered frames.',
    'static_noise': 'One still scene with independent low-amplitude sensor/compression-like noise.',
    'slow_pan': 'Continuous horizontal camera motion, one source pixel per decoded frame.',
    'fast_pan': 'Continuous horizontal camera motion, eight source pixels per decoded frame.',
    'single_frame_flash': 'One bright flash frame followed by the identical original scene; no edit.',
    'exposure_ramp': 'A smooth exposure change within one scene; no hard cut.',
    'dissolve': 'A gradual cross-dissolve; deliberately no hard-cut event is annotated.',
    'cross_content_cut': 'A sustained cut between unrelated deterministic textured scenes.',
    'two_frame_insert': 'A two-frame bright insert, with separate entry and exit hard cuts.',
    'flash_at_cut': 'A flash coinciding with an actual scene change; first observable change is the boundary.',
}
CASE_DESCRIPTIONS = {
    **DEFAULT_CASES,
    'one_frame_content_insert': 'A single textured shot between two identical shots, with entry and exit cuts.',
    'one_frame_montage': 'Five distinct one-frame shots between two sustained shots, with six hard cuts.',
    'puppet_mesh': 'Three independently moving mesh pins deform one illustrated texture.',
    'puppet_arm_on_twos': 'An illustrated arm bends at the shoulder, elbow and wrist, with each pose held twice.',
    'light_sweep': 'A soft light band travels across one continuously visible illustration.',
}
MATCH_TOLERANCES = {'exact': 0, 'within_one_frame': 1}
COUNT_KEYS = ('true_positives', 'false_positives', 'false_negatives')


def file_hash(path: Path) -> str:
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def _times(values: list[float], name: str) -> list[float]:
    result = [float(value) for value in values]
    if any(not math.isfinite(value) or value < 0 for value in result):
        raise ValueError(f'{name} must contain finite, nonnegative seconds')
    return sorted(result)


def _metrics(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    # No-event/no-prediction is a correct negative case. False positives still give F1=0.
    precision = tp / (tp + fp) if tp + fp else float(fn == 0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'true_positives': tp, 'false_positives': fp, 'false_negatives': fn,
            'precision': precision, 'recall': recall, 'f1': f1}


def match_cuts(expected: list[float], detected: list[float], tolerance: float) -> dict[str, Any]:
    """Maximum one-to-one matches within inclusive tolerance, then minimum total error.

    Duplicate predictions remain predictions, and cannot match an event twice. A
    chronological dynamic program avoids nearest-neighbor greedy undercounting.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('tolerance must be finite and nonnegative')
    truth, predictions = _times(expected, 'expected'), _times(detected, 'detected')
    rows, cols = len(truth), len(predictions)
    counts = [[0] * (cols + 1) for _ in range(rows + 1)]
    errors = [[0.0] * (cols + 1) for _ in range(rows + 1)]
    actions = [[''] * cols for _ in range(rows)]
    for i in range(rows - 1, -1, -1):
        for j in range(cols - 1, -1, -1):
            choices = [(counts[i + 1][j], errors[i + 1][j], 0, 'miss'),
                       (counts[i][j + 1], errors[i][j + 1], 1, 'false_positive')]
            delta = abs(predictions[j] - truth[i])
            if delta <= tolerance or math.isclose(delta, tolerance, rel_tol=0, abs_tol=1e-12):
                choices.append((1 + counts[i + 1][j + 1], delta + errors[i + 1][j + 1], 2, 'match'))
            count, error, _, action = max(choices, key=lambda choice: (choice[0], -choice[1], choice[2]))
            counts[i][j], errors[i][j], actions[i][j] = count, error, action
    pairs, missed, extra = [], [], []
    i = j = 0
    while i < rows and j < cols:
        action = actions[i][j]
        if action == 'match':
            pairs.append({'expected_time': truth[i], 'detected_time': predictions[j],
                          'error_seconds': predictions[j] - truth[i]})
            i, j = i + 1, j + 1
        elif action == 'miss':
            missed.append(truth[i])
            i += 1
        else:
            extra.append(predictions[j])
            j += 1
    missed.extend(truth[i:])
    extra.extend(predictions[j:])
    return {'expected_count': rows, 'detected_count': cols,
            **_metrics(len(pairs), len(extra), len(missed)),
            'matches': pairs, 'missed_cuts': missed, 'extra_cuts': extra,
            'mean_absolute_error_seconds': (
                sum(abs(pair['error_seconds']) for pair in pairs) / len(pairs) if pairs else None)}


def score_windows(windows, predictions, times, *, details=False):
    """Score frame indices against half-open annotations using a decoded PTS clock."""
    rows = []
    for window in windows:
        start, stop, truth = (window.get(key) for key in ('start', 'stop', 'cuts'))
        if (type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(times)
                or not isinstance(truth, list)
                or any(type(i) is not int or not max(1, start) <= i < stop for i in truth)
                or truth != sorted(set(truth))):
            raise ValueError(f'Invalid annotation window: {window}')
        row = {**window, 'expected_seconds': [times[i] for i in truth]}
        for detector, cuts in predictions.items():
            found = [i for i in cuts if start <= i < stop]
            metrics = {'frames': found}
            for key, tolerance in MATCH_TOLERANCES.items():
                score = match_cuts(truth, found, tolerance)
                metrics[key] = {field: score[field] for field in COUNT_KEYS}
                if details:
                    pairs = [(int(match['expected_time']), int(match['detected_time']))
                             for match in score['matches']]
                    metrics[key].update(
                        matches=[{'expected_frame': a, 'detected_frame': b,
                                  'error_frames': b - a, 'error_ms': (times[b] - times[a]) * 1000}
                                 for a, b in pairs],
                        missed_frames=[int(i) for i in score['missed_cuts']],
                        extra_frames=[int(i) for i in score['extra_cuts']],
                    )
            row[detector] = metrics
        rows.append(row)
    return rows


def _texture(width: int, height: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(20, 236, (height // 16 + 1, width // 16 + 1, 3), dtype=np.uint8)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def _arm(texture):
    h, w = texture.shape[:2]
    art = np.full_like(texture, (53, 48, 52))
    sleeve = [(-.10, .07), (.18, -.06), (.36, .06), (.60, .64), (.58, .90), (.45, .97), (.25, .78)]
    hand = [(.36, .60), (.48, .79), (.59, .78), (.80, .55), (.90, .50), (.99, .36),
            (.99, .33), (.86, .38), (.99, .26), (.95, .22), (.82, .33), (.95, .18),
            (.90, .16), (.77, .27), (.87, .11), (.83, .10), (.70, .22), (.65, .38), (.48, .54)]
    sleeve, hand = [np.rint(np.array(p) * [w, h]).astype(np.int32) for p in (sleeve, hand)]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [sleeve], 255)
    y, x = np.indices((h, w))
    stripes = ((x * .8 + y * .5) // 7) % 2 == 1
    art[mask > 0] = (206, 149, 65)
    art[(mask > 0) & stripes] = texture[(mask > 0) & stripes]
    cv2.fillPoly(art, [hand], (131, 169, 242), lineType=cv2.LINE_AA)
    cv2.polylines(art, [hand], True, (39, 23, 38), max(2, w // 72), cv2.LINE_AA)
    return art


def _puppet_pose(art, pose):
    h, w = art.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    dx, dy = np.zeros_like(x), np.zeros_like(y)
    # The displacement around each pin decays gradually into the surrounding drawing.
    for cx, cy, rx, ry, phase, amplitude in [(.20, .17, .20, .21, .3, .06),
                                             (.47, .70, .18, .25, 1.3, .17),
                                             (.76, .35, .21, .22, 3.6, .18)]:
        weight = np.exp(-.5 * (((x / w - cx) / rx) ** 2 + ((y / h - cy) / ry) ** 2))
        dx += w * amplitude * weight * np.sin(.42 * pose + phase)
        dy += h * amplitude * weight * np.sin(.45 * pose + phase + .9)
    return cv2.remap(art, x + dx, y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _sweep(art, step):
    h, w = art.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    center = -.45 + .12 * step
    band = 135 * np.exp(-.5 * ((x / w + .11 * y / h - center) / .17) ** 2)
    return np.clip(art * .52 + band[..., None], 0, 255).astype(np.uint8)


def generate_case(output_dir: Path, name: str, *, fps: int = 24, duration: float = 3,
                  width: int = 192, height: int = 128, seed: int = 173) -> dict[str, Any]:
    """Create deterministic pixels and encode them; cut times derive from frame PTS."""
    if name not in CASE_DESCRIPTIONS:
        raise ValueError(f'Unknown case: {name}')
    if fps <= 0 or not math.isfinite(duration) or duration <= 0 or width < 16 or height < 16:
        raise ValueError('Use positive FPS/duration and dimensions of at least 16 pixels')
    if width % 2 or height % 2:
        raise ValueError('yuv420p requires even width and height')
    count = round(fps * duration)
    if count < 8:
        raise ValueError('At least eight frames are required for benchmark cases')
    duration = count / fps
    cut_frame = count // 2
    frame_time = cut_frame / fps
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f'{name}.mp4'
    rng = np.random.default_rng(seed)
    base = _texture(width, height, seed)
    if name == 'puppet_arm_on_twos':
        base = _arm(base)
    elif name == 'puppet_mesh':
        base = (base > 128).astype(np.uint8) * 255
    other = _texture(width, height, seed + 1)
    world = _texture(width + count * 8, height, seed)
    expected = [frame_time] if name in {
        'same_color_layout_cut', 'brightness_cut', 'cross_content_cut', 'flash_at_cut'} else []
    if name == 'two_frame_insert':
        expected = [frame_time, (cut_frame + 2) / fps]
    if name == 'one_frame_content_insert':
        expected = [frame_time, (cut_frame + 1) / fps]
    if name == 'one_frame_montage':
        montage_start = min(cut_frame, count - 6)
        expected = [i / fps for i in range(montage_start, montage_start + 6)]
    with av.open(str(path), 'w') as output:
        stream = output.add_stream('libx264', rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'
        stream.options = {'crf': '18', 'preset': 'veryfast'}
        for i in range(count):
            if name == 'same_color_layout_cut':
                pixels = np.full((height, width, 3), 24, np.uint8)
                pixels[:, :width // 2] = 224
                if i >= cut_frame:
                    pixels = pixels[:, ::-1].copy()
            elif name == 'brightness_cut':
                pixels = np.full((height, width, 3), 30 if i < cut_frame else 220, np.uint8)
            elif name == 'cross_content_cut':
                pixels = base if i < cut_frame else other
            elif name == 'two_frame_insert':
                pixels = np.full_like(base, 255) if cut_frame <= i < cut_frame + 2 else base
            elif name == 'one_frame_content_insert':
                pixels = other if i == cut_frame else base
            elif name == 'one_frame_montage':
                if i < montage_start:
                    pixels = base
                elif i < montage_start + 5:
                    pixels = _texture(width, height, seed + 2 + i - montage_start)
                else:
                    pixels = other
            elif name == 'flash_at_cut':
                pixels = base if i < cut_frame else np.full_like(base, 255) if i == cut_frame else other
            elif name == 'static_noise':
                noise = rng.integers(-3, 4, base.shape, dtype=np.int16)
                pixels = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            elif name in {'slow_pan', 'fast_pan'}:
                offset = i * (1 if name == 'slow_pan' else 8)
                pixels = world[:, offset:offset + width].copy()
            elif name == 'single_frame_flash':
                pixels = np.full_like(base, 255) if i == cut_frame else base
            elif name == 'exposure_ramp':
                pixels = np.clip(base.astype(np.float32) * (.4 + .9 * i / (count - 1)), 0, 255).astype(np.uint8)
            elif name in {'puppet_mesh', 'puppet_arm_on_twos'}:
                pixels = _puppet_pose(base, i // 2 if name == 'puppet_arm_on_twos' else i)
            elif name == 'light_sweep':
                pixels = _sweep(base, i)
            else:
                alpha = float(np.clip((i / (count - 1) - .25) / .5, 0, 1))
                pixels = cv2.addWeighted(base, 1 - alpha, other, alpha, 0)
            frame = av.VideoFrame.from_ndarray(pixels, format='bgr24')
            frame.pts, frame.time_base = i, Fraction(1, fps)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return {'name': name, 'description': CASE_DESCRIPTIONS[name], 'video': path.name,
            'fps': fps, 'duration_seconds': duration, 'width': width, 'height': height,
            'seed': seed, 'expected_cuts': expected}


def run_benchmark(output_dir: Path, *, tolerance: float = .05, fps: int = 24,
                  cases: list[str] | None = None) -> dict[str, Any]:
    from selection.media import detect_range_scenes
    from video.scene_detect import detect_scenes
    from video.scene_features import SCENE_CUT_THRESHOLD, SCENE_DETECT_VERSION

    output_dir = Path(output_dir)
    match_cuts([], [], tolerance)  # Validate before writing any media.
    names = list(DEFAULT_CASES) if cases is None else cases
    if not names or any(name not in CASE_DESCRIPTIONS for name in names) or len(set(names)) != len(names):
        raise ValueError('Choose distinct, known benchmark cases')
    results = []
    for name in names:
        started = time.perf_counter()
        case = generate_case(output_dir, name, fps=fps)
        case['encoding_seconds'] = time.perf_counter() - started
        path = output_dir / case['video']
        for mode in ('full_video', 'selected_range'):
            started = time.perf_counter()
            if mode == 'full_video':
                shots = detect_scenes(path)
                detected = [shot['start'] for shot in shots[1:]]
            else:
                shots = detect_range_scenes(path, 0, case['duration_seconds'])
                detected = [shot.start for shot in shots[1:]]
            elapsed = time.perf_counter() - started
            case[mode] = {'detected_cuts': detected, 'elapsed_seconds': elapsed,
                          **match_cuts(case['expected_cuts'], detected, tolerance)}
        results.append(case)
    summary = {}
    for mode in ('full_video', 'selected_range'):
        totals = [sum(case[mode][key] for case in results)
                  for key in ('true_positives', 'false_positives', 'false_negatives')]
        summary[mode] = {**_metrics(*totals),
                         'elapsed_seconds': sum(case[mode]['elapsed_seconds'] for case in results)}
    report = {'schema_version': 1, 'detector_version': SCENE_DETECT_VERSION,
              'tolerance_seconds': tolerance,
              'scope': 'Synthetic hard-cut benchmark; does not estimate natural-video accuracy or gradual-transition recall.',
              'metric_convention': 'One-to-one inclusive tolerance; maximize matches then minimize total absolute time error. Both empty: P=R=F1=1. No truth: R=1; false predictions give P=F1=0. No predictions with truth: P=R=F1=0.',
              'detector_settings': {
                  'full_video_threshold': inspect.signature(detect_scenes).parameters['threshold'].default,
                  'full_video_min_shot_duration': inspect.signature(detect_scenes).parameters['min_shot_duration'].default,
                  'selected_range_threshold': SCENE_CUT_THRESHOLD,
                  'selected_range_min_shot_duration': None},
              'summary': summary, 'cases': results}
    (output_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return report


def run_manifest_benchmark(manifest: Path, output_dir: Path) -> dict[str, Any]:
    from app.settings import atomic_json
    from selection.source import fingerprint
    from video.scene_detect import detect_scene_index
    from video.scene_features import SCENE_DETECT_VERSION
    from video.timing import relative_frame_time

    output = output_dir / 'report.json'
    if output.exists() and output.samefile(manifest):
        raise ValueError('report.json refers to the input manifest. Choose a different output directory.')
    labels = json.loads(manifest.read_text(encoding='utf-8-sig'))
    if not isinstance(labels, list) or not labels:
        raise ValueError('The manifest must contain a nonempty list of videos.')
    started = time.perf_counter()
    cases, ids, digests = [], set(), set()
    for label in labels:
        if not isinstance(label, dict):
            raise TypeError('Each video entry must be an object.')
        clip_id, video, sha256, windows = (label.get(key) for key in ('id', 'video', 'sha256', 'windows'))
        split = label.get('split', 'development')
        if not isinstance(clip_id, str) or not clip_id or clip_id in ids:
            raise ValueError('Each video needs a unique nonempty id.')
        if split not in ('development', 'holdout'):
            raise ValueError(f'{clip_id}: split must be development or holdout.')
        if not isinstance(video, str) or not video or not isinstance(sha256, str) or len(sha256) != 64:
            raise ValueError(f'{clip_id}: video path and full SHA-256 are required.')
        if not isinstance(windows, list) or not windows or any(not isinstance(row, dict) for row in windows):
            raise ValueError(f'{clip_id}: expected a nonempty list of annotation windows.')
        path = manifest.parent / video
        if output.exists() and output.samefile(path):
            raise ValueError(f'{clip_id}: report.json refers to the input video. Choose a different output directory.')
        source_identity = fingerprint(path)
        digest = file_hash(path)
        if digest != sha256.lower():
            raise ValueError(f'{clip_id}: video SHA-256 does not match its annotations.')
        if digest in digests:
            raise ValueError(f'{clip_id}: Duplicate video contents in manifest.')
        ids.add(clip_id)
        digests.add(digest)

        with av.open(str(path)) as container:
            stream = next(iter(container.streams.video), None)
            times = [] if stream is None else [
                relative_frame_time(stream, frame.pts, frame.time_base) for frame in container.decode(stream)
            ]
        if not times or any(a >= b for a, b in pairwise(times)):
            raise ValueError(f'{clip_id}: scoring requires strictly increasing presentation timestamps.')
        score_windows(windows, {}, times)
        ordered = sorted(windows, key=lambda row: row['start'])
        if any(a['stop'] > b['start'] for a, b in pairwise(ordered)):
            raise ValueError(f'{clip_id}: annotation windows must not overlap.')
        index_by_time = {timestamp: index for index, timestamp in enumerate(times)}
        detection_started = time.perf_counter()
        shots = detect_scene_index(path)
        detector_seconds = time.perf_counter() - detection_started
        if fingerprint(path) != source_identity:
            raise ValueError(f'{clip_id}: video changed during scoring.')
        try:
            cuts = [index_by_time[shot['start']] for shot in shots[1:]]
        except KeyError as exc:
            raise ValueError(f'{clip_id}: product cut {exc.args[0]} has no matching decoded frame.') from exc
        cases.append({'id': clip_id, 'sha256': digest, 'split': split, 'frame_count': len(times),
                      'detector_seconds': detector_seconds, 'cuts': cuts,
                      'windows': score_windows(windows, {'mra': cuts}, times, details=True)})
    summary = {}
    for split in ('development', 'holdout'):
        group = [case for case in cases if case['split'] == split]
        if not group:
            continue
        windows = [window for case in group for window in case['windows']]
        summary[split] = {'case_count': len(group), 'window_count': len(windows),
                          'detector_seconds': sum(case['detector_seconds'] for case in group)}
        for key in MATCH_TOLERANCES:
            totals = (sum(window['mra'][key][count] for window in windows) for count in COUNT_KEYS)
            summary[split][key] = _metrics(*totals)
    report = {'schema_version': 1, 'detector_version': SCENE_DETECT_VERSION,
              'scope': 'Full-video product scene detection, scored only in annotated windows.',
              'elapsed_seconds': time.perf_counter() - started, 'summary': summary, 'cases': cases}
    atomic_json(output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, required=True, help='Directory for report.json and any synthetic media')
    parser.add_argument('--manifest', type=Path, help='Local annotations to score with product scene detection')
    parser.add_argument('--tolerance', type=float, help='Synthetic matching tolerance in seconds (default: 0.05)')
    parser.add_argument('--fps', type=int, help='Synthetic media frame rate (default: 24)')
    parser.add_argument('--cases', nargs='+', choices=list(CASE_DESCRIPTIONS))
    args = parser.parse_args()
    try:
        if args.manifest is None:
            tolerance = .05 if args.tolerance is None else args.tolerance
            fps = 24 if args.fps is None else args.fps
            report = run_benchmark(args.output_dir, tolerance=tolerance, fps=fps, cases=args.cases)
        else:
            if any(value is not None for value in (args.tolerance, args.fps, args.cases)):
                parser.error('--manifest cannot be combined with --tolerance, --fps or --cases.')
            cv2.setNumThreads(1)
            report = run_manifest_benchmark(args.manifest, args.output_dir)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({'report': str((args.output_dir / 'report.json').resolve()),
                      'summary': report['summary']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
