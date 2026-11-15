"""Compare MRA hard cuts with the original TransNet V2 CPU model on local media.

Use a separate Python environment with the core video dependencies and TensorFlow,
and FFmpeg with -stats_enc_pre on PATH. Clone https://github.com/soCzech/TransNetV2
with Git LFS and check out 85cef72af9a916bdfd7cc94a670c9cdfbf12d1ed.
    python scripts/benchmark_transnet.py --upstream PATH --output-dir RESULTS --synthetic
    python scripts/benchmark_transnet.py --upstream PATH --output-dir RESULTS --manifest clips.json

The manifest is a JSON list, for example:
    [{"id":"clip","video":"local.mp4","windows":[{"name":"insert","start":20,
      "stop":33,"cuts":[24,25]}]}]
Frame indices start at zero. A cut names the first frame of the new shot. Only
incoming boundaries in [start, stop) are scored, using full-video context.
Optionally supply sha256 to bind annotations to a particular source file.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import av
import cv2
import numpy as np

CORE = Path(__file__).resolve().parents[1] / 'core'
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))

from benchmark_scenes import generate_case, match_cuts
from video.scene_detect import detect_scenes
from video.scene_features import SCENE_DETECT_VERSION
from video.timing import relative_frame_time

UPSTREAM_REVISION = '85cef72af9a916bdfd7cc94a670c9cdfbf12d1ed'
REFERENCE_SHA256 = 'f55b3a75727d1502438707ac15e8f6257a736817e713e2113e4b84176500ca65'
WEIGHT_SHA256 = {
    'saved_model.pb': '8ac2a52c5719690d512805b6eaf5ce12097c1d8860b3d9de245dcbbc3100f554',
    'variables/variables.data-00000-of-00001': 'b8c9dc3eb807583e6215cabee9ca61737b3eb1bceff68418b43bf71459669367',
    'variables/variables.index': '8b99e28b4ad11372d9a1ad9703298c2e370df14859da4245fdbe818e92dd403f',
}


def file_hash(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def load_model(upstream, threads):
    inference = upstream / 'inference'
    weights = inference / 'transnetv2-weights'
    script = inference / 'transnetv2.py'
    if hashlib.sha256(script.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != REFERENCE_SHA256:
        raise ValueError(f'Unexpected reference implementation. Check out {UPSTREAM_REVISION}.')
    for filename, digest in WEIGHT_SHA256.items():
        if file_hash(weights / filename) != digest:
            raise ValueError(f'Unexpected model file {filename}. Check the revision and run git lfs pull.')
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import tensorflow as tf

    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    spec = importlib.util.spec_from_file_location('transnetv2_reference', script)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    return reference.TransNetV2(str(weights)), tf.__version__


def decode_model_frames(path, threads):
    # Use the reference program's FFmpeg RGB scaling while recording source PTS
    # from the same decoded pictures. Passthrough avoids duplicating VFR frames.
    with tempfile.TemporaryDirectory() as temp:
        timestamps = Path(temp) / 'source-pts.txt'
        raw = subprocess.check_output([
            'ffmpeg', '-nostdin', '-v', 'error', '-copyts', '-threads', str(threads),
            '-i', str(path), '-map', '0:v:0', '-filter_threads', str(threads),
            '-s', '48x27', '-pix_fmt', 'rgb24', '-fps_mode', 'passthrough', '-threads', '1',
            '-stats_enc_pre', str(timestamps), '-stats_enc_pre_fmt', '{ptsi} {tbi}', '-f', 'rawvideo', '-',
        ])
        frames = np.frombuffer(raw, np.uint8).reshape(-1, 27, 48, 3)
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            times = [relative_frame_time(stream, int(pts), Fraction(base)) for pts, base in
                     (line.split() for line in timestamps.read_text().splitlines())]
    if not times or len(frames) != len(times) or any(a >= b for a, b in pairwise(times)):
        raise ValueError('Scoring requires video frames with strictly increasing presentation times.')
    return frames, times


def score_windows(windows, predictions, times):
    rows = []
    for window in windows:
        start, stop, truth = window['start'], window['stop'], window['cuts']
        if (not isinstance(start, int) or not isinstance(stop, int) or not 0 <= start < stop <= len(times)
                or truth != sorted(set(truth))
                or any(not isinstance(i, int) or not max(1, start) <= i < stop for i in truth)):
            raise ValueError(f'Invalid annotation window: {window}')
        row = {**window, 'expected_seconds': [times[i] for i in truth]}
        for detector, cuts in predictions.items():
            found = [i for i in cuts if start <= i < stop]
            metrics = {'frames': found}
            for key, tolerance in [('exact', 0), ('within_one_frame', 1)]:
                matches = match_cuts(truth, found, tolerance)
                metrics[key] = {k: matches[k] for k in ('true_positives', 'false_positives', 'false_negatives')}
            row[detector] = metrics
        rows.append(row)
    return rows


def compare(case, model, threads):
    path = Path(case['video'])
    digest = file_hash(path)
    if case.get('sha256', digest).lower() != digest:
        raise ValueError(f'Annotations do not match the video for {case["id"]}.')
    start = time.perf_counter()
    shots = detect_scenes(path)
    mra_seconds = time.perf_counter() - start
    start = time.perf_counter()
    frames, times = decode_model_frames(path, threads)
    decode_seconds = time.perf_counter() - start
    start = time.perf_counter()
    single, _ = model.predict_frames(frames)
    scenes = model.predictions_to_scenes(single, threshold=.5)
    inference_seconds = time.perf_counter() - start
    index_by_time = {t: i for i, t in enumerate(times)}
    # Upstream scenes are inclusive. Each following scene starts on the first
    # non-transition frame after a consecutive run of positive predictions.
    predictions = {'mra': [index_by_time[shot['start']] for shot in shots[1:]],
                   'transnet': [int(start_frame) for start_frame, _ in scenes[1:]]}
    return {
        'id': case['id'], 'sha256': digest, 'frame_count': len(times),
        'duration_seconds': shots[-1]['end'], 'frame_times_seconds': times,
        'transnet_single_frame_probabilities': single.tolist(), 'cuts': predictions,
        'seconds': {'mra_wall': mra_seconds, 'transnet_decode': decode_seconds,
                    'transnet_inference': inference_seconds, 'transnet_wall': decode_seconds + inference_seconds},
        'windows': score_windows(case.get('windows', []), predictions, times),
    }


def synthetic_cases(output_dir):
    cases = []
    for name in ('cross_content_cut', 'single_frame_flash', 'flash_at_cut', 'two_frame_insert',
                 'one_frame_content_insert', 'one_frame_montage'):
        case = generate_case(output_dir, name)
        fps = case['fps']
        cases.append({'id': name, 'video': output_dir / case['video'], 'windows': [
            {'name': name, 'start': 0, 'stop': round(case['duration_seconds'] * fps),
             'cuts': [round(t * fps) for t in case['expected_cuts']]}]})
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--threads', type=int, default=2, help='CPU inference and model video decode threads')
    args = parser.parse_args()
    if not (args.manifest or args.synthetic) or args.threads < 1:
        parser.error('Supply --manifest or --synthetic and a positive thread count.')
    cv2.setNumThreads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = synthetic_cases(args.output_dir / 'synthetic') if args.synthetic else []
    if args.manifest:
        for case in json.loads(args.manifest.read_text(encoding='utf-8-sig')):
            cases.append({**case, 'video': args.manifest.parent / case['video']})
    if not cases or len({c['id'] for c in cases}) != len(cases):
        parser.error('Choose at least one case and give each case a distinct id.')
    start = time.perf_counter()
    model, tf_version = load_model(args.upstream, args.threads)
    report = {'mra_version': SCENE_DETECT_VERSION, 'transnet_revision': UPSTREAM_REVISION,
              'transnet_threshold': .5, 'tensorflow': tf_version, 'device': 'CPU', 'threads': args.threads,
              'model_load_seconds': time.perf_counter() - start, 'cases': []}
    for case in cases:
        print(f'Comparing {case["id"]} ...', flush=True)
        report['cases'].append(compare(case, model, args.threads))
    output = args.output_dir / 'report.json'
    output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(output.resolve())


if __name__ == '__main__':
    main()
