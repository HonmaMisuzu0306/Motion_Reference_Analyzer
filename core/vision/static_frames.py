"""Analyze independent static shots without borrowing temporal observations."""
import logging
from itertools import combinations
from pathlib import Path

from selection.static import (
    STATIC_BATCH_PROMPT_VERSION,
    STATIC_PROMPT_VERSION,
    StaticVisionAnalysis,
)
from vision.cache import VisionCache

logger = logging.getLogger(__name__)


def analyze_static_group(provider, cache: VisionCache | None, shots, project_dir: Path,
                         source_hash: str, model_info: dict):
    results = {}
    frames = []
    single = {'prompt_version': STATIC_PROMPT_VERSION}
    for shot in shots:
        if not shot.frame_timestamps:
            results[shot.shot_id] = (StaticVisionAnalysis(analysis_error='单帧镜头缺少实际时间戳'),
                                     single)
            continue
        image = project_dir / 'shots' / shot.shot_id / shot.frames[0]
        frames.append((shot.shot_id, shot.frame_timestamps[0], image))

    def cache_paths(inputs, prompt):
        if cache is None:
            return {}
        try:
            return cache.static_paths(inputs, source_hash, model_info, prompt)
        except OSError:
            # A missing image must not prevent other shots in the group from running.
            return {}

    def restore(paths, provenance):
        for key, path in paths.items():
            if key in results:
                continue
            cached = VisionCache.read_static(path)
            if cached is not None:
                results[key] = cached, provenance

    def record(key, analysis, provenance, paths):
        results[key] = analysis, provenance
        if key in paths and not analysis.analysis_error:
            try:
                VisionCache.write_static(paths[key], analysis)
            except OSError:
                logger.warning('无法缓存静态镜头 %s，保留识别结果', key, exc_info=True)

    def batch_identity(peers):
        return (cache_paths(peers, STATIC_BATCH_PROMPT_VERSION),
                {'prompt_version': STATIC_BATCH_PROMPT_VERSION, 'batch_shot_ids': [f[0] for f in peers]})

    if len(frames) > 1:
        restore(*batch_identity(frames))
    single_paths = {}
    for frame in frames:
        if frame[0] not in results:
            single_paths.update(cache_paths([frame], STATIC_PROMPT_VERSION))
    restore(single_paths, single)

    # A partial retry can have a smaller set of peers. Reuse only answers whose
    # actual inputs are all present, in order. The group contains at most four.
    if results and len(results) < len(shots):
        for size in range(len(frames) - 1, 1, -1):
            for peers in combinations(frames, size):
                if any(key not in results for key, _, _ in peers):
                    restore(*batch_identity(peers))
    missing = [frame for frame in frames if frame[0] not in results]
    if len(missing) > 1:
        paths, provenance = batch_identity(missing)
        try:
            answers = provider.analyze_static_batch([(key, image) for key, _, image in missing])
        except Exception:
            logger.warning('静态画面合批请求失败，将分别重试', exc_info=True)
            answers = {}
        for key, _, _ in missing:
            try:
                analysis = StaticVisionAnalysis.model_validate(answers[key])
            except (KeyError, TypeError, ValueError):
                continue
            if not analysis.analysis_error and analysis != StaticVisionAnalysis():
                record(key, analysis, provenance, paths)

    for key, timestamp, image in frames:
        if key in results:
            continue
        context = {'source_hash': source_hash, 'actual_time': timestamp,
                   'time_origin': 'source_video_seconds', 'shot_id': key}
        try:
            analysis = StaticVisionAnalysis.model_validate(provider.analyze_static_frame(image, context))
            if not analysis.model_fields_set:
                raise ValueError('单帧识别返回了空结果')
        except Exception as exc:
            analysis = StaticVisionAnalysis(analysis_error=str(exc) or type(exc).__name__)
        record(key, analysis, single, single_paths)
    return results
