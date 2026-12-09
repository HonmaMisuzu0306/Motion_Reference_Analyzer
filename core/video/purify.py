"""Sample animation shots once and measure how much of the picture moves."""

from collections.abc import Sequence
from itertools import islice
from pathlib import Path
from typing import BinaryIO

import av
import cv2
import numpy as np

from video.orientation import display_bgr
from video.scene_dino import (
    BATCH_SIZE,
    _image_similarity,
    _prepare_dino_frame,
    _small_frame,
    dino_model,
    encode_embedding,
    infer_frame_tokens,
    is_flat_frame,
    pool_frame_embedding,
)
from video.timing import picture_end, relative_frame_time

PURIFY_VERSION = "1"
SAMPLES_PER_SHOT = 5
_USE_CONFIGURED_MODEL = object()


def _typical_change(values: np.ndarray) -> float:
    return float((np.quantile(values, 0.75) + values.mean()) / 2)


def analyze_shot_frames(
    frames_bgr: Sequence[np.ndarray], token_features: np.ndarray | None = None,
) -> dict:
    flat_ratio = (
        sum(is_flat_frame(_small_frame(frame)) for frame in frames_bgr) / len(frames_bgr)
        if len(frames_bgr) else 0.0
    )
    is_flat = flat_ratio >= 0.8
    score = area = 0.0
    if not is_flat and len(frames_bgr) > 1:
        grays = np.stack([
            cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
            for frame in frames_bgr
        ]).astype(np.float32)
        differences = np.abs(np.diff(grays, axis=0))
        area = _typical_change((differences > 18).mean(axis=(1, 2)))
        if token_features is not None:
            tokens = token_features.astype(np.float32)
            tokens /= np.maximum(np.linalg.norm(tokens, axis=-1, keepdims=True), 1e-8)
            cosine = np.einsum("ntd,ntd->nt", tokens[1:], tokens[:-1])
            structure = _typical_change(np.clip(1 - _image_similarity(cosine), 0, 2)) / 0.45
        else:
            grids = np.stack([cv2.resize(gray, (4, 4), interpolation=cv2.INTER_AREA) for gray in grays])
            grid_change = _typical_change(np.abs(np.diff(grids, axis=0)).mean(axis=(1, 2)))
            pixel_change = _typical_change(differences.mean(axis=(1, 2)))
            structure = 0.65 * pixel_change / 55 + 0.35 * grid_change / 48
        # Small isolated changes stay low even if a model token reacts strongly.
        score = 0.76 * min(1, area / 0.38) + 0.24 * min(1, structure) * min(1, area / 0.12)

    score = round(min(1.0, max(0.0, score)), 4)
    level = "flat" if is_flat else "low" if score < 0.22 else "medium" if score < 0.50 else "high"
    return {
        "flat_ratio": flat_ratio,
        "active_area_ratio": round(area, 4),
        "activity_score": score,
        "activity_level": level,
        "embedding": pool_frame_embedding(token_features) if token_features is not None else None,
    }


def _sample_shots(container, scenes: Sequence[dict], check_current):
    """Advance one decoder across the five bucket centers of each ordered shot."""
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"

    def decoded_frames():
        for index, frame in enumerate(container.decode(stream)):
            if check_current is not None and index % 256 == 0:
                check_current()
            yield relative_frame_time(stream, frame.pts, frame.time_base), frame

    decoded = decoded_frames()
    upcoming = next(decoded, None)
    current = None
    image = None
    for scene in sorted(scenes, key=lambda item: item["start"]):
        samples = []
        used_frame = None
        step = (scene["end"] - scene["start"]) / SAMPLES_PER_SHOT
        for index in range(SAMPLES_PER_SHOT):
            target = scene["start"] + (index + 0.5) * step
            while upcoming is not None and upcoming[0] <= target:
                current = upcoming
                upcoming = next(decoded, None)
                image = None
            presented = current or upcoming
            if presented is None or presented[1] is used_frame:
                continue
            if upcoming is None and target >= picture_end(stream, presented[1]):
                continue
            if image is None:
                pixels = display_bgr(presented[1], stream)
                image = cv2.resize(pixels, (320, 180), interpolation=cv2.INTER_AREA)
            samples.append(image)
            used_frame = presented[1]
        yield scene, samples


def scan_video_purify(
    video_path: Path | BinaryIO, scenes: Sequence[dict], *, check_current=None,
    session=_USE_CONFIGURED_MODEL,
) -> dict:
    if session is _USE_CONFIGURED_MODEL:
        _, session = dino_model()
    results = {}
    embeddings = {}
    with av.open(str(video_path) if isinstance(video_path, Path) else video_path) as container:
        if not container.streams.video:
            raise ValueError("视频没有可解码画面")
        sampled = _sample_shots(container, scenes, check_current)
        while batch := list(islice(sampled, BATCH_SIZE // SAMPLES_PER_SHOT)):
            if check_current is not None:
                check_current()
            inputs = [
                _prepare_dino_frame(_small_frame(frame))
                for _, frames in batch for frame in frames
            ] if session is not None else []
            tokens = infer_frame_tokens(session, np.asarray(inputs, dtype=np.float16)) if inputs else None
            offset = 0
            for scene, frames in batch:
                end_offset = offset + len(frames)
                features = tokens[offset:end_offset] if tokens is not None and frames else None
                analysis = analyze_shot_frames(frames, features)
                offset = end_offset
                shot_id = scene["shot_id"]
                if analysis["embedding"] is not None:
                    embeddings[shot_id] = encode_embedding(analysis["embedding"])
                results[shot_id] = {
                    **scene,
                    "duration": scene["end"] - scene["start"],
                    "activity_score": analysis["activity_score"],
                    "activity_level": analysis["activity_level"],
                    "is_flat": analysis["activity_level"] == "flat",
                    "active_area_ratio": analysis["active_area_ratio"],
                    "has_embedding": shot_id in embeddings,
                }
    shots = [results[scene["shot_id"]] for scene in scenes]
    summary = dict.fromkeys(("high", "medium", "low", "flat"), 0)
    for shot in shots:
        summary[shot["activity_level"]] += 1
    return {
        "dino_available": session is not None,
        "shots": shots,
        "summary": {"total": len(shots), **summary},
        "embeddings": embeddings,
    }


def match_seed_shots(
    embeddings_by_id: dict[str, np.ndarray], seed_shot_ids: Sequence[str], *,
    min_similarity: float = 0.62,
) -> list[dict]:
    seeds = dict.fromkeys(seed_shot_ids)
    matches = [
        {"shot_id": shot_id, "similarity": 1.0, "similarity_percent": 100, "is_seed": True}
        for shot_id in seeds
    ]
    if not seeds.keys() & embeddings_by_id.keys():
        return matches

    ids = list(embeddings_by_id)
    vectors = np.stack(list(embeddings_by_id.values())).astype(np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    seed_vectors = vectors[[index for index, shot_id in enumerate(ids) if shot_id in seeds]]
    similarities = np.clip(vectors @ seed_vectors.T, -1.0, 1.0)
    scores = 0.75 * similarities.max(axis=1) + 0.25 * similarities.mean(axis=1)
    for shot_id, score in sorted(zip(ids, scores.tolist()), key=lambda pair: -pair[1]):
        if shot_id not in seeds and score >= min_similarity:
            matches.append({
                "shot_id": shot_id,
                "similarity": score,
                "similarity_percent": round(score * 100),
                "is_seed": False,
            })
    return matches
