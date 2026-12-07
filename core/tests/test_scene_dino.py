import sys
from types import SimpleNamespace

import numpy as np
import pytest

from selection.media import detect_range_scenes
from tests.test_scene_motion import FPS, write_frames
from video import scene_dino
from video.scene_detect import create_scene_detector, detect_scene_index
from video.scene_dino import DinoSceneDetector, dino_cuts, dino_session
from video.scene_features import SceneBoundaryDetector


def _features(*labels):
    rows = np.eye(384, dtype=np.float32)[list(labels)]
    return np.repeat(rows[:, None, :], 11, axis=1)


def test_a1_keeps_isolated_cut_and_both_edges_of_unrelated_insert():
    features = _features(0, 0, 1, 1, 2, 1, 1)
    assert dino_cuts(features, np.zeros(7, dtype=bool)).tolist() == [2, 4, 5]


@pytest.mark.parametrize('length', [1, 2, 3])
def test_short_returning_overlay_with_retained_regions_is_suppressed(length):
    features = _features(0, *([1] * length), 0)
    features[1:-1, 2:5] = features[0, 2:5]
    assert dino_cuts(features, np.zeros(len(features), dtype=bool)).tolist() == []


@pytest.mark.parametrize('length', [1, 2])
def test_short_black_or_white_flash_is_suppressed(length):
    features = _features(0, *([1] * length), 0)
    assert dino_cuts(features, np.array([False, *([True] * length), False])).tolist() == []


def test_full_frame_jumps_pass_through_a_run_of_rapid_cuts():
    features = _features(0, 1, 2, 3, 4, 5)
    assert dino_cuts(features, np.zeros(len(features), dtype=bool)).tolist() == [1, 2, 3, 4, 5]


class _Session:
    def __init__(self):
        self.batch_sizes = []

    def run(self, outputs, inputs):
        assert outputs == ['features']
        assert set(inputs) == {'pixel_values'}
        batch = inputs['pixel_values']
        assert batch.dtype == np.float16
        assert batch.shape[1:] == (3, 126, 126)
        self.batch_sizes.append(len(batch))
        # The encoded plates are red and blue respectively after BGR -> RGB.
        blue = batch[:, 2, 0, 0] > batch[:, 0, 0, 0]
        return [_features(*blue.astype(int))]


def _plates():
    return [np.full((64, 96, 3), color, dtype=np.uint8)
            for color in [(20, 50, 200), (200, 50, 20)]]


def test_product_index_and_selection_share_dino_and_respect_batch_boundary(tmp_path, monkeypatch):
    session = _Session()
    monkeypatch.setattr('video.scene_detect.dino_session', lambda: session)
    a, b = _plates()
    path = write_frames(tmp_path / 'edited.mp4', [a] * 64 + [b] * 6, origin=10)
    full = detect_scene_index(path)
    selected = detect_range_scenes(path, 0, 70 / FPS, transition_events=[], panel_events=[])
    assert [shot['start'] for shot in full] == [0, 64 / FPS]
    assert [shot.start for shot in selected] == [0, 64 / FPS]
    assert [shot.end for shot in selected] == [shot['end'] for shot in full]
    assert session.batch_sizes == [64, 6, 64, 6]

    before = detect_range_scenes(path, 0, 64 / FPS, transition_events=[])
    after = detect_range_scenes(path, 64 / FPS, 70 / FPS, transition_events=[])
    assert [(shot.start, shot.end) for shot in before + after] == [(0, 64 / FPS), (64 / FPS, 70 / FPS)]


@pytest.mark.parametrize('reason', ['forced', 'no-model', 'no-runtime'])
def test_product_falls_back_when_dino_is_unavailable(tmp_path, monkeypatch, reason):
    if reason != 'forced':
        monkeypatch.delenv('MRA_SCENE_ENGINE')
    monkeypatch.setattr(scene_dino.Path, 'home', lambda: tmp_path)
    model = tmp_path / 'override.onnx'
    monkeypatch.setenv('MRA_DINO_ONNX_PATH', str(model))
    if reason != 'no-model':
        model.touch()
    if reason == 'no-runtime':
        monkeypatch.setitem(sys.modules, 'onnxruntime', None)
    if reason == 'forced':
        monkeypatch.setattr(scene_dino, '_load_session', lambda _: pytest.fail('forced fallback loaded ONNX'))
    assert isinstance(create_scene_detector(), SceneBoundaryDetector)
    a, b = _plates()
    path = write_frames(tmp_path / 'fallback.mp4', [a] * 6 + [b] * 6)
    assert [shot['start'] for shot in detect_scene_index(path)] == [0, 6 / FPS]


def test_model_lookup_and_cached_provider_priority(tmp_path, monkeypatch):
    monkeypatch.delenv('MRA_SCENE_ENGINE')
    monkeypatch.setattr(scene_dino.Path, 'home', lambda: tmp_path)
    default = tmp_path / '.cache/mra-v21-dino/dinov2-s14-fp16.onnx'
    default.parent.mkdir(parents=True)
    default.touch()
    override = tmp_path / 'custom.onnx'
    override.touch()
    monkeypatch.setenv('MRA_DINO_ONNX_PATH', str(override))
    tried = []

    def create(path, *, sess_options, providers):
        assert not sess_options.enable_mem_pattern
        assert sess_options.execution_mode == 1
        tried.append((path, providers[0]))
        if providers[0] == 'DmlExecutionProvider':
            raise RuntimeError('DirectML unavailable')
        return SimpleNamespace(get_providers=lambda: providers)

    mocked_ort = SimpleNamespace(
        SessionOptions=SimpleNamespace, ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=1),
        get_available_providers=lambda: ['CPUExecutionProvider', 'CUDAExecutionProvider', 'DmlExecutionProvider'],
        InferenceSession=create,
    )
    monkeypatch.setitem(sys.modules, 'onnxruntime', mocked_ort)
    session = dino_session()
    assert session is dino_session()
    override.unlink()
    assert dino_session() is not session
    assert tried == [(str(path), provider) for path in (override, default)
                     for provider in ('DmlExecutionProvider', 'CUDAExecutionProvider')]


def test_empty_detector_finishes_without_model_call():
    session = _Session()
    detector = DinoSceneDetector(session)
    assert detector.finish() == detector.finish() == []
    assert session.batch_sizes == []
