"""Stream display frames through DINOv2 and apply the validated A1 cut rules."""
import logging
import os
from collections.abc import Sequence
from functools import lru_cache
from math import isfinite
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image

BATCH_SIZE = 64
DINO_EMBEDDING_VERSION = "dinov2-s14-v1"
DINO_EMBEDDING_DIM = 384
MIN_JUMP = 0.14
PEAK_RATIO = 1.4
FULL_FRAME_JUMP = 0.46
RETURN_SIMILARITY = 0.84
STRUCTURE_SIMILARITY = 0.62
RETAINED_REGIONS = 3

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_PROVIDERS = ('DmlExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider')
_SESSION_LOCK = Lock()
_RUN_LOCK = Lock()  # DirectML requires serial Run calls on a shared session.
_LOG = logging.getLogger(__name__)


_PROVIDER_LABELS = {
    'DmlExecutionProvider': ('gpu', 'DirectML GPU 加速'),
    'CUDAExecutionProvider': ('gpu', 'CUDA GPU 加速'),
    'CPUExecutionProvider': ('cpu', 'CPU 推理'),
}


def default_dino_path() -> Path:
    return Path.home() / '.cache/mra-v21-dino/dinov2-s14-fp16.onnx'


def clear_dino_cache() -> None:
    with _SESSION_LOCK:
        cache_clear = getattr(_load_session, 'cache_clear', None)
        if cache_clear is not None:
            cache_clear()


def _configured_dino_path() -> str:
    try:
        from app.runtime_paths import get_runtime_paths
        from app.settings import SettingsStore

        paths = get_runtime_paths()
        if paths.settings.is_file():
            return SettingsStore(paths).load().dino_model_path
    except Exception as exc:
        _LOG.debug('Failed to load configured DINOv2 path from settings: %s', exc)
    return ''


def _candidate_paths(configured_path: str | None = None) -> list[tuple[str, Path]]:
    candidates: list[tuple[str, Path]] = []
    override = (os.getenv('MRA_DINO_ONNX_PATH') or '').strip()
    if override:
        candidates.append(('env', _expand_model_path(override)))
    setting_value = (configured_path if configured_path is not None else _configured_dino_path()).strip()
    if setting_value:
        candidates.append(('settings', _expand_model_path(setting_value)))
    candidates.append(('default', default_dino_path()))
    return candidates


def _expand_model_path(value: str) -> Path:
    path = Path(value)
    try:
        return path.expanduser()
    except RuntimeError:
        return path


def _onnx_runtime_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


@lru_cache(maxsize=1)
def _load_session(path: Path):
    try:
        import onnxruntime as ort
    except (ImportError, OSError):
        return None

    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    available = ort.get_available_providers()
    for provider in _PROVIDERS:
        if provider not in available:
            continue
        try:
            session = ort.InferenceSession(str(path), sess_options=options, providers=[provider])
            if session.get_providers()[0] == provider:
                return session
        except Exception as exc:
            _LOG.warning('DINOv2 session initialization failed on %s: %s', provider, exc)
    return None


def dino_model():
    if os.getenv('MRA_SCENE_ENGINE') == 'fallback':
        return None, None
    for _, path in _candidate_paths():
        if path.suffix.lower() == '.onnx' and path.is_file():
            resolved = path.resolve()
            with _SESSION_LOCK:
                return resolved, _load_session(resolved)
    return None, None


def dino_session():
    return dino_model()[1]


def _prepare_dino_frame(image: np.ndarray) -> np.ndarray:
    rgb = cv2.resize(image[:, :, ::-1].astype(np.float32), (126, 126), interpolation=cv2.INTER_LINEAR)
    return ((rgb / 255 - _MEAN) / _STD).transpose(2, 0, 1)


def _small_frame(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)


def is_flat_frame(small_bgr: np.ndarray) -> bool:
    """Identify near-solid black or white in a 128×128 BGR image."""
    black = np.mean(cv2.inRange(small_bgr, (0, 0, 0), (8, 8, 8)) != 0)
    white = np.mean(cv2.inRange(small_bgr, (247, 247, 247), (255, 255, 255)) != 0)
    return bool(max(black, white) >= 0.98)


def infer_frame_tokens(session, inputs: np.ndarray) -> np.ndarray:
    with _RUN_LOCK:
        features, = session.run(["features"], {"pixel_values": inputs})
    return features


def _normalize_embedding(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Expected finite, nonzero DINOv2 features")
    return vec / norm


def pool_frame_embedding(token_features: np.ndarray) -> np.ndarray:
    """Combine the CLS and global patch tokens, then average over frames."""
    tokens = np.asarray(token_features, dtype=np.float32)
    if tokens.ndim not in (2, 3) or tokens.shape[-2:] != (11, DINO_EMBEDDING_DIM) or not tokens.size:
        raise ValueError("Expected DINOv2 features of shape (11, 384) or (N, 11, 384)")
    frames = _normalize_embedding(tokens[..., 0, :] + tokens[..., 1, :])
    return frames if tokens.ndim == 2 else _normalize_embedding(frames.mean(axis=0))


def encode_embedding(vec: np.ndarray) -> bytes:
    values = np.asarray(vec, dtype=np.float32)
    if values.shape != (DINO_EMBEDDING_DIM,) or not np.all(np.abs(values) <= np.finfo(np.float16).max):
        raise ValueError("Expected 384 finite values representable as float16")
    return values.astype("<f2").tobytes()


def decode_embedding(blob: bytes | None) -> np.ndarray | None:
    if not isinstance(blob, bytes) or len(blob) != 2 * DINO_EMBEDDING_DIM:
        return None
    vec = np.frombuffer(blob, dtype="<f2").astype(np.float32)
    return vec if np.all(np.isfinite(vec)) else None


def extract_image_embeddings(images: Sequence[np.ndarray]) -> list[np.ndarray | None]:
    results: list[np.ndarray | None] = [None] * len(images)
    if not results:
        return results
    try:
        session = dino_session()
    except Exception:
        _LOG.warning("Could not load the DINOv2 session for similarity search", exc_info=True)
        return results
    if session is None:
        return results

    for start in range(0, len(images), BATCH_SIZE):
        batch = images[start:start + BATCH_SIZE]
        inputs = np.empty((len(batch), 3, 126, 126), dtype=np.float16)
        indices = []
        for offset, image in enumerate(batch, start):
            try:
                inputs[len(indices)] = _prepare_dino_frame(_small_frame(image))
                indices.append(offset)
            except (cv2.error, ValueError, IndexError):
                _LOG.warning("Could not prepare a DINOv2 image", exc_info=True)
        if not indices:
            continue
        try:
            features = infer_frame_tokens(session, inputs[:len(indices)])
        except Exception:
            _LOG.warning("DINOv2 image inference failed", exc_info=True)
            continue
        for index, tokens in zip(indices, features):
            try:
                results[index] = pool_frame_embedding(tokens)
            except ValueError:
                _LOG.warning("Could not pool DINOv2 image features", exc_info=True)
    return results


def extract_shot_embeddings_from_paths(
    path_groups: Sequence[Sequence[str | Path]],
) -> list[np.ndarray | None]:
    """Share each inference batch across shots while keeping decoded frames bounded."""
    results = []
    shots_per_batch = max(1, BATCH_SIZE // 3)
    for start in range(0, len(path_groups), shots_per_batch):
        images = []
        spans = []
        for paths in path_groups[start:start + shots_per_batch]:
            begin = len(images)
            for path in dict.fromkeys(map(Path, paths)):
                try:
                    with Image.open(path) as image:
                        images.append(_small_frame(np.asarray(image.convert("RGB"))[:, :, ::-1]))
                except FileNotFoundError:
                    continue
                except (OSError, ValueError, cv2.error, Image.DecompressionBombError):
                    _LOG.warning("Could not read a DINOv2 representative image: %s", path, exc_info=True)
                if len(images) - begin == 3:
                    break
            spans.append((begin, len(images)))

        frame_embeddings = extract_image_embeddings(images)
        for begin, end in spans:
            frames = [vec for vec in frame_embeddings[begin:end] if vec is not None]
            try:
                results.append(_normalize_embedding(np.mean(frames, axis=0)) if frames else None)
            except ValueError:
                _LOG.warning("Could not pool DINOv2 shot features", exc_info=True)
                results.append(None)
    return results


def extract_shot_embedding_from_paths(paths: Sequence[str | Path]) -> np.ndarray | None:
    return extract_shot_embeddings_from_paths([paths])[0]


def inspect_dino_status(configured_path: str | None = None) -> dict:
    configured = (configured_path if configured_path is not None else _configured_dino_path()).strip()
    default_path = str(default_dino_path())
    runtime_installed = _onnx_runtime_available()

    if os.getenv('MRA_SCENE_ENGINE') == 'fallback':
        return {
            'available': False,
            'mode': 'fallback',
            'provider': None,
            'provider_label': '轻量分镜（回退模式）',
            'runtime_installed': runtime_installed,
            'configured_path': configured,
            'active_path': None,
            'default_path': default_path,
            'source': 'none',
            'message': '当前通过环境变量强制使用轻量分镜回退模式',
            'error': None,
        }

    if not runtime_installed:
        return {
            'available': False,
            'mode': 'fallback',
            'provider': None,
            'provider_label': '轻量分镜（回退模式）',
            'runtime_installed': False,
            'configured_path': configured,
            'active_path': None,
            'default_path': default_path,
            'source': 'none',
            'message': 'ONNX 运行时未安装，当前自动使用轻量分镜',
            'error': '未检测到 onnxruntime 运行库',
        }

    candidates = _candidate_paths(configured)
    missing_error = None
    if configured:
        configured_file = _expand_model_path(configured)
        if not configured_file.is_file():
            missing_error = f'指定权重文件不存在：{configured}'
        elif configured_file.suffix.lower() != '.onnx':
            missing_error = '请选择 .onnx 格式的 DINOv2 权重文件'

    for source, path in candidates:
        if path.suffix.lower() != '.onnx' or not path.is_file():
            continue
        resolved = path.resolve()
        with _SESSION_LOCK:
            session = _load_session(resolved)
        if session is not None:
            provider = session.get_providers()[0]
            mode, provider_label = _PROVIDER_LABELS.get(provider, ('cpu', provider))
            source_hint = {
                'env': '环境变量指定权重',
                'settings': '设置页指定权重',
                'default': '默认缓存目录权重',
            }[source]
            return {
                'available': True,
                'mode': mode,
                'provider': provider,
                'provider_label': provider_label,
                'runtime_installed': True,
                'configured_path': configured,
                'active_path': str(resolved),
                'default_path': default_path,
                'source': source,
                'message': f'DINOv2 已就绪（{provider_label} · {source_hint}）',
                'error': missing_error if source != 'settings' else None,
            }
        return {
            'available': False,
            'mode': 'fallback',
            'provider': None,
            'provider_label': '轻量分镜（回退模式）',
            'runtime_installed': True,
            'configured_path': configured,
            'active_path': None,
            'default_path': default_path,
            'source': source,
            'message': 'DINOv2 权重加载失败，已自动回退轻量分镜',
            'error': f'无法加载模型文件：{resolved}',
        }

    return {
        'available': False,
        'mode': 'fallback',
        'provider': None,
        'provider_label': '轻量分镜（回退模式）',
        'runtime_installed': True,
        'configured_path': configured,
        'active_path': None,
        'default_path': default_path,
        'source': 'none',
        'message': '未检测到 DINOv2 权重，当前使用轻量分镜；可选配本地 dinov2-s14-fp16.onnx 提升分镜准确度',
        'error': missing_error,
    }


def _image_similarity(cosine: np.ndarray) -> np.ndarray:
    # Give CLS, global patch mean, and the nine spatial regions equal weight.
    return (cosine[:, 0] + cosine[:, 1] + cosine[:, 2:].mean(axis=1)) / 3


def dino_cuts(features: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """Return frame indices of A1 cuts. Features are L2-normalized per token."""
    count = len(features)
    if count < 2:
        return np.empty(0, dtype=np.intp)

    cosine = {lag: np.einsum('nrd,nrd->nr', features[:-lag], features[lag:])
              for lag in range(1, 5)}
    similarity = _image_similarity(cosine[1])
    jump = np.r_[0, np.clip(1 - similarity, 0, 2), 0]
    before, edge, after = jump[:-2], jump[1:-1], jump[2:]
    strong = (edge >= MIN_JUMP) & (edge >= PEAK_RATIO * (before + after) / 2)
    peaks = (edge > before) & (edge >= after)
    flashes = np.zeros(count, dtype=bool)
    inserts = np.zeros_like(flashes)
    for length in (1, 2):
        first = np.arange(1, count - length)
        last = first + length
        middle = flat[first] if length == 1 else flat[first] & flat[first + 1]
        flash = middle & ~flat[first - 1] & ~flat[last]
        flashes[first[flash]] = flashes[last[flash]] = True

        weakest_edge = np.minimum(jump[first], jump[last])
        nearby = (jump[first - 1] + jump[last + 1]) / 2
        if length == 2:
            nearby = np.maximum(nearby, jump[first + 1])
        textured = ~flat[first] & ~flat[last - 1]
        short = textured & (weakest_edge >= np.maximum(MIN_JUMP, PEAK_RATIO * nearby))
        inserts[first[short]] = inserts[last[short]] = True

    candidates = (np.r_[False, strong & peaks] & ~flashes) | inserts
    # Large jumps between textured frames survive even in a run of rapid cuts.
    direct = np.r_[False, (edge >= FULL_FRAME_JUMP) & ~flat[:-1] & ~flat[1:]]
    suppress = np.zeros_like(flashes)
    for length in (1, 2, 3):
        first = np.arange(1, count - length)
        last = first + length
        returned = _image_similarity(cosine[length + 1])
        disturbance = (returned >= RETURN_SIMILARITY) & ~flat[first - 1] & ~flat[last]
        for offset in range(length):
            left = cosine[offset + 1][first - 1]
            right = cosine[length - offset][first + offset]
            close = np.maximum(left, right)
            retained = (close[:, 2:] >= RETURN_SIMILARITY).sum(axis=1)
            related = (_image_similarity(close) >= STRUCTURE_SIMILARITY) | (retained >= RETAINED_REGIONS)
            disturbance &= related | flat[first + offset]
        for offset in range(length + 1):
            edge_frame = first + offset
            suppress[edge_frame[disturbance & (jump[edge_frame] > 1 - returned)]] = True

    return np.flatnonzero((candidates | direct) & ~suppress)


class DinoSceneDetector:
    """Retain one input batch plus features, black/white flags and source times."""

    def __init__(self, session):
        self._session = session
        self._batch = np.empty((BATCH_SIZE, 3, 126, 126), dtype=np.float16)
        self._used = 0
        self._features = []
        self._flat = []
        self._times = []
        self._finished = False

    def push(self, time: float, image: np.ndarray) -> list[float]:
        if self._finished:
            raise ValueError('判定器已结束')
        if not isfinite(time) or (self._times and time <= self._times[-1]):
            raise ValueError('帧时间必须有限且严格递增')

        small = _small_frame(image)
        self._flat.append(is_flat_frame(small))
        self._times.append(time)
        self._batch[self._used] = _prepare_dino_frame(small)
        self._used += 1
        if self._used == BATCH_SIZE:
            self._flush()
        return []

    def _flush(self):
        self._features.append(infer_frame_tokens(self._session, self._batch[:self._used]))
        self._used = 0

    def finish(self) -> list[float]:
        if self._finished:
            return []
        self._finished = True
        if self._used:
            self._flush()
        if not self._features:
            return []
        features = np.concatenate(self._features)
        self._features.clear()
        return [self._times[i] for i in dino_cuts(features, np.asarray(self._flat, dtype=bool))]
