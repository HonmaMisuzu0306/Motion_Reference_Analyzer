import base64
import io
import json
import logging
from itertools import combinations
from math import ceil
from pathlib import Path
from typing import Any

import httpx
from PIL import Image
from pydantic import BaseModel

from ocr.typography_parser import parse_typography_output
from ocr.typography_prompts import get_typography_prompt
from schemas.typography import TypographyAnalysis
from schemas.vision import VisionAnalysis
from selection.static import StaticVisionAnalysis
from vision.parser import parse_vision_output
from vision.prompts import get_shot_analysis_prompt, get_static_frame_prompt
from vision.provider import ShotContext, VisionProvider

logger = logging.getLogger(__name__)

# 实测依据（Ollama 0.35.0 + qwen3-vl:4b）：
# 1. /v1/chat/completions 不透传 options.num_ctx，真实 3 帧请求(~6800 tokens)
#    超过默认 4096 ctx 会直接 400；原生 /api/chat 支持 options.num_ctx。
# 2. 0.35.0 的 Qwen3VLParser.Init 忽略 thinkValue，只有非空 assistant prefill
#    才从 content 状态开始。显式结束思考并约束 JSON 生成，避免思考耗尽预算。
DEFAULT_NUM_CTX = 16384
DEFAULT_NUM_PREDICT = 2048
OUTPUT_PROTOCOL_VERSION = "json-prefill-bounded-v2"


class _StaticBatchItem(BaseModel):
    shot_id: str
    analysis: StaticVisionAnalysis


class _StaticBatch(BaseModel):
    results: list[_StaticBatchItem]


def _parse_static_analysis(raw: Any) -> StaticVisionAnalysis:
    if not isinstance(raw, dict):
        raise ValueError('静态分析结果必须为 JSON 对象')
    value = StaticVisionAnalysis.model_validate(raw, strict=True)
    # Pydantic normally fills missing nested fields and ignores extra keys.
    # Compare with the wire result so an unfinished observation cannot be cached.
    normalized = value.model_dump()
    if 'analysis_error' not in raw:
        normalized.pop('analysis_error')
    if raw != normalized:
        raise ValueError('静态分析结果缺少字段或包含不符合约定的字段')
    return value


def _parse_static_batch(raw: str, images: dict[str, str]) -> dict[str, StaticVisionAnalysis]:
    envelope = json.loads(raw)
    if not isinstance(envelope, dict) or not isinstance(envelope.get('results'), list):
        return {}
    accepted = {}
    seen = set()
    for item in envelope['results']:
        if not isinstance(item, dict):
            continue
        shot_id = item.get('shot_id')
        if not isinstance(shot_id, str) or shot_id not in images:
            continue
        if shot_id in seen:
            accepted.pop(shot_id, None)
            continue
        seen.add(shot_id)
        try:
            value = _parse_static_analysis(item.get('analysis'))
        except ValueError:
            continue
        if not value.analysis_error and value != StaticVisionAnalysis():
            accepted[shot_id] = value
    # A real Qwen response copied every field between different source images.
    # Identical input bytes may legitimately receive identical descriptions.
    ambiguous = set()
    for (left, first), (right, second) in combinations(accepted.items(), 2):
        if first == second and images[left] != images[right]:
            ambiguous.update((left, right))
    return {key: value for key, value in accepted.items() if key not in ambiguous}


def _bound_output_schema(schema: dict[str, Any]) -> None:
    """Bound generated descriptions, never the user's OCR text or stored results."""
    if schema.get('type') == 'object' and 'properties' in schema:
        schema['required'] = [key for key in schema['properties'] if key != 'analysis_error']
        schema['additionalProperties'] = False
    elif schema.get('type') == 'string' and 'enum' not in schema:
        schema['maxLength'] = 240
    elif schema.get('type') == 'array':
        schema['maxItems'] = 12
    for value in schema.values():
        if isinstance(value, dict):
            _bound_output_schema(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    _bound_output_schema(item)


class QwenVisionProvider(VisionProvider):
    """基于 Qwen3-VL 的本地视觉语言模型 Provider。

    通过 Ollama 原生 /api/chat 端点调用（OpenAI-compatible /v1 无法按请求
    设置 num_ctx，真实多帧请求会超过默认 4096 上下文而失败）。
    需要本地先部署 Qwen3-VL 模型，例如：
        ollama pull qwen3-vl:4b
    """

    def __init__(
        self,
        model_id: str = "qwen3-vl:4b",
        api_base: str = "http://127.0.0.1:11434",
        api_key: str = "ollama",
        timeout: float = 120.0,
        num_ctx: int | None = None,
        num_predict: int | None = None,
    ) -> None:
        self.model_id = model_id
        # 防御旧配置：允许传入 .../v1，统一归一化为原生端点根路径
        base = api_base.rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        self.api_base = base
        self.api_key = api_key
        self.timeout = timeout
        self.num_ctx = DEFAULT_NUM_CTX if num_ctx is None else num_ctx
        self._automatic_context = num_ctx is None
        self.num_predict = DEFAULT_NUM_PREDICT if num_predict is None else num_predict
        self._automatic_output = num_predict is None
        self._client = httpx.Client(timeout=timeout)

    def _encode_image(self, image_path: Path) -> str:
        """将图片编码为 base64 裸串（Ollama 原生 images 字段格式）。"""
        return base64.b64encode(image_path.read_bytes()).decode("utf-8")

    def _context_size(self, messages: list[dict[str, Any]], *, require_fit: bool = False) -> int:
        if not self._automatic_context and not require_fit:
            return self.num_ctx
        image_tokens = 0
        text_bytes = 0
        for message in messages:
            text_bytes += len(message.get('content', '').encode('utf-8'))
            for encoded in message.get('images', []):
                with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                    # Qwen3-VL uses 32px merged patches. Reserve above Ollama's
                    # 1024-image-token floor for resizing and media delimiters.
                    image_tokens += max(1280, ceil(image.width / 32) * ceil(image.height / 32))
        required = image_tokens + ceil(text_bytes / 2) + 512 + self.num_predict
        if require_fit and (self.num_predict <= 0 or required > self.num_ctx):
            raise ValueError('独立图片批次超出可用上下文或输出预算')
        if not self._automatic_context:
            return self.num_ctx
        return min(self.num_ctx, 8192) if required <= 8192 else self.num_ctx

    def _json_payload(self, messages: list[dict[str, Any]], schema: dict[str, Any], *,
                      require_fit: bool = False) -> dict[str, Any]:
        # Do not prefill any observations: all JSON values come from the model.
        _bound_output_schema(schema)
        messages = [dict(message) for message in messages]
        messages[0]['content'] += (
            '\n每段描述用一两句简体中文概括，不重复列举无法观察的信息。'
            '只输出符合指定结构的完整 JSON；没有可见效果时使用空数组。'
        )
        return {
            "model": self.model_id,
            "messages": messages + [{"role": "assistant", "content": "<think>\n\n</think>\n\n"}],
            "stream": False,
            "think": False,
            "format": schema,
            "options": {
                "temperature": 0.2,
                "num_ctx": self._context_size(messages, require_fit=require_fit),
                "num_predict": self.num_predict,
            },
        }

    def _response_content(self, data: dict[str, Any]) -> str:
        logger.info(
            'VLM timing load=%.2fs prompt=%.2fs generate=%.2fs input_tokens=%s output_tokens=%s',
            (data.get('load_duration') or 0) / 1e9,
            (data.get('prompt_eval_duration') or 0) / 1e9,
            (data.get('eval_duration') or 0) / 1e9,
            data.get('prompt_eval_count'), data.get('eval_count'),
        )
        raw = data.get("message", {}).get("content") or ""
        if data.get("done_reason") == "length" or not raw.strip():
            raise RuntimeError(
                "VLM generation incomplete "
                f"(done_reason={data.get('done_reason')}, eval_count={data.get('eval_count')}, "
                f"content_len={len(raw)}, "
                f"thinking_len={len(data.get('message', {}).get('thinking') or '')})"
            )
        return raw

    def _request_content(self, payload: dict[str, Any], *, retry_truncation: bool = True) -> str:
        for attempt in range(2):
            response = self._client.post(f'{self.api_base}/api/chat', json=payload)
            response.raise_for_status()
            data = response.json()
            try:
                return self._response_content(data)
            except RuntimeError:
                if (attempt or not retry_truncation or data.get('done_reason') != 'length'
                        or not self._automatic_context or not self._automatic_output):
                    raise
                logger.warning('VLM output reached its initial budget; retrying once with full budget')
                payload = {**payload, 'options': {
                    **payload['options'], 'num_ctx': DEFAULT_NUM_CTX, 'num_predict': 8192,
                }}
        raise RuntimeError('VLM generation did not complete')

    def _build_messages(self, images: list[Path], context: ShotContext) -> list[dict[str, Any]]:
        prompt = get_shot_analysis_prompt()

        # 追加镜头上下文提示，帮助模型理解这是同一镜头的时间序列帧
        context_text = (
            f"\n\nAdditional context: these {len(images)} frames are from the SAME shot "
            f"({context.shot_id}) from {context.start_time:.2f}s to {context.end_time:.2f}s. "
            "Analyze them as a temporal sequence, not as separate shots."
        )

        return [
            {"role": "system", "content": "你是严谨的视频参考分析助手。所有自然语言说明、运动描述和建议必须使用简体中文；JSON 键、稳定枚举值和源文字保持原样。"},
            {
                "role": "user",
                "content": prompt + context_text,
                "images": [self._encode_image(p) for p in images],
            },
        ]

    def analyze_shot(
        self,
        images: list[Path],
        context: ShotContext,
    ) -> VisionAnalysis:
        """调用本地 Qwen3-VL 模型分析镜头。"""
        if not images:
            return VisionAnalysis(analysis_error="没有提供图片给 QwenVisionProvider")

        messages = self._build_messages(images, context)
        payload = self._json_payload(messages, VisionAnalysis.model_json_schema())

        try:
            raw = self._request_content(payload)
            return parse_vision_output(raw)

        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            logger.error("无法连接或请求超时到 VLM endpoint %s: %s", self.api_base, exc)
            return VisionAnalysis(
                analysis_error=(
                    f"无法连接到本地 VLM endpoint ({self.api_base})，原因: {exc}。"
                    f"请确认 Ollama 等服务已启动并已拉取模型 {self.model_id}。"
                ),
            )
        except httpx.HTTPStatusError as exc:
            logger.error("VLM endpoint 返回错误: %s", exc)
            return VisionAnalysis(
                analysis_error=f"VLM endpoint 返回 HTTP 错误: {exc.response.status_code} - {exc.response.text[:200]}",
            )
        except Exception as exc:
            logger.error("Qwen vision analysis failed: %s", exc)
            return VisionAnalysis(analysis_error=f"Qwen vision analysis failed: {exc}")

    def analyze_text_region(
        self,
        image_path: Path,
        crop_bbox: tuple[float, float, float, float],
        text: str,
        context: dict[str, Any],
    ) -> TypographyAnalysis:
        """调用本地 Qwen3-VL 模型分析单个文字区域。"""
        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                w, h = img.size
                x = int(crop_bbox[0] * w)
                y = int(crop_bbox[1] * h)
                crop_w = int(crop_bbox[2] * w)
                crop_h = int(crop_bbox[3] * h)
                cropped = img.crop((x, y, x + crop_w, y + crop_h))

                buf = io.BytesIO()
                cropped.save(buf, format="JPEG", quality=90)
                encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception as exc:
            return TypographyAnalysis(observations=[f"无法裁剪文字区域: {exc}"],
                                      analysis_error=f"无法裁剪文字区域: {exc}")

        prompt = get_typography_prompt(text)
        context_text = (
            f"\n\nContext: this text region is from shot {context.get('shot_id', '')} "
            f"at {context.get('timestamp', 0.0):.2f}s. "
            "Analyze only the typography shown in the crop."
        )

        messages = [
            {"role": "system", "content": "你是严谨的文字排版分析助手。所有自然语言说明和建议必须使用简体中文；JSON 键、稳定枚举值和源文字保持原样。"},
            {
                "role": "user",
                "content": prompt + context_text,
                "images": [encoded],
            },
        ]

        payload = self._json_payload(messages, TypographyAnalysis.model_json_schema())

        try:
            raw = self._request_content(payload)
            return parse_typography_output(raw)
        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            return TypographyAnalysis(
                observations=[f"无法连接到本地 VLM endpoint: {exc}"],
                analysis_error=f"无法连接到本地 VLM endpoint: {exc}",
            )
        except Exception as exc:
            return TypographyAnalysis(observations=[f"Typography 分析失败: {exc}"],
                                      analysis_error=f"Typography 分析失败: {exc}")

    def analyze_static_frame(self, image: Path, context: dict) -> StaticVisionAnalysis:
        try:
            messages = [{'role': 'system', 'content': '你是严谨的静态画面分析助手。描述使用简体中文。'},
                        {'role': 'user', 'content': get_static_frame_prompt(),
                         'images': [self._encode_image(image)]}]
            raw = self._request_content(self._json_payload(messages, StaticVisionAnalysis.model_json_schema()))
            return _parse_static_analysis(json.loads(raw))
        except Exception as exc:
            return StaticVisionAnalysis(analysis_error=f'单帧视觉分析失败：{exc}')

    def analyze_static_batch(self, items: list[tuple[str, Path]]) -> dict[str, StaticVisionAnalysis]:
        """Analyze up to four independent frames. The caller retries missing IDs individually."""
        if not 1 <= len(items) <= 4:
            return {}
        ids = [shot_id for shot_id, _ in items]
        if any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
            return {}
        messages = [{'role': 'system', 'content': (
            '每条用户消息都是一张来自独立镜头的图片，shot_id 仅标识该图片。'
            '逐图分别检查文字、主体、配色和可见效果，每个 shot_id 只输出它自己的一条 analysis。'
            '不要把不同图片看作连续帧，也不要把其他图片的人物、文字、特效或运动填到本图。'
            '对每一张图片使用下列静态分析要求：' + get_static_frame_prompt()
        )}]
        try:
            images = {}
            for shot_id, image in items:
                images[shot_id] = self._encode_image(image)
                messages.append({'role': 'user', 'content': '本图的 shot_id = ' + json.dumps(shot_id, ensure_ascii=False),
                                 'images': [images[shot_id]]})
            schema = _StaticBatch.model_json_schema()
            schema['$defs']['_StaticBatchItem']['properties']['shot_id']['enum'] = ids
            payload = self._json_payload(messages, schema, require_fit=True)
            schema['properties']['results'].update(minItems=len(items), maxItems=len(items))
            raw = self._request_content(payload, retry_truncation=False)
            return _parse_static_batch(raw, images)
        except (ValueError, OSError, httpx.HTTPError, RuntimeError) as exc:
            logger.warning('独立图片批次无法使用，回退逐图分析：%s', exc)
            return {}

    def get_model_info(self) -> dict[str, Any]:
        return {
            "provider": "qwen3-vl",
            "model_id": self.model_id,
            "api_base": self.api_base,
            "endpoint": f"{self.api_base}/api/chat",
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
            "context_policy": "image-budget-v1" if self._automatic_context else "fixed",
            "output_policy": "expand-once-v1" if self._automatic_output else "fixed",
            "output_protocol_version": OUTPUT_PROTOCOL_VERSION,
            "supports_multi_image": self.supports_multi_image,
        }
