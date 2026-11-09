"""Qwen request/response regressions; transport fixtures never load a model."""

import json

import httpx
import pytest
from PIL import Image

from schemas.typography import TypographyAnalysis
from schemas.vision import VisionAnalysis
from selection.static import StaticVisionAnalysis
from vision.provider import ShotContext
from vision.qwen import QwenVisionProvider


@pytest.mark.parametrize("typography", [False, True])
def test_json_generation_closes_thinking_and_constrains_output(tmp_path, typography):
    image = tmp_path / "frame.jpg"
    Image.new("RGB", (40, 40)).save(image)
    requests = []
    expected = TypographyAnalysis(role="title", confidence=.9) if typography else VisionAnalysis()

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "message": {"role": "assistant", "content": expected.model_dump_json()},
            "done": True, "done_reason": "stop", "eval_count": 100,
        })

    provider = QwenVisionProvider()
    provider._client.close()
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        provider._client = client
        if typography:
            result = provider.analyze_text_region(image, (.1, .1, .5, .5), "TITLE", {})
        else:
            result = provider.analyze_shot([image], ShotContext(
                shot_id="shot", start_time=0, end_time=1, frame_count=1,
            ))
    assert not result.analysis_error
    payload = requests[0]
    assert payload["messages"][-1] == {"role": "assistant", "content": "<think>\n\n</think>\n\n"}
    assert payload["format"]["type"] == "object"
    assert payload["format"]["required"]
    assert payload['format']['additionalProperties'] is False
    schema_text = json.dumps(payload['format'])
    assert '"maxLength": 240' in schema_text
    assert '"maxItems": 12' in schema_text
    assert payload["messages"][-2]["images"]
    assert payload["options"]["num_ctx"] == 8192


@pytest.mark.parametrize('size,count,expected_context', [
    ((1280, 720), 3, 8192),
    ((1280, 720), 5, 16384),
    ((3840, 2160), 1, 16384),
])
def test_context_budget_accounts_for_frame_count_and_resolution(tmp_path, size, count, expected_context):
    image = tmp_path / 'frame.jpg'
    Image.new('RGB', size).save(image)
    provider = QwenVisionProvider()
    messages = provider._build_messages([image] * count, ShotContext(
        shot_id='shot_001', start_time=0, end_time=5, frame_count=count))
    payload = provider._json_payload(messages, VisionAnalysis.model_json_schema())
    assert payload['options']['num_ctx'] == expected_context
    assert payload['options']['num_predict'] == 2048
    assert provider.get_model_info()['context_policy'] == 'image-budget-v1'
    provider._client.close()


def test_explicit_context_size_keeps_callers_configuration(tmp_path):
    image = tmp_path / 'frame.jpg'
    Image.new('RGB', (100, 100)).save(image)
    provider = QwenVisionProvider(num_ctx=16384)
    messages = provider._build_messages([image], ShotContext(
        shot_id='shot', start_time=0, end_time=1, frame_count=1))
    assert provider._json_payload(messages, VisionAnalysis.model_json_schema())['options']['num_ctx'] == 16384
    assert provider.get_model_info()['context_policy'] == 'fixed'
    provider._client.close()


@pytest.mark.parametrize('kind', ['shot', 'static', 'typography'])
def test_automatic_budget_retries_truncation_without_accepting_partial_result(tmp_path, kind):
    image = tmp_path / 'frame.jpg'
    Image.new('RGB', (1280, 720)).save(image)
    expected = {'shot': VisionAnalysis(), 'static': StaticVisionAnalysis(),
                'typography': TypographyAnalysis(role='title')}[kind]
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            'message': {'content': '{}' if len(requests) == 1 else expected.model_dump_json()},
            'done_reason': 'length' if len(requests) == 1 else 'stop',
        })

    provider = QwenVisionProvider()
    provider._client.close()
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        provider._client = client
        if kind == 'shot':
            result = provider.analyze_shot([image], ShotContext(
                shot_id='shot', start_time=0, end_time=1, frame_count=1))
        elif kind == 'static':
            result = provider.analyze_static_frame(image, {})
        else:
            result = provider.analyze_text_region(image, (.1, .1, .5, .5), 'TITLE', {})
    assert not result.analysis_error
    assert len(requests) == 2
    assert requests[0]['options']['num_predict'] == 2048
    assert requests[1]['options']['num_predict'] == 8192
    assert requests[1]['options']['num_ctx'] == 16384
    assert requests[0]['messages'] == requests[1]['messages']


def test_explicit_output_limit_does_not_expand(tmp_path):
    image = tmp_path / 'frame.jpg'
    Image.new('RGB', (40, 40)).save(image)
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={'message': {'content': '{}'}, 'done_reason': 'length'})

    provider = QwenVisionProvider(num_predict=100)
    provider._client.close()
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        provider._client = client
        result = provider.analyze_static_frame(image, {})
    assert result.analysis_error
    assert len(requests) == 1


@pytest.mark.parametrize("typography", [False, True])
def test_truncated_generation_is_explicit_even_with_parseable_json(tmp_path, typography):
    image = tmp_path / "frame.jpg"
    Image.new("RGB", (40, 40)).save(image)

    def respond(request):
        return httpx.Response(200, json={
            "message": {"role": "assistant", "content": "{}", "thinking": "unfinished reasoning"},
            "done": True, "done_reason": "length", "eval_count": 8192,
        })

    provider = QwenVisionProvider()
    provider._client.close()
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        provider._client = client
        if typography:
            result = provider.analyze_text_region(image, (.1, .1, .5, .5), "TITLE", {})
        else:
            result = provider.analyze_shot([image], ShotContext(
                shot_id="shot", start_time=0, end_time=1, frame_count=1,
            ))
    assert result.analysis_error and "length" in result.analysis_error
