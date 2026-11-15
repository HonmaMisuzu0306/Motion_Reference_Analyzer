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


def test_static_batch_keeps_only_complete_unambiguous_results_by_id(tmp_path):
    ids = ['shot_a', 'shot_b', 'shot_c', 'shot_d']
    items = []
    for index, shot_id in enumerate(ids):
        path = tmp_path / (shot_id + '.jpg')
        Image.new('RGB', (40, 40), (index * 60, 20, 30)).save(path)
        items.append((shot_id, path))

    def entry(shot_id, description):
        result = StaticVisionAnalysis()
        result.observations.composition = description
        return {'shot_id': shot_id, 'analysis': result.model_dump(exclude={'analysis_error'})}

    responses = [
        [entry('shot_d', '蓝色人像'), entry('shot_b', '另一结果'), entry('extra', '错误 ID'),
         entry('shot_a', ''), entry('shot_c', '红色文字'), {'shot_id': 'shot_b', 'analysis': {}}],
        [entry('shot_x', '错误 ID'), {'shot_id': [], 'analysis': {}},
         {'shot_id': 'shot_a', 'analysis': {'observations': {'composition': '缺少字段'}}},
         {'shot_id': 'shot_d', 'analysis': {**entry('shot_d', '字段越界')['analysis'], 'motion': {}}},
         {'shot_id': 'shot_b', 'analysis': {**entry('shot_b', '缺少观察')['analysis'], 'observations': {}}},
         {'shot_id': 'shot_c', 'analysis': {**entry('shot_c', '保留其余合法字段')['analysis'],
                                            'ae_hypothesis': {'notes': '缺少布局和色彩等静态字段'}}},
         {'analysis': entry('shot_c', '缺少 ID')['analysis']}],
    ]
    payloads = []

    def respond(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={'message': {'content': json.dumps({'results': responses.pop(0)})},
                                         'done_reason': 'stop'})

    provider = QwenVisionProvider(num_ctx=8192, num_predict=512)
    provider._client.close()
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        provider._client = client
        results = provider.analyze_static_batch(items)
        assert {key: value.observations.composition for key, value in results.items()} == {
            'shot_c': '红色文字', 'shot_d': '蓝色人像'}
        assert provider.analyze_static_batch(items) == {}
    payload = payloads[0]
    assert payload['options']['num_ctx'] == 8192 and payload['options']['num_predict'] == 512
    assert '不要把不同图片看作连续帧' in payload['messages'][0]['content']
    for message, (shot_id, path) in zip(payload['messages'][1:-1], items, strict=True):
        assert shot_id in message['content']
        assert message['images'] == [provider._encode_image(path)]
    assert payload['format']['properties']['results']['maxItems'] == 4
    assert '"motion"' not in json.dumps(payload['format'])


def test_static_batch_honors_image_budget_and_leaves_truncated_retry_to_single_calls(tmp_path):
    image = tmp_path / 'full-hd.jpg'
    Image.new('RGB', (1920, 1080)).save(image)
    items = [(f'shot_{index}', image) for index in range(4)]
    requests = []

    def truncated(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={'message': {'content': '{}'}, 'done_reason': 'length'})

    with httpx.Client(transport=httpx.MockTransport(truncated)) as client:
        for provider in [QwenVisionProvider(num_ctx=8192), QwenVisionProvider()]:
            provider._client.close()
            provider._client = client
            assert provider.analyze_static_batch(items) == {}
            assert provider.analyze_static_batch(items + [('fifth', image)]) == {}
            assert provider.analyze_static_batch([items[0], items[0]]) == {}
    assert len(requests) == 1
    assert requests[0]['options']['num_ctx'] == 16384


def test_static_single_cannot_turn_a_partial_successful_reply_into_a_complete_observation(tmp_path):
    image = tmp_path / 'frame.jpg'
    Image.new('RGB', (40, 40)).save(image)
    unknown = StaticVisionAnalysis().model_dump(exclude={'analysis_error'})
    replies = [{}, {**unknown, 'observations': {}}, {**unknown, 'ae_hypothesis': {'notes': '仅备注'}}, unknown]

    def respond(request):
        return httpx.Response(200, json={'message': {'content': json.dumps(replies.pop(0))}, 'done_reason': 'stop'})

    provider = QwenVisionProvider()
    provider._client.close()
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        provider._client = client
        for _ in range(3):
            assert provider.analyze_static_frame(image, {}).analysis_error
        assert provider.analyze_static_frame(image, {}) == StaticVisionAnalysis()


def test_static_batch_retries_copied_descriptions_only_when_the_images_differ(tmp_path):
    red = tmp_path / 'red.jpg'
    blue = tmp_path / 'blue.jpg'
    same_blue = tmp_path / 'same-blue.jpg'
    Image.new('RGB', (40, 40), 'red').save(red)
    Image.new('RGB', (40, 40), 'blue').save(blue)
    same_blue.write_bytes(blue.read_bytes())
    items = [('a', red), ('b', blue), ('c', blue), ('d', same_blue)]
    provider = QwenVisionProvider()
    provider._client.close()

    def respond(request):
        rows = []
        for shot_id, _ in reversed(items):
            value = StaticVisionAnalysis()
            value.observations.composition = '互相照抄的描述' if shot_id in ('a', 'b') else '相同蓝色画面'
            rows.append({'shot_id': shot_id, 'analysis': value.model_dump()})
        return httpx.Response(200, json={'message': {'content': json.dumps({'results': rows})},
                                         'done_reason': 'stop'})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        provider._client = client
        assert set(provider.analyze_static_batch(items)) == {'c', 'd'}
