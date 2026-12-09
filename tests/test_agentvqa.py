import base64
import hashlib
import io
import json
import re

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from vlmeval.dataset import agentvqa as agentvqa_module
from vlmeval.dataset.agentvqa import AgentVQA, REVISION, choices, parse_answer, target


def _image_bytes(color='red'):
    output = io.BytesIO()
    Image.new('RGB', (8, 6), color).save(output, format='PNG')
    return output.getvalue()


def _slug(value):
    return re.sub(r'[^a-z0-9]+', '-', value.lower()).strip('-')


def _write_catalog_fixture(root):
    image = {'bytes': _image_bytes(), 'path': None}
    schema = pa.schema(
        [
            ('Question', pa.string()),
            ('Options', pa.list_(pa.string())),
            ('Answer', pa.string()),
            ('Image', pa.struct([('bytes', pa.binary()), ('path', pa.string())])),
        ]
    )
    for subset, count in agentvqa_module.COUNTS.items():
        if subset == 'GameQA':
            questions = ['Which option?', 'Pick the target.'] + ['Pick one.'] * (count - 2)
            options = [['first', 'second', None], ['alpha', 'beta', 'gamma']] + [
                ['first', 'second']
            ] * (count - 2)
            answers = ['B', 'A'] + ['B'] * (count - 2)
        else:
            questions = ['Pick one.'] * count
            options = [['first', 'second']] * count
            answers = ['B'] * count
        table = pa.Table.from_arrays(
            [
                pa.array(questions),
                pa.array(options),
                pa.array(answers),
                pa.array([image] * count, type=schema.field('Image').type),
            ],
            schema=schema,
        )
        path = root / f'agentvqa-parquet-{_slug(subset)}-train.parquet'
        pq.write_table(table, path, row_group_size=1)
    return root


@pytest.fixture
def catalog(tmp_path):
    return _write_catalog_fixture(tmp_path)


def _dataset(catalog, sample_ids):
    return AgentVQA(
        data_root=str(catalog),
        sample_ids=sample_ids,
        model='gpt-test',
        provider='openai-chat',
        preflight_media=True,
        media_root=str(catalog / 'media'),
    )


def test_catalog_counts_and_deterministic_parsing():
    assert len(agentvqa_module.SUBSETS) == 23
    assert sum(agentvqa_module.COUNTS.values()) == 1000
    assert all(
        agentvqa_module.COUNTS[subset] == count
        for subset, count in {
            'AitW': 50,
            '3DSRBench': 40,
            'Share-Robot': 40,
        }.items()
    )
    doc = {'Options': ['(A) one', None, 'B. two', 'three'], 'Answer': 'C'}
    assert choices(doc) == [(0, 'one'), (2, 'B. two'), (3, 'three')]
    assert target(doc) == 'B'
    assert parse_answer('Answer: C', ['one', 'two', 'three']).answer == 'C'
    assert parse_answer('I choose B', ['one', 'two']).answer == 'B'
    assert parse_answer('conflicting', ['one', 'two']).answer is None


def test_catalog_count_mismatch_is_rejected(catalog):
    path = catalog / 'agentvqa-parquet-gameqa-train.parquet'
    table = pq.read_table(path)
    pq.write_table(table.slice(0, table.num_rows - 1), path)
    with pytest.raises(ValueError, match=r'GameQA: expected 50 rows, got 49'):
        AgentVQA(data_root=str(catalog), sample_ids=['GameQA:0'], preflight_media=False)


def test_prompt_selection_preprocessing_and_metric_artifacts(catalog):
    dataset = _dataset(catalog, sample_ids=['GameQA:1', 'GameQA:0'])
    assert dataset.sample_ids == ['GameQA:1', 'GameQA:0']
    assert list(dataset.data['index']) == ['GameQA:1', 'GameQA:0']
    prompt = dataset.build_prompt(dataset.data.iloc[0])[-1]['value']
    assert prompt.startswith('Answer this AgentVQA multiple-choice question in the Games domain.')
    assert 'Question:\nPick the target.' in prompt
    assert 'A. alpha\nB. beta\nC. gamma' in prompt
    assert 'Return only the correct option label from A, B, C.' in prompt
    assert 'Answer:\n' not in prompt

    prediction_file = catalog / 'predictions.json'
    prediction_file.write_text(
        json.dumps(
            [
                {'index': 'GameQA:0', 'prediction': 'B'},
                {'index': 'GameQA:1', 'prediction': 'not-an-option'},
            ]
        ),
        encoding='utf-8',
    )
    metrics = dataset.evaluate(str(prediction_file))
    assert metrics['overall']['total'] == 2
    assert metrics['overall']['answered'] == 1
    assert metrics['overall']['correct'] == 1
    assert metrics['overall']['accuracy'] == 1.0
    assert metrics['overall']['coverage'] == 0.5
    assert metrics['overall|accuracy'] == 1.0
    assert metrics['complete'] is True
    detail = json.loads((catalog / 'predictions_results.json').read_text(encoding='utf-8'))
    assert [row['sample_id'] for row in detail] == ['GameQA:1', 'GameQA:0']
    assert detail[0]['score'] is None and detail[0]['status'] == 'invalid_answer'
    assert detail[1]['score'] == 1.0 and detail[1]['target'] == 'B'


def test_evaluation_applies_model_and_parser_thinking_splits(catalog):
    raw = 'Final answer: A <thi<analysis>x</analysis>nk>Final answer: B'
    option_texts = ['alpha', 'beta', 'gamma']
    assert parse_answer(raw, option_texts).answer is None

    dataset = _dataset(catalog, sample_ids=['GameQA:1'])
    prediction_file = catalog / 'nested-thinking.json'
    prediction_file.write_text(
        json.dumps([{'index': 'GameQA:1', 'prediction': raw}]),
        encoding='utf-8',
    )
    metrics = dataset.evaluate(str(prediction_file))
    detail = json.loads((catalog / 'nested-thinking_results.json').read_text(encoding='utf-8'))
    assert detail[0]['status'] == 'ok'
    assert detail[0]['prediction'] == 'A'
    assert detail[0]['score'] == 1.0
    assert metrics['overall|accuracy'] == 1.0


def test_model_identity_does_not_change_prompt_or_image_preparation(catalog):
    common = {
        'data_root': str(catalog),
        'sample_ids': ['GameQA:0'],
        'preflight_media': True,
        'media_root': str(catalog / 'media'),
    }
    first = AgentVQA(model='gpt-test', provider='openai-chat', **common)
    second = AgentVQA(model='Qwen2.5-VL-test', provider='openai-chat', **common)

    first_prepared = first._cache('GameQA:0')
    second_prepared = second._cache('GameQA:0')
    assert first.coordinate_mode == second.coordinate_mode == 'unit-xy'
    assert first_prepared['prompt'] == second_prepared['prompt']
    assert first_prepared['sent_sizes'] == second_prepared['sent_sizes'] == [(8, 6)]


class _Response:
    status_code = 200
    headers = {}
    encoding = None

    def __init__(self, text):
        self.text = text


def test_native_lmdeploy_request_path_with_mocked_provider(monkeypatch, catalog):
    from vlmeval.api import AgentVQAOpenAIAPI
    import vlmeval.api.agentvqa as agentvqa_api

    dataset = _dataset(catalog, sample_ids=['GameQA:0'])
    messages = dataset.build_prompt(0)
    captured = {}

    def fake_post(url, headers, data, timeout, stream):
        captured['url'] = url
        captured['headers'] = headers
        captured['payload'] = json.loads(data)
        return _Response(
            json.dumps(
                {
                    'id': 'response-id',
                    'model': 'returned-model',
                    'choices': [{'message': {'content': 'B'}, 'finish_reason': 'stop'}],
                    'usage': {'total_tokens': 10},
                }
            )
        )

    monkeypatch.setattr(agentvqa_api.requests, 'post', fake_post)
    model = AgentVQAOpenAIAPI(
        model='gpt-test',
        api_base='http://localhost:8080/v1/chat/completions',
        key='test-key',
        retry=1,
        wait=0,
        max_tokens=32,
        temperature=None,
    )
    prediction = model.generate(message=messages, dataset='AgentVQA')
    assert prediction['prediction'] == 'B'
    assert prediction['extra_records']['attempts'][0]['status'] == 'completed'
    payload = captured['payload']
    assert payload['model'] == 'gpt-test'
    assert payload['max_tokens'] == 32
    assert 'n' not in payload
    assert 'temperature' not in payload
    assert 'top_p' not in payload
    assert captured['headers']['x-compassistant-judge-call-id'] == messages[0]['agentvqa_call_id']
    content = payload['messages'][0]['content']
    assert content[0]['type'] == 'image_url'
    assert content[0]['image_url']['url'].startswith('data:image/jpeg;base64,')
    encoded = content[0]['image_url']['url'].split(',', 1)[1]
    assert base64.b64decode(encoded) == open(messages[0]['value'], 'rb').read()
    assert content[-1]['type'] == 'text'
    assert content[-1]['text'] == messages[-1]['value']

    prediction_file = catalog / 'native.json'
    prediction_file.write_text(
        json.dumps([{'index': 'GameQA:0', 'prediction': prediction['prediction']}]), encoding='utf-8'
    )
    metrics = dataset.evaluate(str(prediction_file))
    assert metrics['overall|accuracy'] == 1.0


def test_completed_empty_response_is_parsed_once_and_attempts_are_exported(monkeypatch, catalog):
    from vlmeval.api import AgentVQAOpenAIAPI
    import vlmeval.api.agentvqa as agentvqa_api

    dataset = _dataset(catalog, sample_ids=['GameQA:0'])
    messages = dataset.build_prompt(0)
    calls = []

    def fake_post(url, headers, data, timeout, stream):
        calls.append(headers)
        return _Response(
            json.dumps(
                {
                    'id': 'empty-response',
                    'model': 'returned-model',
                    'choices': [{'message': {'content': None}, 'finish_reason': 'stop'}],
                }
            )
        )

    monkeypatch.setattr(agentvqa_api.requests, 'post', fake_post)
    model = AgentVQAOpenAIAPI(
        model='gpt-test',
        api_base='http://localhost:8080/v1/chat/completions',
        key='test-key',
        retry=99,
        wait=0,
        max_tokens=32,
    )
    prediction = model.generate(message=messages, dataset='AgentVQA')
    assert len(calls) == 1
    assert prediction['prediction'] == ''
    assert prediction['extra_records']['attempt_count'] == 1

    prediction_file = catalog / 'empty.json'
    prediction_file.write_text(
        json.dumps(
            [
                {
                    'index': 'GameQA:0',
                    'prediction': prediction['prediction'],
                    'extra_records': prediction['extra_records'],
                }
            ]
        ),
        encoding='utf-8',
    )
    metrics = dataset.evaluate(str(prediction_file))
    detail = json.loads((catalog / 'empty_results.json').read_text(encoding='utf-8'))
    assert metrics['api_attempts'] == 1
    assert detail[0]['status'] == 'invalid_answer'
    assert detail[0]['attempt_count'] == 1


def test_retry_history_retains_failures_before_success(monkeypatch, catalog):
    from vlmeval.api import AgentVQAOpenAIAPI
    import vlmeval.api.agentvqa as agentvqa_api

    dataset = _dataset(catalog, sample_ids=['GameQA:0'])
    messages = dataset.build_prompt(0)
    responses = [
        _Response('{"error": "temporary"}'),
        _Response(
            json.dumps(
                {
                    'id': 'success-response',
                    'model': 'returned-model',
                    'choices': [{'message': {'content': 'B'}, 'finish_reason': 'stop'}],
                }
            )
        ),
    ]
    responses[0].status_code = 500

    def fake_post(url, headers, data, timeout, stream):
        return responses.pop(0)

    monkeypatch.setattr(agentvqa_api.requests, 'post', fake_post)
    model = AgentVQAOpenAIAPI(
        model='gpt-test',
        api_base='http://localhost:8080/v1/chat/completions',
        key='test-key',
        retry=2,
        wait=0,
        max_tokens=32,
    )
    prediction = model.generate(message=messages, dataset='AgentVQA')
    assert prediction['prediction'] == 'B'
    attempts = prediction['extra_records']['attempts']
    assert [attempt['status'] for attempt in attempts] == ['http_error', 'completed']


def test_completed_failure_marker_is_parsed_once(monkeypatch, catalog):
    from vlmeval.api import AgentVQAOpenAIAPI
    import vlmeval.api.agentvqa as agentvqa_api

    dataset = _dataset(catalog, sample_ids=['GameQA:0'])
    messages = dataset.build_prompt(0)
    calls = []

    def fake_post(url, headers, data, timeout, stream):
        calls.append(headers)
        return _Response(
            json.dumps(
                {
                    'id': 'marker-response',
                    'model': 'returned-model',
                    'choices': [
                        {
                            'message': {'content': 'Failed to obtain answer via API.'},
                            'finish_reason': 'stop',
                        }
                    ],
                }
            )
        )

    monkeypatch.setattr(agentvqa_api.requests, 'post', fake_post)
    model = AgentVQAOpenAIAPI(
        model='gpt-test',
        api_base='http://localhost:8080/v1/chat/completions',
        key='test-key',
        retry=99,
        wait=0,
        max_tokens=32,
    )
    prediction = model.generate(message=messages, dataset='AgentVQA')
    assert len(calls) == 1
    assert prediction['prediction'] == 'Failed to obtain answer via API.'
    assert prediction['extra_records']['attempt_count'] == 1
    assert 'status' not in prediction['extra_records']

    prediction_file = catalog / 'marker.json'
    prediction_file.write_text(
        json.dumps(
            [
                {
                    'index': 'GameQA:0',
                    'prediction': prediction['prediction'],
                    'extra_records': prediction['extra_records'],
                }
            ]
        ),
        encoding='utf-8',
    )
    metrics = dataset.evaluate(str(prediction_file))
    detail = json.loads((catalog / 'marker_results.json').read_text(encoding='utf-8'))
    assert detail[0]['status'] == 'invalid_answer'
    assert metrics['overall']['answered'] == 0
    assert metrics['complete'] is True


def test_completed_failure_prefix_with_json_answer_is_scored(monkeypatch, catalog):
    from vlmeval.api import AgentVQAOpenAIAPI
    import vlmeval.api.agentvqa as agentvqa_api

    dataset = _dataset(catalog, sample_ids=['GameQA:0'])
    messages = dataset.build_prompt(0)
    content = 'Failed to obtain answer: {"answer": "B"}'
    calls = []

    def fake_post(url, headers, data, timeout, stream):
        calls.append(headers)
        return _Response(
            json.dumps(
                {
                    'id': 'prefixed-response',
                    'model': 'returned-model',
                    'choices': [
                        {
                            'message': {'content': content},
                            'finish_reason': 'stop',
                        }
                    ],
                }
            )
        )

    monkeypatch.setattr(agentvqa_api.requests, 'post', fake_post)
    model = AgentVQAOpenAIAPI(
        model='gpt-test',
        api_base='http://localhost:8080/v1/chat/completions',
        key='test-key',
        retry=99,
        wait=0,
        max_tokens=32,
    )
    prediction = model.generate(message=messages, dataset='AgentVQA')
    assert len(calls) == 1
    assert prediction['prediction'] == content

    prediction_file = catalog / 'prefixed.json'
    prediction_file.write_text(
        json.dumps(
            [
                {
                    'index': 'GameQA:0',
                    'prediction': prediction['prediction'],
                    'extra_records': prediction['extra_records'],
                }
            ]
        ),
        encoding='utf-8',
    )
    metrics = dataset.evaluate(str(prediction_file))
    detail = json.loads((catalog / 'prefixed_results.json').read_text(encoding='utf-8'))
    assert detail[0]['status'] == 'ok'
    assert detail[0]['prediction'] == 'B'
    assert metrics['overall|accuracy'] == 1.0


def test_exhausted_transport_failure_is_api_error_not_parsed(monkeypatch, catalog):
    from vlmeval.api import AgentVQAOpenAIAPI
    import vlmeval.api.agentvqa as agentvqa_api

    dataset = _dataset(catalog, sample_ids=['GameQA:0'])
    messages = dataset.build_prompt(0)
    calls = []

    def fake_post(url, headers, data, timeout, stream):
        calls.append(headers)
        response = _Response('{"error": "unavailable"}')
        response.status_code = 503
        return response

    monkeypatch.setattr(agentvqa_api.requests, 'post', fake_post)
    model = AgentVQAOpenAIAPI(
        model='gpt-test',
        api_base='http://localhost:8080/v1/chat/completions',
        key='test-key',
        retry=2,
        wait=0,
        max_tokens=32,
    )
    prediction = model.generate(message=messages, dataset='AgentVQA')
    assert len(calls) == 2
    assert prediction['prediction'] is None
    assert prediction['extra_records']['status'] == 'api_error'
    assert prediction['extra_records']['attempt_count'] == 2
    assert [item['status'] for item in prediction['extra_records']['attempts']] == [
        'http_error',
        'http_error',
    ]

    prediction_file = catalog / 'transport.json'
    prediction_file.write_text(
        json.dumps(
            [
                {
                    'index': 'GameQA:0',
                    'prediction': prediction['prediction'],
                    'extra_records': prediction['extra_records'],
                }
            ]
        ),
        encoding='utf-8',
    )
    metrics = dataset.evaluate(str(prediction_file))
    detail = json.loads((catalog / 'transport_results.json').read_text(encoding='utf-8'))
    assert detail[0]['status'] == 'api_error'
    assert detail[0]['score'] is None
    assert metrics['complete'] is True


def test_resolve_video_uses_preserved_repository_layout(tmp_path, monkeypatch):
    content = b'preserved-layout-video'
    sha = hashlib.sha256(content).hexdigest()
    subset = 'EgoPlan-Bench'
    path = tmp_path / 'media' / subset / f'{sha}.mp4'
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    uri = (
        'hf://datasets/AgentVQA/AgentVQA@29224a4605b0020fb5fca35a8ec93b6300699c85/'
        f'media/{subset}/{sha}.mp4'
    )

    def fail_download(*args, **kwargs):
        raise AssertionError('preserved-layout video should not fall back to the Hub')

    monkeypatch.setattr(agentvqa_module, 'hf_hub_download', fail_download)
    found, audit = agentvqa_module.resolve_video(uri, subset, str(tmp_path), None, REVISION)
    assert found == path
    assert audit['sha256'] == sha


@pytest.mark.parametrize('use_data_root', [False, True])
def test_resolve_video_fallback_uses_frozen_revision(tmp_path, monkeypatch, use_data_root):
    content = b'fallback-video'
    sha = hashlib.sha256(content).hexdigest()
    subset = 'EgoPlan-Bench'
    uri_revision = '63352b852aec9e54c93027ebeea5f623c2d014c3'
    uri = (
        f'hf://datasets/AgentVQA/AgentVQA@{uri_revision}/'
        f'media/{subset}/{sha}.mp4'
    )
    downloaded = tmp_path / 'downloads' / f'{sha}.mp4'
    downloaded.parent.mkdir()
    downloaded.write_bytes(content)
    data_root = tmp_path / 'empty-root' if use_data_root else None
    if data_root is not None:
        data_root.mkdir()
    calls = []

    def fake_download(repo_id, filename, repo_type=None, revision=None):
        calls.append(
            {
                'repo_id': repo_id,
                'filename': filename,
                'repo_type': repo_type,
                'revision': revision,
            }
        )
        return str(downloaded)

    monkeypatch.setattr(agentvqa_module, 'hf_hub_download', fake_download)
    found, audit = agentvqa_module.resolve_video(
        uri, subset, str(data_root) if data_root is not None else None, None, REVISION
    )
    assert found == downloaded
    assert calls == [
        {
            'repo_id': 'AgentVQA/AgentVQA',
            'filename': f'media/{subset}/{sha}.mp4',
            'repo_type': 'dataset',
            'revision': REVISION,
        }
    ]
    assert audit['uri'] == uri
    assert audit['sha256'] == sha


def test_video_frame_sampling_uses_uniform_endpoints(tmp_path):
    import cv2
    import numpy as np

    path = tmp_path / 'video.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (16, 12))
    assert writer.isOpened()
    for index in range(65):
        writer.write(np.full((12, 16, 3), index * 3, dtype=np.uint8))
    writer.release()
    frames, audit = agentvqa_module.sample_frames(path, 32)
    assert len(frames) == 32
    assert audit['indices'][0] == 0 and audit['indices'][-1] == 64
