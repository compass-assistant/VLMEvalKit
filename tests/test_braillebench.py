import base64
import io
import json
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from PIL import Image

from vlmeval.api import BrailleBenchAPI
from vlmeval.dataset import BrailleBench, SUPPORTED_DATASETS, build_dataset
from vlmeval.dataset.braillebench import (
    DEFAULT_PROMPT,
    METRIC_KEYS,
    evaluate_ocr_records,
    extract_prediction,
)
from vlmeval.inference import infer_data_api
from vlmeval.smp import dump, get_intermediate_file_path, load


def _write_dataset(root, labels):
    image_root = root / 'braillebench'
    image_root.mkdir(parents=True)
    for record in labels:
        Image.new('RGB', (4, 4)).save(root / record['image_path'])
    labels_file = root / 'labels.jsonl'
    labels_file.write_text(
        ''.join(json.dumps(record) + '\n' for record in labels), encoding='utf-8')
    return labels_file


def _labels():
    return [
        {'id': 7, 'image_path': 'braillebench/a.png', 'ground_truth': 'one', 'grade': 1},
        {'id': 3, 'image_path': 'braillebench/b.png', 'ground_truth': 'two', 'grade': 1},
        {'id': 9, 'image_path': 'braillebench/c.png', 'ground_truth': 'three', 'grade': 2},
        {'id': 1, 'image_path': 'braillebench/d.png', 'ground_truth': 'four', 'grade': 2},
    ]


def test_loader_order_subset_and_image_first_prompt(tmp_path):
    _write_dataset(tmp_path, _labels())
    subset = tmp_path / 'subset.json'
    subset.write_text(json.dumps(['9', '3']), encoding='utf-8')

    dataset = BrailleBench(
        data_root=str(tmp_path), sample_ids_file=str(subset), validate_full=False)

    assert dataset.data['index'].tolist() == ['9', '3']
    assert dataset.data['grade'].tolist() == [2, 1]
    assert dataset.build_prompt(0) == [
        {'type': 'image', 'value': str(tmp_path / 'braillebench/c.png'), 'sample_id': '9'},
        {'type': 'text', 'value': DEFAULT_PROMPT},
    ]
    assert DEFAULT_PROMPT == 'Identify the Braille cells and translate them into plain text.'


def test_loader_rejects_missing_and_extra_images(tmp_path):
    _write_dataset(tmp_path, _labels())
    (tmp_path / 'braillebench/a.png').unlink()
    with pytest.raises(ValueError, match='image set mismatch'):
        BrailleBench(data_root=str(tmp_path), validate_full=False)

    Image.new('RGB', (4, 4)).save(tmp_path / 'braillebench/extra.png')
    with pytest.raises(ValueError, match='image set mismatch'):
        BrailleBench(data_root=str(tmp_path), validate_full=False)


def test_full_load_verifies_official_labels_digest(tmp_path):
    _write_dataset(tmp_path, _labels())
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        BrailleBench(data_root=str(tmp_path), validate_full=True)
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        BrailleBench(labels_file=str(tmp_path / 'labels.jsonl'), validate_full=True)


def test_prediction_parser_uses_earliest_marker():
    assert extract_prediction('  #### braille text  ') == 'braille text'
    assert extract_prediction('prefix #### first #### second') == 'first #### second'
    assert extract_prediction('plain text') == 'plain text'
    assert extract_prediction('   ') == ''


def test_official_scorer_preserves_literal_keys_and_denominator():
    metrics = evaluate_ocr_records([
        {'truth': 'Hello', 'predicted': 'Hello'},
        {'truth': 'world', 'predicted': ''},
    ])
    assert tuple(metrics) == METRIC_KEYS
    assert metrics['samples'] == 2
    assert metrics['exact_match'] == 0.5
    assert metrics['normalized_exact_match'] == 0.5
    assert metrics['character_accuracy'] == pytest.approx(1 - 5 / 10)
    assert 0.0 <= metrics['chrf'] <= 100.0
    with pytest.raises(ValueError, match='No records'):
        evaluate_ocr_records([])


def test_evaluate_grade_partitions_and_empty_response(tmp_path, monkeypatch):
    _write_dataset(tmp_path, _labels())
    dataset = BrailleBench(data_root=str(tmp_path), validate_full=False)
    predictions = pd.DataFrame({
        'index': ['7', '3', '9', '1'],
        'prediction': ['one', '#### two', 'Failed to obtain answer via API.', ''],
    })
    prediction_file = tmp_path / 'predictions.json'
    dump(predictions, str(prediction_file))
    monkeypatch.setenv('PRED_FORMAT', 'json')

    metrics = dataset.evaluate(str(prediction_file))

    assert tuple(metrics) == METRIC_KEYS + ('Grade 1', 'Grade 2')
    assert metrics['samples'] == 4
    assert metrics['Grade 1']['samples'] == 2
    assert metrics['Grade 2']['samples'] == 2
    assert metrics['exact_match'] == 0.5
    detail_file = get_intermediate_file_path(str(prediction_file), '_results')
    score_file = get_intermediate_file_path(str(prediction_file), '_score', 'json')
    assert detail_file == str(tmp_path / 'predictions_results.json')
    assert score_file == str(tmp_path / 'predictions_score.json')
    detail = load(detail_file)
    assert [row['eval_pred'] for row in detail] == [
        'one', 'two', 'Failed to obtain answer via API.', '']
    assert [row['eval_score'] for row in detail] == [1.0, 1.0, 0.0, 0.0]
    assert load(score_file)['samples'] == 4


def test_registry_and_build_dataset(tmp_path):
    _write_dataset(tmp_path, _labels())
    assert 'BrailleBench' in SUPPORTED_DATASETS
    dataset = build_dataset('BrailleBench', data_root=str(tmp_path), validate_full=False)
    assert isinstance(dataset, BrailleBench)
    assert len(dataset) == 4


def test_inference_forces_official_prompt(tmp_path):
    _write_dataset(tmp_path, _labels()[:1])
    dataset = BrailleBench(data_root=str(tmp_path), validate_full=False)

    class CustomPromptModel:
        is_api = True

        def use_custom_prompt(self, dataset_name):
            return True

        def build_prompt(self, line, dataset):
            raise AssertionError('The official BrailleBench prompt must not be replaced')

        def generate(self, message, dataset):
            assert [item['type'] for item in message] == ['image', 'text']
            assert message[0]['sample_id'] == '7'
            assert message[1]['value'] == DEFAULT_PROMPT
            return '####one'

    result = infer_data_api(
        model=CustomPromptModel(),
        work_dir=str(tmp_path),
        model_name='test-model',
        dataset=dataset,
        api_nproc=1,
    )
    assert result == {'7': '####one'}


def _chat_response(content, status=200):
    response = Mock(status_code=status, headers={}, text=json.dumps({
        'choices': [{'message': {'content': content}}],
    }))
    return response


def test_api_wrapper_accepts_empty_and_exhausts_native_requests():
    api = BrailleBenchAPI(
        model='test-model',
        api_base='http://provider.invalid/v1/chat/completions',
        key='test-key',
        retry=2,
        wait=0,
        timeout=1,
        max_tokens=1024,
        verbose=False,
    )
    with patch(
        'vlmeval.api.braillebench.requests.post',
        side_effect=[_chat_response(''), _chat_response('#### braille')],
    ) as post:
        assert api.generate('first') == ''
        assert api.generate('second') == '#### braille'
        payload = json.loads(post.call_args_list[0].kwargs['data'])
        assert set(payload) == {'model', 'messages', 'temperature', 'max_tokens'}
        assert payload['temperature'] == 0
        assert payload['max_tokens'] == 1024
        assert post.call_args_list[0].kwargs['headers']['x-compassistant-judge-call-id'] == (
            'braillebench:unknown:0:0')

    with patch(
        'vlmeval.api.braillebench.requests.post',
        side_effect=[_chat_response('', status=500), _chat_response('', status=500)],
    ) as post:
        with pytest.raises(RuntimeError, match='exhausted 2 attempts'):
            api.generate('third')
        assert post.call_count == 2


def test_api_wrapper_preserves_injected_transport_for_ernie(monkeypatch):
    monkeypatch.setenv('BOYUE', '1')
    monkeypatch.setenv('BOYUE_API_BASE', 'http://boyue.invalid/v1/chat/completions')
    monkeypatch.setenv('BOYUE_API_KEY', 'boyue-key')
    api = BrailleBenchAPI(
        model='ernie-4.5-vl',
        api_base='http://provider.invalid/v1/chat/completions',
        key='test-key',
        retry=1,
        wait=0,
        timeout=1,
        max_tokens=1024,
        verbose=False,
    )
    with patch(
        'vlmeval.api.braillebench.requests.post',
        return_value=_chat_response('#### braille'),
    ) as post:
        assert api.generate('probe') == '#### braille'

    assert post.call_args.args == ('http://provider.invalid/v1/chat/completions',)
    assert post.call_args.kwargs['headers']['Authorization'] == 'Bearer test-key'
    assert json.loads(post.call_args.kwargs['data'])['model'] == 'ernie-4.5-vl'


def test_api_wrapper_accepts_failure_looking_content_once(tmp_path):
    api = BrailleBenchAPI(
        model='test-model',
        api_base='http://provider.invalid/v1/chat/completions',
        key='test-key',
        retry=2,
        wait=0,
        timeout=1,
        max_tokens=1024,
        verbose=False,
    )
    content = 'Failed to obtain answer via API.'
    with patch(
        'vlmeval.api.braillebench.requests.post',
        return_value=_chat_response(content),
    ) as post:
        assert api.generate('content') == content
        assert post.call_count == 1


def test_api_wrapper_preserves_rgb_pixels_and_sample_call_id(tmp_path):
    image_path = tmp_path / 'sample132a.png'
    Image.new('RGBA', (4, 5), (255, 0, 0, 128)).save(image_path)
    api = BrailleBenchAPI(
        model='test-model',
        api_base='http://provider.invalid/v1/chat/completions',
        key='test-key',
        retry=1,
        wait=0,
        timeout=1,
        max_tokens=1024,
        img_detail='high',
        verbose=False,
    )
    message = [
        {'type': 'image', 'value': str(image_path), 'sample_id': '1321'},
        {'type': 'text', 'value': DEFAULT_PROMPT},
    ]
    with patch(
        'vlmeval.api.braillebench.requests.post',
        return_value=_chat_response('#### braille'),
    ) as post:
        assert api.generate(message) == '#### braille'

    request = post.call_args.kwargs
    assert request['headers']['x-compassistant-judge-call-id'] == 'braillebench:1321:0:0'
    payload = json.loads(request['data'])
    image_url = payload['messages'][0]['content'][0]['image_url']
    assert image_url['detail'] == 'high'
    prefix, encoded = image_url['url'].split(',', 1)
    assert prefix == 'data:image/png;base64'
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as decoded:
        assert decoded.mode == 'RGB'
        assert decoded.size == (4, 5)
