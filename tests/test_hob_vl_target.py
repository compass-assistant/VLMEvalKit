import hashlib
import io
import json
import pickle
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlmeval.api import base as base_api
from vlmeval.api import hob_vl as hob_api
from vlmeval.api.hob_vl import HobVLGPT4V
from vlmeval.dataset import SUPPORTED_DATASETS
from vlmeval.dataset.hob_vl import HobVL
from vlmeval.dataset.utils.hob_vl import (
    BOOLEAN_OUTPUT_INSTRUCTION,
    IDENTIFICATION_OUTPUT_INSTRUCTION,
    image_hashes,
    logical_call_id,
    paired_metrics,
    parse_answer,
    parse_label,
    prepare_hob_vl_image,
    prepare_prompt,
    prompt_suffix,
    sha256_bytes,
)
from vlmeval.smp import dump, load
from vlmeval.smp.status_report import flatten_summary_metrics


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
        encoding='utf-8',
    )


def _boolean_input(identifier: str, prompt: str, format_name: str = 'symbolic') -> dict:
    return {
        'id': identifier,
        'prompt': prompt,
        'image_path': 'images/synthetic/synthetic_0000.png',
        'format': format_name,
    }


def _boolean_answer(identifier: str, target: str, variant: str, formula: str) -> dict:
    return {
        'id': identifier,
        'target': target,
        'track': 'synthetic',
        'variant': variant,
        'scene_id': 'scene_0',
        'scene_family': 'family_0',
        'formula_family_id': formula,
        'semantic_function_id': 'semantic_0',
        'split': 'evaluation',
        'image_index': 0,
        'scene_target_family_id': 'target_family_0',
        'input': {'image_path': 'images/synthetic/synthetic_0000.png'},
        'audit': {'cohort': 'cohort_0'},
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_release(root: Path) -> None:
    synthetic = root / 'images' / 'synthetic' / 'synthetic_0000.png'
    photo = root / 'images' / 'photos' / 'photo_000.png'
    synthetic.parent.mkdir(parents=True, exist_ok=True)
    photo.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (64, 48), 'white').save(synthetic)
    Image.new('RGB', (48, 64), 'gray').save(photo)

    data = root / 'dataset' / 'hob_vl_v1'
    _write_jsonl(data / 'model_inputs.jsonl', [
        _boolean_input('hob_vl_q_base', 'Is the base formula true?'),
        _boolean_input('hob_vl_q_de_morgan', 'Is the de Morgan formula true?'),
        _boolean_input('hob_vl_q_missing', 'Is the third formula true?'),
    ])
    _write_jsonl(data / 'model_inputs_natural_language.jsonl', [
        _boolean_input(
            'hob_vl_q_base', 'Is the base formula true? (natural language)', 'natural-language'
        ),
        _boolean_input(
            'hob_vl_q_de_morgan',
            'Is the de Morgan formula true? (natural language)',
            'natural-language',
        ),
        _boolean_input(
            'hob_vl_q_missing', 'Is the third formula true? (natural language)', 'natural-language'
        ),
    ])
    _write_jsonl(data / 'dataset.jsonl', [
        _boolean_answer('hob_vl_q_base', 'Yes', 'base', 'formula_0'),
        _boolean_answer('hob_vl_q_de_morgan', 'Yes', 'de_morgan', 'formula_0'),
        _boolean_answer('hob_vl_q_missing', 'No', 'base', 'formula_1'),
    ])

    identification_rows = [
        {
            'id': 'hob_vl_ident_0',
            'prompt': prompt,
            'image_path': 'images/photos/photo_000.png',
            'candidate_labels': ['A', 'AF', 'B'],
            'format': format_name,
        }
        for prompt, format_name in (
            ('Identify the object.', 'identification-symbolic'),
            ('Identify the object (natural language).', 'identification'),
        )
    ]
    _write_jsonl(
        data / 'model_inputs_photo_identification_1000_symbolic.jsonl',
        identification_rows[:1],
    )
    _write_jsonl(
        data / 'model_inputs_photo_identification_1000.json',
        identification_rows[1:],
    )
    (data / 'photo_identification_1000.json').write_text(json.dumps([{
        'id': 'hob_vl_ident_0',
        'task': 'single_object_identification',
        'target': 'AF',
        'input': {
            'image_path': 'images/photos/photo_000.png',
            'candidate_labels': ['A', 'AF', 'B'],
        },
        'audit': {'cohort': 'cohort_0'},
    }]), encoding='utf-8')

    manifest_files = {
        str(path.relative_to(root)).replace('\\', '/'): _sha256_file(path)
        for path in sorted(root.rglob('*'))
        if path.is_file()
    }
    (root / 'release_manifest.json').write_text(
        json.dumps({'files': manifest_files}), encoding='utf-8'
    )


def _prediction_rows(dataset: HobVL, responses: dict) -> list[dict]:
    metadata_fields = (
        'track', 'variant', 'cohort', 'scene_family', 'scene_id',
        'formula_family_id', 'semantic_function_id',
        'scene_target_family_id', 'image_index', 'split',
    )

    def serialized(value):
        if value is None:
            return None
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        item = getattr(value, 'item', None)
        if callable(item) and not isinstance(value, str):
            value = item()
        return value

    rows = []
    for _, row in dataset.data.iterrows():
        identifier = str(row['index'])
        if identifier not in responses:
            continue
        prediction, complete, finish_reason = responses[identifier]
        rows.append({
            'index': identifier,
            'prompt': row['prompt'],
            'prompt_sha256': row['prompt_sha256'],
            'image_path': row['image_path'],
            'target': row['target'],
            'prediction': prediction,
            **{field: serialized(row.get(field)) for field in metadata_fields},
            'extra_records': {
                'status': 'ok',
                'complete': complete,
                'finish_reason': finish_reason,
                'prompt_sha256': row['prompt_sha256'],
                'original_image_sha256': row['original_image_sha256'],
                'prepared_image_sha256': row['prepared_image_sha256'],
            },
        })
    return rows


def _metrics_file(path: Path) -> Path:
    return path.with_name(path.stem + '_metrics.json')


def test_hob_vl_target_aliases_are_registered():
    aliases = set(HobVL.supported_datasets())
    assert aliases == {
        'HobVL_Boolean_Symbolic',
        'HobVL_Boolean_NaturalLanguage',
        'HobVL_Identification_Symbolic',
        'HobVL_Identification_NaturalLanguage',
    }
    assert aliases <= set(SUPPORTED_DATASETS)


def test_hob_vl_target_prompt_and_parser_contract():
    assert prompt_suffix('yes-no') == '\n\n' + BOOLEAN_OUTPUT_INSTRUCTION
    assert prompt_suffix('identification') is None
    assert prompt_suffix('identification', 'answer-only-v1') == (
        '\n\n' + IDENTIFICATION_OUTPUT_INSTRUCTION
    )
    assert prepare_prompt('Prompt.', 'yes-no') == (
        'Prompt.\n\n' + BOOLEAN_OUTPUT_INSTRUCTION
    )

    assert parse_answer(' yes. ') == 'Yes'
    assert parse_answer('NO!') == 'No'
    assert parse_answer('Yes!!') is None
    assert parse_answer('true') is None
    assert parse_answer('Answer: Yes') is None

    candidates = ['A', 'AF', 'B']
    assert parse_label('AF.', candidates) == 'AF'
    assert parse_label('a', candidates) == 'A'
    assert parse_label('AF is visible', candidates) is None


def test_hob_vl_target_paired_metrics_preserve_literal_unpaired_keys():
    symbolic = [
        {'id': 'paired', 'correct': True},
        {'id': 'symbolic_only', 'correct': True},
    ]
    natural_language = [
        {'id': 'paired', 'correct': True},
        {'id': 'natural_language_only', 'correct': False},
    ]

    metrics = paired_metrics(symbolic, natural_language)

    assert metrics['unpaired'] == {
        'symbolic_only_ids': 1,
        'natural_language_only_ids': 1,
    }
    assert 'symbolic' not in metrics['unpaired']
    assert 'natural_language' not in metrics['unpaired']


def test_hob_vl_target_image_preparation(tmp_path):
    small = tmp_path / 'small.png'
    Image.new('RGB', (32, 24), 'white').save(small)
    original = small.read_bytes()
    prepared, mime_type = prepare_hob_vl_image(small)
    assert prepared == original
    assert mime_type == 'image/png'

    large = tmp_path / 'large.png'
    Image.new('RGB', (300, 40), 'blue').save(large)
    prepared, mime_type = prepare_hob_vl_image(large, max_image_edge=32)
    assert mime_type == 'image/png'
    with Image.open(io.BytesIO(prepared)) as image:
        assert image.format == 'PNG'
        assert max(image.size) <= 32


def test_hob_vl_target_native_retry_and_logical_call_id(tmp_path, monkeypatch):
    image_path = tmp_path / 'photo.png'
    Image.new('RGB', (20, 10), 'white').save(image_path)
    call_id = logical_call_id('boolean-symbolic', 'q_base')
    calls = []

    class FakeResponse:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body

        def json(self):
            return self._body

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        if len(calls) == 1:
            return FakeResponse(500, {})
        return FakeResponse(200, {
            'choices': [{'message': {'content': 'Yes'}, 'finish_reason': 'stop'}],
        })

    monkeypatch.setattr(hob_api.requests, 'post', fake_post)
    monkeypatch.setattr(base_api.time, 'sleep', lambda *args, **kwargs: None)
    monkeypatch.setattr(base_api.rd, 'random', lambda: 0.0)

    assert 'generate' not in HobVLGPT4V.__dict__
    model = HobVLGPT4V(
        model='hob-test-model',
        api_base='http://localhost:9999/v1/chat/completions',
        key='test-key',
        retry=2,
        timeout=30,
        verbose=False,
    )
    result = model.generate([
        {'type': 'text', 'value': 'Is the object present?', 'call_id': call_id},
        {'type': 'image', 'value': str(image_path)},
    ])
    assert result['prediction'] == 'Yes'
    assert len(calls) == 2
    assert {kwargs['headers']['x-compassistant-judge-call-id'] for _, kwargs in calls} == {
        call_id,
    }
    history = result['extra_records']['attempt_history']
    assert result['extra_records']['attempt_count'] == 2
    assert [item['status'] for item in history] == ['error', 'ok']
    assert history[0]['http_status'] == 500
    assert history[1]['http_status'] == 200
    assert {item['call_id'] for item in history} == {call_id}


def test_hob_vl_target_completed_failure_sentinel_is_not_regenerated(tmp_path, monkeypatch):
    fail_msg = 'Failed to obtain answer via API.'
    image_path = tmp_path / 'photo.png'
    Image.new('RGB', (20, 10), 'white').save(image_path)
    call_id = logical_call_id('boolean-symbolic', 'q_base')
    calls = []

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                'id': 'response_failure_sentinel',
                'choices': [{
                    'message': {'content': fail_msg},
                    'finish_reason': 'stop',
                }],
            }

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse()

    monkeypatch.setattr(hob_api.requests, 'post', fake_post)
    monkeypatch.setattr(base_api.time, 'sleep', lambda *args, **kwargs: None)
    monkeypatch.setattr(base_api.rd, 'random', lambda: 0.0)

    model = HobVLGPT4V(
        model='hob-test-model',
        api_base='http://localhost:9999/v1/chat/completions',
        key='test-key',
        retry=3,
        timeout=30,
        verbose=False,
    )
    result = model.generate([
        {'type': 'text', 'value': 'Is the object present?', 'call_id': call_id},
        {'type': 'image', 'value': str(image_path)},
    ])

    assert len(calls) == 1
    assert result['prediction'] == fail_msg
    assert result['extra_records']['status'] == 'ok'
    assert result['extra_records']['complete'] is True
    assert result['extra_records']['finish_reason'] == 'stop'
    assert result['extra_records']['attempt_count'] == 1


def test_hob_vl_target_completed_text_survives_checkpoint_pickle_roundtrip():
    completed = hob_api._CompletedText('Yes', 'Failed to obtain answer via API.')

    restored = pickle.loads(pickle.dumps(completed))

    assert type(restored) is hob_api._CompletedText
    assert restored == 'Yes'
    assert 'Failed to obtain answer via API.' not in restored
    assert 'es' in restored


def test_hob_vl_target_exhausted_requests_retain_failure_metadata(tmp_path, monkeypatch):
    fail_msg = 'Failed to obtain answer via API.'
    image_path = tmp_path / 'photo.png'
    Image.new('RGB', (20, 10), 'white').save(image_path)
    call_id = logical_call_id('boolean-symbolic', 'q_base')
    calls = []

    class FakeResponse:
        status_code = 503

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse()

    monkeypatch.setattr(hob_api.requests, 'post', fake_post)
    monkeypatch.setattr(base_api.time, 'sleep', lambda *args, **kwargs: None)
    monkeypatch.setattr(base_api.rd, 'random', lambda: 0.0)

    model = HobVLGPT4V(
        model='hob-test-model',
        api_base='http://localhost:9999/v1/chat/completions',
        key='test-key',
        retry=2,
        timeout=30,
        verbose=False,
    )
    result = model.generate([
        {'type': 'text', 'value': 'Is the object present?', 'call_id': call_id},
        {'type': 'image', 'value': str(image_path)},
    ])

    assert len(calls) == 2
    assert result['prediction'] == fail_msg
    extra = result['extra_records']
    assert extra['status'] == 'error'
    assert extra['http_status'] == 503
    assert extra['error'] == 'http_error'
    assert extra['error_type'] == 'HTTPStatusError'
    assert extra['call_id'] == call_id
    assert extra['attempt_count'] == 2
    assert [item['attempt'] for item in extra['attempt_history']] == [1, 2]
    assert {item['http_status'] for item in extra['attempt_history']} == {503}
    json.dumps(result, ensure_ascii=False)


@pytest.mark.parametrize(
    'choice',
    [
        {'finish_reason': 'stop'},
        {'message': None, 'finish_reason': 'stop'},
        {'message': {'content': [
            {'type': 'text', 'text': 'Yes'},
            {'type': 'text'},
        ]}, 'finish_reason': 'stop'},
        {'message': {'content': [
            {'type': 'text', 'text': 'Yes'},
            {'type': 'text', 'text': None},
        ]}, 'finish_reason': 'stop'},
    ],
    ids=['missing-message', 'null-message', 'missing-text', 'null-text'],
)
def test_hob_vl_target_malformed_provider_shapes_use_error_path(
    tmp_path, monkeypatch, choice
):
    image_path = tmp_path / 'photo.png'
    Image.new('RGB', (20, 10), 'white').save(image_path)
    call_id = logical_call_id('boolean-symbolic', 'q_base')
    calls = []

    class FakeResponse:
        status_code = 200

        def json(self):
            return {'id': 'response_malformed', 'choices': [choice]}

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse()

    monkeypatch.setattr(hob_api.requests, 'post', fake_post)
    monkeypatch.setattr(base_api.time, 'sleep', lambda *args, **kwargs: None)
    monkeypatch.setattr(base_api.rd, 'random', lambda: 0.0)

    model = HobVLGPT4V(
        model='hob-test-model',
        api_base='http://localhost:9999/v1/chat/completions',
        key='test-key',
        retry=2,
        timeout=30,
        verbose=False,
    )
    result = model.generate([
        {'type': 'text', 'value': 'Is the object present?', 'call_id': call_id},
        {'type': 'image', 'value': str(image_path)},
    ])

    assert len(calls) == 2
    assert result['prediction'] == model.fail_msg
    extra = result['extra_records']
    assert extra['status'] == 'error'
    assert extra['error'] == 'ValueError'
    assert extra['complete'] is False
    assert extra['call_id'] == call_id
    assert extra['attempt_count'] == 2
    assert [item['status'] for item in extra['attempt_history']] == ['error', 'error']
    assert extra['prompt_sha256']
    assert extra['prepared_image_sha256']
    json.dumps(result, ensure_ascii=False)


@pytest.mark.parametrize(
    ('message', 'expected_reason'),
    [
        ({'content': ''}, 'empty_output'),
        ({'content': None, 'reasoning_content': 'internal reasoning'}, 'empty_output'),
        ({'content': '', 'refusal': True}, 'refusal'),
    ],
    ids=['empty', 'reasoning-only', 'refused'],
)
def test_hob_vl_target_completed_nonanswers_are_not_regenerated(
    tmp_path, monkeypatch, message, expected_reason
):
    image_path = tmp_path / 'photo.png'
    Image.new('RGB', (20, 10), 'white').save(image_path)
    call_id = logical_call_id('boolean-symbolic', 'q_base')
    calls = []

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                'id': 'response_empty',
                'choices': [{'message': message, 'finish_reason': 'stop'}],
            }

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse()

    monkeypatch.setattr(hob_api.requests, 'post', fake_post)
    monkeypatch.setattr(base_api.time, 'sleep', lambda *args, **kwargs: None)
    monkeypatch.setattr(base_api.rd, 'random', lambda: 0.0)

    model = HobVLGPT4V(
        model='hob-test-model',
        api_base='http://localhost:9999/v1/chat/completions',
        key='test-key',
        retry=3,
        timeout=30,
        verbose=False,
    )
    result = model.generate([
        {'type': 'text', 'value': 'Is the object present?', 'call_id': call_id},
        {'type': 'image', 'value': str(image_path)},
    ])

    assert len(calls) == 1
    assert result['prediction'] == ''
    assert json.dumps(result['prediction']) == '""'
    assert result['extra_records']['complete'] is False
    assert result['extra_records']['finish_reason'] == expected_reason


def test_hob_vl_target_existing_release_file_is_hash_checked(tmp_path, monkeypatch):
    _write_release(tmp_path)
    inputs = tmp_path / 'dataset/hob_vl_v1/model_inputs.jsonl'
    inputs.write_text(inputs.read_text(encoding='utf-8') + '\n', encoding='utf-8')
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')

    with pytest.raises(ValueError, match='release hash mismatch'):
        HobVL(
            dataset='HobVL_Boolean_Symbolic',
            data_root=str(tmp_path),
            allow_partial=True,
            validate_files=True,
        )


def test_hob_vl_target_nonpartial_manifest_requires_frozen_digest(tmp_path, monkeypatch):
    from vlmeval.dataset import hob_vl as hob_dataset

    assert hob_dataset.FROZEN_RELEASE_MANIFEST_SHA256 == (
        '4c88f40de73e6f288ef491805f24840487c6156f4bb14db76ed820868baf453c'
    )
    _write_release(tmp_path)
    manifest_path = tmp_path / 'release_manifest.json'
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')

    with pytest.raises(ValueError, match='release manifest hash mismatch'):
        HobVL(
            dataset='HobVL_Boolean_Symbolic',
            data_root=str(tmp_path),
            allow_partial=False,
            validate_files=True,
        )

    manifest_digest = _sha256_file(manifest_path)
    monkeypatch.setattr(
        hob_dataset, 'FROZEN_RELEASE_MANIFEST_SHA256', manifest_digest
    )
    replaced = json.loads(manifest_path.read_text(encoding='utf-8'))
    replaced['files']['dataset/hob_vl_v1/model_inputs.jsonl'] = '0' * 64
    manifest_path.write_text(json.dumps(replaced), encoding='utf-8')

    with pytest.raises(ValueError, match='release manifest hash mismatch'):
        HobVL(
            dataset='HobVL_Boolean_Symbolic',
            data_root=str(tmp_path),
            allow_partial=False,
            validate_files=True,
        )


def test_hob_vl_target_nonpartial_validation_cannot_be_disabled(tmp_path):
    with pytest.raises(ValueError, match='validate_files=False'):
        HobVL(
            dataset='HobVL_Boolean_Symbolic',
            data_root=str(tmp_path),
            allow_partial=False,
            validate_files=False,
        )


def test_hob_vl_target_missing_manifest_is_downloaded_then_reloaded(tmp_path, monkeypatch):
    from vlmeval.dataset import hob_vl as hob_dataset

    payload = json.dumps({'files': {}})
    expected_sha256 = hashlib.sha256(payload.encode('utf-8')).hexdigest()

    def fake_download(url, destination, expected_sha256=None):
        assert expected_sha256 == hashlib.sha256(payload.encode('utf-8')).hexdigest()
        assert url.endswith('/release_manifest.json')
        destination.write_text(payload, encoding='utf-8')

    monkeypatch.delenv('HOB_VL_NO_DOWNLOAD', raising=False)
    monkeypatch.setattr(hob_dataset, '_download_file', fake_download)
    manifest = hob_dataset._ensure_release_manifest(tmp_path, expected_sha256)
    assert manifest == {'files': {}}


def test_hob_vl_target_loader_and_evaluation_denominators(tmp_path, monkeypatch):
    _write_release(tmp_path)
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')
    monkeypatch.setenv('PRED_FORMAT', 'json')
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    ids = ['hob_vl_q_de_morgan', 'hob_vl_q_base', 'hob_vl_q_missing']

    dataset = HobVL(
        dataset='HobVL_Boolean_Symbolic',
        data_root=str(tmp_path),
        sample_ids=ids,
        allow_partial=True,
        validate_files=True,
    )
    assert list(dataset.data['index']) == ids
    assert dataset.data.iloc[0]['prompt'].endswith('\n\n' + BOOLEAN_OUTPUT_INSTRUCTION)
    built = dataset.build_prompt(0)
    assert built[0] == {
        'type': 'text',
        'value': dataset.data.iloc[0]['prompt'],
        'call_id': logical_call_id('boolean-symbolic', 'hob_vl_q_de_morgan'),
    }
    assert built[1]['value'] == str(tmp_path / 'images/synthetic/synthetic_0000.png')

    prediction_file = tmp_path / 'predictions.json'
    prediction_file.write_text(json.dumps(_prediction_rows(dataset, {
        'hob_vl_q_base': ('Yes', True, 'stop'),
        'hob_vl_q_de_morgan': ('maybe', True, 'stop'),
    })), encoding='utf-8')

    with pytest.raises(RuntimeError, match='evaluation is incomplete'):
        dataset.evaluate(prediction_file)
    summary = json.loads(_metrics_file(prediction_file).read_text(encoding='utf-8'))
    assert summary['overall'] == {
        'total': 3,
        'correct': 1,
        'accuracy': pytest.approx(1 / 3),
        'invalid': 1,
        'errors': 1,
        'valid': 1,
    }
    assert summary['complete'] is False
    assert summary['status'] == 'incomplete'
    assert summary['pending_rows'] == 1
    assert summary['remaining_rows'] == 1
    assert summary['equivalent_pairs']['complete_pairs'] == 1
    assert summary['equivalent_pairs']['valid_pair_conflict_rate'] is None
    assert HobVL.report_primary_metric(summary) == {}
    assert HobVL.report_primary_metric(flatten_summary_metrics(summary)) == {}

    details = {
        row['index']: row
        for row in json.loads(
            prediction_file.with_name('predictions_results.json').read_text(encoding='utf-8')
        )
    }
    assert details['hob_vl_q_de_morgan']['status'] == 'invalid'
    assert details['hob_vl_q_missing']['status'] == 'error'
    assert details['hob_vl_q_missing']['complete'] is False


def test_hob_vl_target_complete_invalid_answers_publish_zero_accuracy(tmp_path, monkeypatch):
    _write_release(tmp_path)
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')
    monkeypatch.setenv('PRED_FORMAT', 'json')
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    dataset = HobVL(
        dataset='HobVL_Boolean_Symbolic',
        data_root=str(tmp_path),
        sample_ids=['hob_vl_q_base'],
        allow_partial=True,
        validate_files=True,
    )
    prediction_file = tmp_path / 'empty.json'
    prediction_file.write_text(json.dumps(_prediction_rows(dataset, {
        'hob_vl_q_base': ('', False, 'empty_output'),
    })), encoding='utf-8')

    summary = dataset.evaluate(prediction_file)
    assert summary['complete'] is True
    assert summary['overall'] == {
        'total': 1,
        'correct': 0,
        'accuracy': 0.0,
        'invalid': 1,
        'errors': 0,
        'valid': 0,
    }
    assert HobVL.report_primary_metric(summary) == {'Accuracy': 0.0}


def test_hob_vl_target_native_paired_aggregation(tmp_path, monkeypatch):
    _write_release(tmp_path)
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')
    monkeypatch.setenv('PRED_FORMAT', 'json')
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    sample_ids = ['hob_vl_q_base', 'hob_vl_q_de_morgan']
    symbolic = HobVL(
        dataset='HobVL_Boolean_Symbolic',
        data_root=str(tmp_path),
        sample_ids=sample_ids,
        allow_partial=True,
        validate_files=True,
    )
    natural_language = HobVL(
        dataset='HobVL_Boolean_NaturalLanguage',
        data_root=str(tmp_path),
        sample_ids=sample_ids,
        allow_partial=True,
        validate_files=True,
        aggregate_pairs=['boolean'],
        aggregate_sample_ids={
            'HobVL_Boolean_Symbolic': sample_ids,
            'HobVL_Boolean_NaturalLanguage': sample_ids,
        },
    )
    symbolic_file = tmp_path / 'model_HobVL_Boolean_Symbolic.json'
    symbolic_file.write_text(json.dumps(_prediction_rows(symbolic, {
        'hob_vl_q_base': ('Yes', True, 'stop'),
        'hob_vl_q_de_morgan': ('Yes', True, 'stop'),
    })), encoding='utf-8')
    natural_file = tmp_path / 'model_HobVL_Boolean_NaturalLanguage.json'
    natural_file.write_text(json.dumps(_prediction_rows(natural_language, {
        'hob_vl_q_base': ('Yes', True, 'stop'),
        'hob_vl_q_de_morgan': ('Yes', True, 'stop'),
    })), encoding='utf-8')

    summary = natural_language.evaluate(natural_file)

    assert summary['paired']['boolean']['paired_rows'] == 2
    assert summary['paired']['boolean']['both_correct'] == 2
    assert summary['paired']['boolean']['paired_accuracy'] == {
        'symbolic': 1.0,
        'natural_language': 1.0,
    }


def test_hob_vl_target_native_paired_aggregation_rejects_pending_sibling(
    tmp_path, monkeypatch
):
    _write_release(tmp_path)
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')
    monkeypatch.setenv('PRED_FORMAT', 'json')
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    sample_ids = ['hob_vl_q_base', 'hob_vl_q_de_morgan']
    symbolic = HobVL(
        dataset='HobVL_Boolean_Symbolic',
        data_root=str(tmp_path),
        sample_ids=sample_ids,
        allow_partial=True,
        validate_files=True,
    )
    natural_language = HobVL(
        dataset='HobVL_Boolean_NaturalLanguage',
        data_root=str(tmp_path),
        sample_ids=sample_ids,
        allow_partial=True,
        validate_files=True,
        aggregate_pairs=['boolean'],
        aggregate_sample_ids={
            'HobVL_Boolean_Symbolic': sample_ids,
            'HobVL_Boolean_NaturalLanguage': sample_ids,
        },
    )
    symbolic_rows = _prediction_rows(symbolic, {
        'hob_vl_q_base': ('Yes', True, 'stop'),
        'hob_vl_q_de_morgan': ('Yes', True, 'stop'),
    })
    symbolic_rows[0]['extra_records'].pop('complete')
    symbolic_file = tmp_path / 'model_HobVL_Boolean_Symbolic.json'
    symbolic_file.write_text(json.dumps(symbolic_rows), encoding='utf-8')
    natural_file = tmp_path / 'model_HobVL_Boolean_NaturalLanguage.json'
    natural_file.write_text(json.dumps(_prediction_rows(natural_language, {
        'hob_vl_q_base': ('Yes', True, 'stop'),
        'hob_vl_q_de_morgan': ('Yes', True, 'stop'),
    })), encoding='utf-8')

    with pytest.raises(RuntimeError, match=(
        'evaluation is incomplete.*requires settled rows in every condition'
    )):
        natural_language.evaluate(natural_file)
    summary = json.loads(
        natural_file.with_name('model_HobVL_Boolean_NaturalLanguage_metrics.json')
        .read_text(encoding='utf-8')
    )
    assert summary['complete'] is False
    assert summary['status'] == 'incomplete'
    assert summary['paired_status'] == 'withheld'
    assert 'paired' not in summary


def test_hob_vl_target_native_paired_aggregation_rejects_absent_sibling_row(
    tmp_path, monkeypatch
):
    _write_release(tmp_path)
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')
    monkeypatch.setenv('PRED_FORMAT', 'json')
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    sample_ids = ['hob_vl_q_base', 'hob_vl_q_de_morgan']
    symbolic = HobVL(
        dataset='HobVL_Boolean_Symbolic',
        data_root=str(tmp_path),
        sample_ids=sample_ids,
        allow_partial=True,
        validate_files=True,
    )
    natural_language = HobVL(
        dataset='HobVL_Boolean_NaturalLanguage',
        data_root=str(tmp_path),
        sample_ids=sample_ids,
        allow_partial=True,
        validate_files=True,
        aggregate_pairs=['boolean'],
        aggregate_sample_ids={
            'HobVL_Boolean_Symbolic': sample_ids,
            'HobVL_Boolean_NaturalLanguage': sample_ids,
        },
    )
    symbolic_file = tmp_path / 'model_HobVL_Boolean_Symbolic.json'
    symbolic_file.write_text(json.dumps(_prediction_rows(symbolic, {
        'hob_vl_q_base': ('Yes', True, 'stop'),
    })), encoding='utf-8')
    natural_file = tmp_path / 'model_HobVL_Boolean_NaturalLanguage.json'
    natural_file.write_text(json.dumps(_prediction_rows(natural_language, {
        'hob_vl_q_base': ('Yes', True, 'stop'),
        'hob_vl_q_de_morgan': ('Yes', True, 'stop'),
    })), encoding='utf-8')

    with pytest.raises(RuntimeError, match=(
        'evaluation is incomplete.*requires settled rows in every condition'
    )):
        natural_language.evaluate(natural_file)
    summary = json.loads(
        natural_file.with_name('model_HobVL_Boolean_NaturalLanguage_metrics.json')
        .read_text(encoding='utf-8')
    )
    assert summary['complete'] is False
    assert summary['paired_status'] == 'withheld'
    assert 'paired' not in summary
    assert 'HobVL_Boolean_Symbolic: 1 pending' in summary['paired_error']
    assert 'hob_vl_q_de_morgan' in summary['paired_error']


def test_hob_vl_target_native_paired_aggregation_defaults_to_complete_alias(
    tmp_path, monkeypatch
):
    _write_release(tmp_path)
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')
    monkeypatch.setenv('PRED_FORMAT', 'json')
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    sample_ids = ['hob_vl_q_base', 'hob_vl_q_de_morgan']
    symbolic = HobVL(
        dataset='HobVL_Boolean_Symbolic',
        data_root=str(tmp_path),
        sample_ids=sample_ids,
        allow_partial=True,
        validate_files=True,
    )
    natural_language = HobVL(
        dataset='HobVL_Boolean_NaturalLanguage',
        data_root=str(tmp_path),
        sample_ids=sample_ids,
        allow_partial=True,
        validate_files=True,
        aggregate_pairs=['boolean'],
    )
    symbolic_file = tmp_path / 'model_HobVL_Boolean_Symbolic.json'
    symbolic_file.write_text(json.dumps(_prediction_rows(symbolic, {
        'hob_vl_q_base': ('Yes', True, 'stop'),
        'hob_vl_q_de_morgan': ('Yes', True, 'stop'),
    })), encoding='utf-8')
    natural_file = tmp_path / 'model_HobVL_Boolean_NaturalLanguage.json'
    natural_file.write_text(json.dumps(_prediction_rows(natural_language, {
        'hob_vl_q_base': ('Yes', True, 'stop'),
        'hob_vl_q_de_morgan': ('Yes', True, 'stop'),
    })), encoding='utf-8')

    with pytest.raises(RuntimeError, match=(
        'evaluation is incomplete.*requires settled rows in every condition'
    )):
        natural_language.evaluate(natural_file)
    summary = json.loads(
        natural_file.with_name('model_HobVL_Boolean_NaturalLanguage_metrics.json')
        .read_text(encoding='utf-8')
    )
    assert summary['paired_status'] == 'withheld'
    assert 'HobVL_Boolean_Symbolic: 1 pending' in summary['paired_error']
    assert 'hob_vl_q_missing' in summary['paired_error']


@pytest.mark.parametrize('prediction_format', ['xlsx', 'tsv', 'json'])
def test_hob_vl_target_native_prediction_serialization_roundtrip(
    tmp_path, monkeypatch, prediction_format
):
    _write_release(tmp_path)
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')
    monkeypatch.setenv('PRED_FORMAT', prediction_format)
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    dataset = HobVL(
        dataset='HobVL_Boolean_Symbolic',
        data_root=str(tmp_path),
        sample_ids=['hob_vl_q_base'],
        allow_partial=True,
        validate_files=True,
    )
    rows = _prediction_rows(dataset, {'hob_vl_q_base': ('Yes', True, 'stop')})
    rows[0]['prediction'] = {
        'prediction': rows[0]['prediction'],
        'extra_records': rows[0].pop('extra_records'),
    }
    prediction_file = tmp_path / f'roundtrip.{prediction_format}'
    dump(pd.DataFrame(rows), str(prediction_file))

    summary = dataset.evaluate(str(prediction_file))

    assert summary['complete'] is True
    assert summary['overall']['correct'] == 1
    detail_table = load(str(prediction_file.with_name(
        f'roundtrip_results.{prediction_format}'
    )))
    detail = (detail_table.iloc[0] if hasattr(detail_table, 'iloc')
              else detail_table[0])
    assert detail['prediction'] == 'Yes'
    expected_prompt_sha256 = rows[0]['prediction']['extra_records']['prompt_sha256']
    assert detail['prompt_sha256'] == expected_prompt_sha256


def test_hob_vl_target_provider_mapping_text_is_not_decoded_as_a_record(
    tmp_path, monkeypatch
):
    _write_release(tmp_path)
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')
    monkeypatch.setenv('PRED_FORMAT', 'json')
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    dataset = HobVL(
        dataset='HobVL_Boolean_Symbolic',
        data_root=str(tmp_path),
        sample_ids=['hob_vl_q_base'],
        allow_partial=True,
        validate_files=True,
    )
    answer = "{'prediction': 'Yes', 'extra_records': {}}"
    prediction_file = tmp_path / 'mapping_answer.json'
    prediction_file.write_text(json.dumps(_prediction_rows(dataset, {
        'hob_vl_q_base': (answer, True, 'stop'),
    })), encoding='utf-8')

    summary = dataset.evaluate(prediction_file)

    assert summary['complete'] is True
    assert summary['overall']['correct'] == 0
    detail = json.loads(
        prediction_file.with_name('mapping_answer_results.json').read_text(encoding='utf-8')
    )[0]
    assert detail['response'] == answer
    assert detail['status'] == 'invalid'


def test_hob_vl_target_identification_loader_and_complete_metric(tmp_path, monkeypatch):
    _write_release(tmp_path)
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')
    monkeypatch.setenv('PRED_FORMAT', 'json')
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    dataset = HobVL(
        dataset='HobVL_Identification_Symbolic',
        data_root=str(tmp_path),
        allow_partial=True,
        validate_files=True,
    )
    assert list(dataset.data['index']) == ['hob_vl_ident_0']
    assert json.loads(dataset.data.iloc[0]['candidates']) == ['A', 'AF', 'B']
    prediction_file = tmp_path / 'identification.json'
    prediction_file.write_text(json.dumps(_prediction_rows(dataset, {
        'hob_vl_ident_0': ('AF.', True, 'stop'),
    })), encoding='utf-8')

    summary = dataset.evaluate(prediction_file)
    assert summary['complete'] is True
    assert summary['overall']['correct'] == 1
    assert summary['overall']['errors'] == 0
    assert HobVL.report_primary_metric(summary) == {'Accuracy': 1.0}
    assert HobVL.report_primary_metric(flatten_summary_metrics(summary)) == {'Accuracy': 1.0}


def test_hob_vl_target_truncation_remains_unscorable(tmp_path, monkeypatch):
    _write_release(tmp_path)
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')
    monkeypatch.setenv('PRED_FORMAT', 'json')
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    dataset = HobVL(
        dataset='HobVL_Boolean_Symbolic',
        data_root=str(tmp_path),
        sample_ids=['hob_vl_q_base'],
        allow_partial=True,
        validate_files=True,
    )
    prediction_file = tmp_path / 'truncated.json'
    prediction_file.write_text(json.dumps(_prediction_rows(dataset, {
        'hob_vl_q_base': ('Ye', False, 'length'),
    })), encoding='utf-8')

    with pytest.raises(RuntimeError, match='evaluation is incomplete'):
        dataset.evaluate(prediction_file)
    summary = json.loads(_metrics_file(prediction_file).read_text(encoding='utf-8'))
    assert summary['overall']['errors'] == 1
    detail = json.loads(
        prediction_file.with_name('truncated_results.json').read_text(encoding='utf-8')
    )[0]
    assert detail['finish_reason'] == 'length'
    assert detail['error'] == 'truncated_output'


def test_hob_vl_target_missing_completion_evidence_is_unscorable(tmp_path, monkeypatch):
    _write_release(tmp_path)
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')
    monkeypatch.setenv('PRED_FORMAT', 'json')
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    dataset = HobVL(
        dataset='HobVL_Boolean_Symbolic',
        data_root=str(tmp_path),
        sample_ids=['hob_vl_q_base'],
        allow_partial=True,
        validate_files=True,
    )
    rows = _prediction_rows(dataset, {'hob_vl_q_base': ('Yes', True, 'stop')})
    rows[0]['extra_records'].pop('complete')
    prediction_file = tmp_path / 'missing_completion.json'
    prediction_file.write_text(json.dumps(rows), encoding='utf-8')

    with pytest.raises(RuntimeError, match='evaluation is incomplete'):
        dataset.evaluate(prediction_file)
    summary = json.loads(_metrics_file(prediction_file).read_text(encoding='utf-8'))
    assert summary['overall']['errors'] == 1
    detail = json.loads(
        prediction_file.with_name('missing_completion_results.json').read_text(encoding='utf-8')
    )[0]
    assert detail['status'] == 'error'
    assert detail['error'] == 'missing_completion_evidence'


def test_hob_vl_target_saved_inference_hashes_are_required_and_checked(tmp_path, monkeypatch):
    _write_release(tmp_path)
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')
    monkeypatch.setenv('PRED_FORMAT', 'json')
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    dataset = HobVL(
        dataset='HobVL_Boolean_Symbolic',
        data_root=str(tmp_path),
        sample_ids=['hob_vl_q_base'],
        allow_partial=True,
        validate_files=True,
    )
    rows = _prediction_rows(dataset, {'hob_vl_q_base': ('Yes', True, 'stop')})
    original_hashes = {
        key: rows[0]['extra_records'][key]
        for key in ('prompt_sha256', 'original_image_sha256', 'prepared_image_sha256')
    }

    missing = json.loads(json.dumps(rows))
    missing[0]['extra_records'].pop('prepared_image_sha256')
    missing_file = tmp_path / 'missing_evidence.json'
    missing_file.write_text(json.dumps(missing), encoding='utf-8')
    with pytest.raises(ValueError, match='lacks inference-time prepared_image_sha256'):
        dataset.evaluate(missing_file)

    changed = json.loads(json.dumps(rows))
    changed[0]['extra_records']['original_image_sha256'] = '0' * 64
    changed_file = tmp_path / 'changed_evidence.json'
    changed_file.write_text(json.dumps(changed), encoding='utf-8')
    with pytest.raises(ValueError, match='does not match the loaded original image'):
        dataset.evaluate(changed_file)

    image_path = tmp_path / 'images/synthetic/synthetic_0000.png'
    Image.new('RGB', (65, 49), 'black').save(image_path)
    current_file = tmp_path / 'current_image.json'
    current_file.write_text(json.dumps(rows), encoding='utf-8')
    with pytest.raises(ValueError, match='original image changed since inference'):
        dataset.evaluate(current_file)
    assert len(original_hashes['prompt_sha256']) == 64


def test_hob_vl_target_prediction_target_and_metadata_are_required(tmp_path, monkeypatch):
    _write_release(tmp_path)
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')
    monkeypatch.setenv('PRED_FORMAT', 'json')
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    dataset = HobVL(
        dataset='HobVL_Boolean_Symbolic',
        data_root=str(tmp_path),
        sample_ids=['hob_vl_q_base'],
        allow_partial=True,
        validate_files=True,
    )
    rows = _prediction_rows(dataset, {'hob_vl_q_base': ('Yes', True, 'stop')})

    numeric = json.loads(json.dumps(rows))
    numeric[0]['image_index'] = 0.0
    numeric_file = tmp_path / 'numeric_metadata.json'
    numeric_file.write_text(json.dumps(numeric), encoding='utf-8')
    assert dataset.evaluate(numeric_file)['overall']['correct'] == 1

    missing_target = json.loads(json.dumps(rows))
    missing_target[0].pop('target')
    target_file = tmp_path / 'missing_target.json'
    target_file.write_text(json.dumps(missing_target), encoding='utf-8')
    with pytest.raises(ValueError, match='lacks saved target'):
        dataset.evaluate(target_file)

    missing_metadata = json.loads(json.dumps(rows))
    missing_metadata[0].pop('image_index')
    metadata_file = tmp_path / 'missing_metadata.json'
    metadata_file.write_text(json.dumps(missing_metadata), encoding='utf-8')
    with pytest.raises(ValueError, match='lacks metadata field image_index'):
        dataset.evaluate(metadata_file)

    changed_index = json.loads(json.dumps(rows))
    changed_index[0]['image_index'] = 1
    changed_file = tmp_path / 'changed_image_index.json'
    changed_file.write_text(json.dumps(changed_index), encoding='utf-8')
    with pytest.raises(ValueError, match='image_index does not match loaded data'):
        dataset.evaluate(changed_file)


def test_hob_vl_target_unexpected_prediction_ids_are_rejected(tmp_path, monkeypatch):
    _write_release(tmp_path)
    monkeypatch.setenv('HOB_VL_NO_DOWNLOAD', '1')
    monkeypatch.setenv('PRED_FORMAT', 'json')
    monkeypatch.setenv('EVAL_FORMAT', 'json')
    dataset = HobVL(
        dataset='HobVL_Boolean_Symbolic',
        data_root=str(tmp_path),
        sample_ids=['hob_vl_q_base'],
        allow_partial=True,
        validate_files=True,
    )
    rows = _prediction_rows(dataset, {'hob_vl_q_base': ('Yes', True, 'stop')})
    unexpected = json.loads(json.dumps(rows[0]))
    unexpected['index'] = 'hob_vl_q_de_morgan'
    rows.append(unexpected)
    prediction_file = tmp_path / 'unexpected.json'
    prediction_file.write_text(json.dumps(rows), encoding='utf-8')

    with pytest.raises(ValueError, match='Unexpected prediction indices'):
        dataset.evaluate(prediction_file)


def test_hob_vl_target_adapter_preserves_generation_controls(tmp_path, monkeypatch):
    image_path = tmp_path / 'photo.png'
    Image.new('RGB', (20, 10), 'white').save(image_path)
    captured = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                'choices': [{
                    'message': {'content': 'Yes'},
                    'finish_reason': 'stop',
                }],
            }

    def fake_post(url, **kwargs):
        captured.update(kwargs)
        return FakeResponse()

    monkeypatch.setattr(hob_api.requests, 'post', fake_post)
    monkeypatch.setattr(base_api.time, 'sleep', lambda *args, **kwargs: None)
    monkeypatch.setattr(base_api.rd, 'random', lambda: 0.0)

    model = HobVLGPT4V(
        model='hob-test-model',
        api_base='http://localhost:9999/v1/chat/completions',
        key='test-key',
        retry=1,
        timeout=30,
        max_tokens=77,
        temperature=0.25,
        reasoning_effort='high',
        thinking={'type': 'enabled'},
        top_p=0.9,
        verbose=False,
    )
    prompt = 'Is the object present?'
    result = model.generate([
        {'type': 'text', 'value': prompt, 'call_id': logical_call_id('boolean-symbolic', 'q')},
        {'type': 'image', 'value': str(image_path)},
    ])
    payload = json.loads(captured['data'])
    assert payload['max_tokens'] == 77
    assert payload['temperature'] == 0.25
    assert payload['reasoning_effort'] == 'high'
    assert payload['thinking'] == {'type': 'enabled'}
    assert 'top_p' not in payload
    hashes = image_hashes(image_path)
    assert result['extra_records']['prompt_sha256'] == sha256_bytes(prompt.encode('utf-8'))
    assert result['extra_records']['original_image_sha256'] == hashes['original_sha256']
    assert result['extra_records']['prepared_image_sha256'] == hashes['prepared_sha256']
    assert model._request_options({
        'max_tokens': 64,
        'temperature': 0.0,
        'top_p': 0.1,
        'reasoning_effort': 'low',
    }) == (64, {'temperature': 0.0, 'reasoning_effort': 'low'})
    assert model._request_options({'max_tokens': 64, 'reasoning_effort': 'low'}) == (
        64, {'reasoning_effort': 'low'}
    )
    defaults = HobVLGPT4V(
        model='hob-test-model',
        api_base='http://localhost:9999/v1/chat/completions',
        key='test-key',
        retry=1,
        timeout=30,
        verbose=False,
    )
    assert defaults._request_options({}) == (4096, {})
