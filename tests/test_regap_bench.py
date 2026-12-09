import base64
import io
import json
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from vlmeval.api.regap import ReGapOpenAI
from vlmeval.dataset import build_dataset
from vlmeval.dataset.regap_bench import PROMPT_TEMPLATES
from vlmeval.dataset.utils.regap_bench import (
    extract_choice_from_output,
    extract_count_from_output,
    extract_list_from_output,
    logical_call_id,
    normalize_choice_label,
)
from vlmeval.smp import dump
from vlmeval.smp.file import INFER_FAIL_MSG


def _png_bytes(color):
    with io.BytesIO() as output:
        Image.new('RGB', (8, 8), color).save(output, format='PNG')
        return output.getvalue()


def _write_shape_fixture(root: Path) -> None:
    image_columns = ('image_plain', 'image_numbering', 'image_shading', 'image_grid')
    rows = []
    for scene_id, answer in enumerate((4, 7)):
        row = {
            'question': 'How many parallelograms are there?',
            'answer': answer,
            'info': {'grid_dimensions': [5, 3], 'total_shape_count': 15},
        }
        for column in image_columns:
            row[column] = {
                'bytes': _png_bytes((scene_id * 40 + len(column), 20, 30)),
                'path': f'{column}.png',
            }
        rows.append(row)
    target = root / 'ReGap-Bench' / 'shape_counting' / 'test-00000-of-00001.parquet'
    target.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(target, index=False)


def _dataset(tmp_path, monkeypatch):
    _write_shape_fixture(tmp_path)
    monkeypatch.setenv('LMUData', str(tmp_path))
    return build_dataset('regap_shape_counting_test', validate_protocol=False)


def test_regap_extractors_match_pinned_rules():
    assert extract_count_from_output('<answer>7</answer>') == 7
    assert extract_count_from_output('<answer>0</answer>') == 0
    assert extract_count_from_output('') == -1
    assert extract_count_from_output('<answer>3</answer> then <answer>7</answer>') == 7
    assert extract_list_from_output('<answer>[3, 1, 2, 4]</answer>') == [3, 1, 2, 4]
    assert extract_list_from_output('<answer>```json\n[2, 4]\n```</answer>') == [2, 4]
    assert extract_list_from_output('no array here') is None
    assert extract_choice_from_output('<answer>B</answer>') == 'B'
    assert normalize_choice_label('(C)') == 'C'
    assert extract_choice_from_output('The answer is A') == 'A'
    assert extract_choice_from_output('no option here') is None


def test_regap_dataset_expands_conditions_and_uses_exact_prompt(tmp_path, monkeypatch):
    dataset = _dataset(tmp_path, monkeypatch)
    assert len(dataset) == 8
    assert dataset.data['setting'].drop_duplicates().tolist() == [
        'images_plain',
        'images_number',
        'images_shading',
        'images_grid',
    ]
    messages = dataset.build_prompt(dataset.data.iloc[0])
    expected = PROMPT_TEMPLATES['shape_counting'].format(
        question='How many parallelograms are there?'
    )
    assert messages[0]['type'] == 'text'
    assert messages[0]['value'] == expected
    assert messages[0]['call_id'] == logical_call_id(dataset.data.iloc[0]['index'])
    assert messages[1]['type'] == 'image'
    expected_image = base64.b64decode(dataset.data.iloc[0]['image'])
    assert Path(messages[1]['value']).read_bytes() == expected_image
    assert 'Answer the question using a single word or phrase.' not in messages[0]['value']


def test_regap_evaluate_counts_all_samples_and_writes_details(tmp_path, monkeypatch):
    dataset = _dataset(tmp_path, monkeypatch)
    predictions = dataset.data[['index', 'answer']].copy()
    predictions['prediction'] = [
        f'<answer>{json.loads(answer)}</answer>' for answer in predictions['answer']
    ]
    predictions.loc[predictions.index[0], 'prediction'] = '<answer>999</answer>'
    eval_file = tmp_path / 'predictions.json'
    dump(predictions[['index', 'prediction']], str(eval_file))

    metrics = dataset.evaluate(str(eval_file))
    conditions = {entry['setting']: entry for entry in metrics['conditions']}
    assert conditions['images_plain']['total_evaluated'] == 2
    assert conditions['images_plain']['correct_predictions'] == 1
    assert conditions['images_plain']['accuracy_percentage'] == 50.0
    details_file = tmp_path / 'predictions_regap_details.json'
    payload = json.loads(details_file.read_text())
    assert len(payload['items']) == 8
    assert set(payload['items'][0]) >= {
        'sample_id',
        'raw_model_output',
        'prompt',
        'answer',
        'extracted_prediction',
        'ground_truth',
        'is_correct',
    }


def test_regap_evaluate_passes_raw_output_to_extractor_once(tmp_path, monkeypatch):
    dataset = _dataset(tmp_path, monkeypatch)
    inner = json.dumps({
        'output': '<answer>7</answer>',
        'answer': '<answer>3</answer>',
    })
    raw_output = json.dumps({'raw_model_output': inner})
    predictions = dataset.data[['index']].copy()
    predictions['prediction'] = raw_output
    eval_file = tmp_path / 'nested_predictions.json'
    dump(predictions[['index', 'prediction']], str(eval_file))

    metrics = dataset.evaluate(str(eval_file))
    details = json.loads((tmp_path / 'nested_predictions_regap_details.json').read_text())
    plain = next(
        entry for entry in metrics['conditions'] if entry['setting'] == 'images_plain'
    )

    assert plain['correct_predictions'] == 0
    assert all(item['raw_model_output'] == raw_output for item in details['items'])
    assert all(item['prediction'] == raw_output for item in details['items'])
    assert all(item['extracted_prediction'] == 3 for item in details['items'])


def test_regap_evaluate_scores_completed_outputs_containing_failure_phrases(
    tmp_path, monkeypatch
):
    dataset = _dataset(tmp_path, monkeypatch)
    predictions = dataset.data[['index']].copy()
    predictions['prediction'] = [
        'Completed response: Failed to obtain answer via API. <answer>4</answer>'
    ] + [INFER_FAIL_MSG] * 7
    eval_file = tmp_path / 'phrase_predictions.json'
    dump(predictions[['index', 'prediction']], str(eval_file))

    metrics = dataset.evaluate(str(eval_file))
    plain = next(
        entry for entry in metrics['conditions'] if entry['setting'] == 'images_plain'
    )
    assert plain['total_evaluated'] == 2
    assert plain['correct_predictions'] == 1
    details = json.loads((tmp_path / 'phrase_predictions_regap_details.json').read_text())
    assert details['items'][0]['raw_model_output'] == predictions['prediction'][0]
    assert details['items'][0]['extracted_prediction'] == 4
    assert details['items'][1]['extracted_prediction'] == -1


def test_regap_report_hooks_preserve_completed_text_and_run_errors(
    tmp_path, monkeypatch
):
    dataset = _dataset(tmp_path, monkeypatch)
    predictions = dataset.data[['index']].copy()
    predictions['prediction'] = (
        'Completed response: Failed to obtain answer via API. <answer>4</answer>'
    )
    eval_file = tmp_path / 'report_predictions.json'
    dump(predictions[['index', 'prediction']], str(eval_file))

    assert dataset.report_infer_err(eval_file) == dict(failed=0, total=8)
    assert dataset.report_judge_err(eval_file, total_samples=8) == dict(failed=0, total=8)
    assert dataset.report_judge_err(
        eval_file,
        total_samples=8,
        error_message='Native evaluation failed.',
    ) == dict(failed=8, total=8)


@pytest.mark.parametrize('suffix', ['xlsx', 'tsv'])
def test_regap_evaluate_restores_blank_spreadsheet_predictions(
    tmp_path, monkeypatch, suffix
):
    dataset = _dataset(tmp_path, monkeypatch)
    blank_id = dataset.data.loc[0, 'index']
    predictions = dataset.data[['index', 'answer']].copy()
    predictions['prediction'] = [
        f'<answer>{json.loads(answer)}</answer>' for answer in predictions['answer']
    ]
    predictions.loc[predictions['index'] == blank_id, 'prediction'] = ''
    eval_file = tmp_path / f'blank_predictions.{suffix}'
    dump(predictions[['index', 'prediction']], str(eval_file))

    metrics = dataset.evaluate(str(eval_file))
    plain = next(
        entry for entry in metrics['conditions'] if entry['setting'] == 'images_plain'
    )
    assert plain['total_evaluated'] == 2
    assert plain['correct_predictions'] == 1
    assert plain['accuracy_percentage'] == 50.0

    details_text = (tmp_path / 'blank_predictions_regap_details.json').read_text()
    details = json.loads(
        details_text,
        parse_constant=lambda token: pytest.fail(
            f'nonstandard JSON constant in details: {token}'
        ),
    )
    blank_item = next(item for item in details['items'] if item['sample_id'] == blank_id)
    assert blank_item['raw_model_output'] == ''
    assert blank_item['prediction'] == ''
    assert blank_item['extracted_prediction'] == -1
    assert blank_item['is_correct'] is False


class _Response:
    status_code = 200

    def __init__(self, content, finish_reason='stop'):
        self._content = content
        self._finish_reason = finish_reason

    def json(self):
        return {
            'choices': [
                {
                    'message': {'content': self._content},
                    'finish_reason': self._finish_reason,
                }
            ]
        }


def test_regap_openai_payload_is_text_first_and_omits_optional_fields(
    tmp_path, monkeypatch
):
    image_path = tmp_path / 'scene.png'
    image_path.write_bytes(_png_bytes((10, 20, 30)))
    calls = []
    call_id = logical_call_id('regap_shape_counting_test/images_plain/0')

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _Response('<answer>7</answer>')

    monkeypatch.setattr('vlmeval.api.regap.requests.post', fake_post)
    model = ReGapOpenAI(
        model='parity-model',
        api_base='http://example.test/v1/chat/completions',
        key='test-key',
        retry=1,
        temperature=1.0,
        timeout=5,
        verbose=False,
    )
    model_input = [
        dict(type='text', value='Count the shapes.', call_id=call_id),
        dict(type='image', value=str(image_path)),
    ]
    output = model.generate(
        model_input
    )

    assert output == '<answer>7</answer>'
    assert len(calls) == 1
    payload = json.loads(calls[0][1]['data'])
    assert set(payload) == {'model', 'messages', 'temperature'}
    assert payload['temperature'] == 1.0
    assert calls[0][1]['headers']['x-compassistant-judge-call-id'] == call_id
    content = payload['messages'][0]['content']
    assert content[0] == {'type': 'text', 'text': 'Count the shapes.'}
    assert content[1]['type'] == 'image_url'
    assert set(content[1]['image_url']) == {'url'}


def test_regap_openai_preserves_injected_transport_for_ernie(
    tmp_path, monkeypatch
):
    image_path = tmp_path / 'scene.png'
    image_path.write_bytes(_png_bytes((10, 20, 30)))
    calls = []
    call_id = logical_call_id('regap_shape_counting_test/images_plain/0')
    injected_api_base = 'http://injected.test/v1/chat/completions'

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _Response('<answer>7</answer>')

    monkeypatch.setattr('vlmeval.api.regap.requests.post', fake_post)
    monkeypatch.setenv('BOYUE', '1')
    monkeypatch.setenv('BOYUE_API_BASE', 'http://boyue.test/v1/chat/completions')
    monkeypatch.setenv('BOYUE_API_KEY', 'boyue-key')
    monkeypatch.setenv('BAIDU_API_KEY', 'baidu-key')
    model = ReGapOpenAI(
        model='ernie-4.5-parity',
        api_base=injected_api_base,
        key='injected-key',
        retry=1,
        temperature=1.0,
        timeout=5,
        verbose=False,
    )
    model_input = [
        dict(type='text', value='Count the shapes.', call_id=call_id),
        dict(type='image', value=str(image_path)),
    ]
    output = model.generate(model_input)

    assert model.api_base == injected_api_base
    assert model.key == 'injected-key'
    assert output == '<answer>7</answer>'
    assert len(calls) == 1
    assert calls[0][0] == injected_api_base
    assert calls[0][1]['headers']['Authorization'] == 'Bearer injected-key'
    payload = json.loads(calls[0][1]['data'])
    assert payload['model'] == 'ernie-4.5-parity'


def test_regap_openai_rejects_split_think_for_direct_native_launch(
    tmp_path, monkeypatch
):
    monkeypatch.setenv('SPLIT_THINK', '1')
    with pytest.raises(ValueError, match='SPLIT_THINK'):
        ReGapOpenAI(
            model='parity-model',
            api_base='http://example.test/v1/chat/completions',
            key='test-key',
            retry=1,
            temperature=1.0,
            timeout=5,
            verbose=False,
        )

    monkeypatch.setenv('SPLIT_THINK', '')
    model = ReGapOpenAI(
        model='parity-model',
        api_base='http://example.test/v1/chat/completions',
        key='test-key',
        retry=1,
        temperature=1.0,
        timeout=5,
        verbose=False,
    )
    image_path = tmp_path / 'scene.png'
    image_path.write_bytes(_png_bytes((10, 20, 30)))
    model_input = [
        dict(
            type='text',
            value='Count the shapes.',
            call_id=logical_call_id('regap_shape_counting_test/images_plain/0'),
        ),
        dict(type='image', value=str(image_path)),
    ]
    monkeypatch.setenv('SPLIT_THINK', '1')
    with pytest.raises(ValueError, match='SPLIT_THINK'):
        model.generate(model_input)
    with pytest.raises(ValueError, match='SPLIT_THINK'):
        model.generate_inner(model_input)


def test_regap_openai_retains_native_transport_fallback_when_omitted(monkeypatch):
    monkeypatch.delenv('BOYUE', raising=False)
    monkeypatch.setenv(
        'OPENAI_API_BASE', 'http://native-fallback.test/v1/chat/completions'
    )
    monkeypatch.setenv('OPENAI_API_KEY', 'native-fallback-key')
    model = ReGapOpenAI(
        model='parity-model',
        retry=1,
        temperature=1.0,
        timeout=5,
        verbose=False,
    )

    assert model.api_base == 'http://native-fallback.test/v1/chat/completions'
    assert model.key == 'native-fallback-key'


def test_regap_openai_forwards_explicit_request_fields(tmp_path, monkeypatch):
    image_path = tmp_path / 'scene.png'
    image_path.write_bytes(_png_bytes((10, 20, 30)))
    calls = []
    call_id = logical_call_id('regap_shape_counting_test/images_plain/0')

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _Response('<answer>7</answer>')

    monkeypatch.setattr('vlmeval.api.regap.requests.post', fake_post)
    model = ReGapOpenAI(
        model='parity-model',
        api_base='http://example.test/v1/chat/completions',
        key='test-key',
        retry=1,
        temperature=1.0,
        timeout=5,
        verbose=False,
        max_completion_tokens=321,
        top_p=0.9,
    )
    model_input = [
        dict(type='text', value='Count the shapes.', call_id=call_id),
        dict(type='image', value=str(image_path)),
    ]
    assert model.generate(model_input) == '<answer>7</answer>'
    payload = json.loads(calls[0][1]['data'])
    assert payload['max_completion_tokens'] == 321
    assert payload['top_p'] == 0.9
    assert set(payload) == {
        'model', 'messages', 'temperature', 'max_completion_tokens', 'top_p'
    }


def test_regap_openai_rejects_benchmark_controlled_request_fields():
    with pytest.raises(ValueError, match='benchmark-controlled'):
        ReGapOpenAI(
            model='parity-model',
            api_base='http://example.test/v1/chat/completions',
            key='test-key',
            retry=1,
            timeout=5,
            verbose=False,
            messages=[],
        )


def test_regap_openai_preserves_completed_empty_and_filtered_responses(
    tmp_path, monkeypatch
):
    image_path = tmp_path / 'scene.png'
    image_path.write_bytes(_png_bytes((10, 20, 30)))
    responses = iter((
        _Response(None),
        _Response('partial <answer>7</answer>', 'content_filter'),
    ))
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return next(responses)

    monkeypatch.setattr('vlmeval.api.regap.requests.post', fake_post)
    model = ReGapOpenAI(
        model='parity-model',
        api_base='http://example.test/v1/chat/completions',
        key='test-key',
        retry=99,
        temperature=1.0,
        timeout=5,
        verbose=False,
    )
    model_input = [
        dict(
            type='text',
            value='Count the shapes.',
            call_id=logical_call_id('regap_shape_counting_test/images_plain/0'),
        ),
        dict(type='image', value=str(image_path)),
    ]

    assert model.generate(model_input) == ''
    assert model.generate(model_input) == 'The response was filtered'
    assert len(calls) == 2
    assert all(
        call[1]['headers']['x-compassistant-judge-call-id']
        == model_input[0]['call_id']
        for call in calls
    )


def test_regap_openai_does_not_retry_completed_failure_phrase(
    tmp_path, monkeypatch
):
    image_path = tmp_path / 'scene.png'
    image_path.write_bytes(_png_bytes((10, 20, 30)))
    completed = 'Completed response: Failed to obtain answer via API. <answer>7</answer>'
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _Response(completed)

    monkeypatch.setattr('vlmeval.api.regap.requests.post', fake_post)
    model = ReGapOpenAI(
        model='parity-model',
        api_base='http://example.test/v1/chat/completions',
        key='test-key',
        retry=2,
        temperature=1.0,
        timeout=5,
        verbose=False,
    )
    model_input = [
        dict(
            type='text',
            value='Count the shapes.',
            call_id=logical_call_id('regap_shape_counting_test/images_plain/0'),
        ),
        dict(type='image', value=str(image_path)),
    ]

    assert model.generate(model_input) == completed
    assert len(calls) == 1


def test_regap_openai_rejects_temperature_override_before_provider_call(
    tmp_path, monkeypatch
):
    image_path = tmp_path / 'scene.png'
    image_path.write_bytes(_png_bytes((10, 20, 30)))
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _Response('<answer>7</answer>')

    monkeypatch.setattr('vlmeval.api.regap.requests.post', fake_post)
    with pytest.raises(ValueError, match='temperature'):
        ReGapOpenAI(
            model='parity-model',
            api_base='http://example.test/v1/chat/completions',
            key='test-key',
            retry=1,
            temperature=0.5,
            timeout=5,
            verbose=False,
        )

    model = ReGapOpenAI(
        model='parity-model',
        api_base='http://example.test/v1/chat/completions',
        key='test-key',
        retry=1,
        temperature=1.0,
        timeout=5,
        verbose=False,
    )
    model_input = [
        dict(
            type='text',
            value='Count the shapes.',
            call_id=logical_call_id('regap_shape_counting_test/images_plain/0'),
        ),
        dict(type='image', value=str(image_path)),
    ]
    with pytest.raises(ValueError, match='temperature'):
        model.generate_inner(model_input, temperature=0.5)
    model.temperature = 0.5
    with pytest.raises(ValueError, match='temperature'):
        model.generate_inner(model_input)
    assert calls == []


def test_regap_openai_rejects_max_tokens_and_names_supported_field(
    tmp_path, monkeypatch
):
    image_path = tmp_path / 'scene.png'
    image_path.write_bytes(_png_bytes((10, 20, 30)))
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _Response('<answer>7</answer>')

    monkeypatch.setattr('vlmeval.api.regap.requests.post', fake_post)
    with pytest.raises(ValueError, match='max_completion_tokens'):
        ReGapOpenAI(
            model='parity-model',
            api_base='http://example.test/v1/chat/completions',
            key='test-key',
            retry=1,
            temperature=1.0,
            timeout=5,
            verbose=False,
            max_tokens=256,
        )

    model = ReGapOpenAI(
        model='parity-model',
        api_base='http://example.test/v1/chat/completions',
        key='test-key',
        retry=1,
        temperature=1.0,
        timeout=5,
        verbose=False,
    )
    model_input = [
        dict(
            type='text',
            value='Count the shapes.',
            call_id=logical_call_id('regap_shape_counting_test/images_plain/0'),
        ),
        dict(type='image', value=str(image_path)),
    ]
    with pytest.raises(ValueError, match='max_completion_tokens'):
        model.generate_inner(model_input, max_tokens=256)
    assert calls == []

    ret_code, answer, _ = model.generate_inner(model_input, max_completion_tokens=64)
    assert ret_code == 0
    assert answer == '<answer>7</answer>'
    payload = json.loads(calls[0][1]['data'])
    assert payload['max_completion_tokens'] == 64
