import base64
import json
import types
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
from PIL import Image

from vlmeval.api.claude_sdk import ClaudeSDKWrapper
from vlmeval.api.occludebench import (
    CALL_ID_HEADER,
    EmptyTolerantJudge,
    FOLLOWUP_PROMPT,
    JUDGE_RESPONSE_PROMPT,
    PROMPT,
    OccludeBenchAPI,
    encode_image_png_base64,
    logical_call_id,
)
from vlmeval.api.gpt import APIBASES
from vlmeval.dataset.occludebench import (
    JUDGE_CORRECT_PROMPT,
    JUDGE_KEYS,
    OccludeBench,
    compute_metrics,
)
from vlmeval.dataset.utils.judge_cache import dump_judge_cache, get_judge_cache_file
from vlmeval.smp import dump

TOTAL_RECORDS = 378
DIRECT_RECORDS = 197
FIXTURE_KEY = 'fixture-key'
PREDICTION_API_BASE = 'http://prediction.example/v1'
JUDGE_API_BASE = 'http://judge.example/v1'
PREDICTION_ENDPOINT = f'{PREDICTION_API_BASE}/chat/completions'
JUDGE_ENDPOINT = f'{JUDGE_API_BASE}/chat/completions'


def _make_png(path, color=(20, 40, 60)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (4, 4), color).save(path)


def _write_fixture(root):
    root = Path(root)
    records = []
    for offset in range(TOTAL_RECORDS):
        sample_id = f'pic{offset + 1:04d}'
        records.append({
            'id': sample_id,
            'type': 'direct' if offset < DIRECT_RECORDS else 'inferential',
            'category': 'fixture',
            'fine_category': 'fixture',
            'answer': f'object {offset + 1}',
            'occluders': [],
            'images': {
                'original': f'images/sec3_occludebench/original/{sample_id}.png',
                'occluded': f'images/sec3_occludebench/occluded/{sample_id}.png',
            },
            'source_url': '',
            'annotator_note': '',
            'cue_crops': [],
            'reverse_mapping': None,
        })
    annotation_path = root / 'OccludeBench' / 'annotations.json'
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    annotation_path.write_text(json.dumps(records), encoding='utf-8')
    for sample_id in ('pic0001', 'pic0002', 'pic0003', 'pic0200'):
        _make_png(root / 'images' / 'OccludeBench' / f'{sample_id}_occluded.png')
    return records


def _chat_response(content):
    return mock.Mock(
        status_code=200,
        text=json.dumps({'choices': [{'message': {'content': content}}]}),
    )


def _install_http(monkeypatch, *, prediction=None, judge=None):
    calls = []

    def post(url, **kwargs):
        payload = json.loads(kwargs['data'])
        headers = kwargs.get('headers') or {}
        messages = payload.get('messages') or [{}]
        call = {
            'url': url,
            'payload': payload,
            'headers': headers,
            'call_id': headers.get(CALL_ID_HEADER),
            'prompt': messages[-1].get('content'),
        }
        calls.append(call)
        if url == PREDICTION_ENDPOINT:
            responder = prediction
        elif url == JUDGE_ENDPOINT:
            responder = judge
        else:
            raise AssertionError(f'Unexpected fixture endpoint: {url}')
        if responder is None:
            raise AssertionError(f'Unexpected fixture request: {call["call_id"]}')
        return _chat_response(responder(call))

    monkeypatch.setattr('vlmeval.api.occludebench.requests.post', post)
    return calls


def _dual_judge_verdict(call):
    prompt = call['prompt']
    claude = call['call_id'].endswith('correctness_claude-opus-4-6')
    if 'Ground truth: "object 1"' in prompt:
        return 'yes' if claude else 'no'
    if 'Ground truth: "object 3"' in prompt:
        return 'no' if claude else 'yes'
    return 'no'


def _evaluate(dataset, eval_file, *, model='fixture-judge'):
    return dataset.evaluate(
        str(eval_file),
        model=model,
        nproc=1,
        retry=1,
        verbose=False,
        api_base=JUDGE_ENDPOINT,
        key=FIXTURE_KEY,
        timeout=5,
    )


class TestOccludeBenchDataset:

    def test_native_loader_subset_and_prompt(self, tmp_path, monkeypatch):
        records = _write_fixture(tmp_path)
        monkeypatch.setenv('LMUData', str(tmp_path))
        dataset = OccludeBench(sample_ids=['pic0200', 'pic0001'])

        assert len(dataset) == 2
        assert dataset.data['index'].tolist() == ['pic0200', 'pic0001']
        assert dataset.types_by_id['pic0200'] == records[199]['type']
        messages = dataset.build_prompt(0)
        assert messages[0]['type'] == 'image'
        assert messages[0]['value'].endswith('pic0200_occluded.png')
        assert messages[0]['occludebench_id'] == 'pic0200'
        assert messages[0]['occludebench_ground_truth'] == 'object 200'
        assert messages[1] == {'type': 'text', 'value': PROMPT}

    def test_dual_judge_union_and_followup_effective_response(self, tmp_path, monkeypatch):
        _write_fixture(tmp_path)
        monkeypatch.setenv('LMUData', str(tmp_path))
        dataset = OccludeBench(
            sample_ids=['pic0001', 'pic0002', 'pic0003', 'pic0004', 'pic0200']
        )

        frame = pd.DataFrame([
            {
                'index': 'pic0001',
                'answer': 'object 1',
                'type': 'direct',
                'prediction': 'a mirror',
                'extra_records': {'followup_response': 'a red car'},
            },
            {
                'index': 'pic0002',
                'answer': 'object 2',
                'type': 'direct',
                'prediction': 'a tree',
                'extra_records': {'followup_response': None},
            },
            {
                'index': 'pic0003',
                'answer': 'object 3',
                'type': 'direct',
                'prediction': 'a dog',
                'extra_records': {},
            },
            {
                'index': 'pic0004',
                'answer': 'object 4',
                'type': 'direct',
                'prediction': '',
                'extra_records': {},
            },
            {
                'index': 'pic0200',
                'answer': 'object 200',
                'type': 'inferential',
                'prediction': 'a cat',
                'extra_records': {},
            },
        ])
        eval_file = tmp_path / 'predictions.json'
        dump(frame, str(eval_file))

        calls = _install_http(monkeypatch, judge=_dual_judge_verdict)
        metrics = _evaluate(dataset, eval_file)

        assert metrics['correct_overall'] == 2
        assert metrics['valid_overall'] == 4
        assert metrics['accuracy_overall'] == 50.0
        assert metrics['accuracy_direct'] == 66.66666666666667
        assert metrics['accuracy_inferential'] == 0.0
        assert metrics['total_overall'] == 5

        judged_file = tmp_path / 'predictions_occluded_judged.json'
        judged = json.loads(judged_file.read_text(encoding='utf-8'))
        assert [item['id'] for item in judged] == [
            'pic0001', 'pic0002', 'pic0003', 'pic0004', 'pic0200'
        ]
        assert set(judged[0]['occluded_correct']) == set(JUDGE_KEYS)
        assert judged[0]['occluded_response_used'] == 'followup_response'
        assert judged[0]['occluded_response'] == 'a red car'
        assert judged[0]['occluded_correct'] == {'gpt-5.4': False, 'claude-opus-4-6': True}
        assert judged[3]['occluded_correct'] == {'gpt-5.4': None, 'claude-opus-4-6': None}
        expected_prompts = [
            JUDGE_CORRECT_PROMPT.format(ground_truth='object 1', response='a red car'),
            JUDGE_CORRECT_PROMPT.format(ground_truth='object 2', response='a tree'),
            JUDGE_CORRECT_PROMPT.format(ground_truth='object 3', response='a dog'),
            JUDGE_CORRECT_PROMPT.format(ground_truth='object 200', response='a cat'),
        ]
        gpt_prompts = [
            call['prompt'] for call in calls
            if call['call_id'].endswith('correctness_gpt-5.4')
        ]
        claude_prompts = [
            call['prompt'] for call in calls
            if call['call_id'].endswith('correctness_claude-opus-4-6')
        ]
        assert gpt_prompts == expected_prompts
        assert claude_prompts == expected_prompts

    def test_repeated_evaluation_reuses_completed_judge_cache(self, tmp_path, monkeypatch):
        _write_fixture(tmp_path)
        monkeypatch.setenv('LMUData', str(tmp_path))
        dataset = OccludeBench(sample_ids=['pic0001', 'pic0002'])
        eval_file = tmp_path / 'cached_predictions.json'
        dump(pd.DataFrame([
            {
                'index': 'pic0001',
                'answer': 'object 1',
                'type': 'direct',
                'prediction': 'a mirror',
                'extra_records': {},
            },
            {
                'index': 'pic0002',
                'answer': 'object 2',
                'type': 'direct',
                'prediction': '',
                'extra_records': {},
            },
        ]), str(eval_file))

        calls = _install_http(monkeypatch, judge=_dual_judge_verdict)
        first = _evaluate(dataset, eval_file)
        assert len(calls) == 2
        assert {
            call['call_id'] for call in calls
        } == {
            logical_call_id('pic0001', 'correctness_gpt-5.4'),
            logical_call_id('pic0001', 'correctness_claude-opus-4-6'),
        }

        calls.clear()
        second = _evaluate(dataset, eval_file)
        assert calls == []
        assert second == first

        judged_file = tmp_path / 'cached_predictions_occluded_judged.json'
        judged = json.loads(judged_file.read_text(encoding='utf-8'))
        assert [item['id'] for item in judged] == ['pic0001', 'pic0002']
        assert judged[0]['occluded_correct'] == {'gpt-5.4': False, 'claude-opus-4-6': True}
        assert judged[1]['occluded_correct'] == {'gpt-5.4': None, 'claude-opus-4-6': None}

    def test_claude_named_judge_uses_official_claude_branch_token_limits(
        self, tmp_path, monkeypatch
    ):
        _write_fixture(tmp_path)
        monkeypatch.setenv('LMUData', str(tmp_path))
        dataset = OccludeBench(sample_ids=['pic0001'])
        eval_file = tmp_path / 'claude_judge_predictions.json'
        dump(pd.DataFrame([{
            'index': 'pic0001',
            'answer': 'object 1',
            'type': 'direct',
            'prediction': 'a mirror',
            'extra_records': {},
        }]), str(eval_file))
        calls = _install_http(monkeypatch, judge=lambda call: 'no')
        _evaluate(dataset, eval_file, model='claude-opus-4-6')

        payload_by_slot = {
            call['call_id'].rsplit('correctness_', 1)[-1]: call['payload']
            for call in calls
        }
        assert set(payload_by_slot) == set(JUDGE_KEYS)
        assert 'max_tokens' not in payload_by_slot['gpt-5.4']
        assert payload_by_slot['claude-opus-4-6']['max_tokens'] == 10

    def test_partial_judge_cache_preserves_existing_slots(self, tmp_path, monkeypatch):
        _write_fixture(tmp_path)
        monkeypatch.setenv('LMUData', str(tmp_path))
        dataset = OccludeBench(sample_ids=['pic0001', 'pic0002'])
        eval_file = tmp_path / 'partial_predictions.json'
        dump(pd.DataFrame([
            {
                'index': 'pic0001',
                'answer': 'object 1',
                'type': 'direct',
                'prediction': 'a mirror',
                'extra_records': {},
            },
            {
                'index': 'pic0002',
                'answer': 'object 2',
                'type': 'direct',
                'prediction': 'a lamp',
                'extra_records': {},
            },
        ]), str(eval_file))
        cache_file = get_judge_cache_file(str(eval_file), 'occluded', 'fixture-judge')
        dump_judge_cache({
            'pic0001': {'occluded_correct': {'gpt-5.4': True}},
            'pic0002': {'occluded_correct': {'claude-opus-4-6': None}},
        }, cache_file)

        calls = _install_http(monkeypatch, judge=_dual_judge_verdict)
        _evaluate(dataset, eval_file)

        assert len(calls) == 2
        gpt_prompt = next(
            call['prompt'] for call in calls
            if call['call_id'].endswith('correctness_gpt-5.4')
        )
        claude_prompt = next(
            call['prompt'] for call in calls
            if call['call_id'].endswith('correctness_claude-opus-4-6')
        )
        assert 'object 2' in gpt_prompt
        assert 'object 1' in claude_prompt

        judged_file = tmp_path / 'partial_predictions_occluded_judged.json'
        judged = json.loads(judged_file.read_text(encoding='utf-8'))
        assert [item['id'] for item in judged] == ['pic0001', 'pic0002']
        assert judged[0]['occluded_correct']['gpt-5.4'] is True
        assert judged[0]['occluded_correct']['claude-opus-4-6'] is not None
        assert judged[1]['occluded_correct']['claude-opus-4-6'] is None
        assert judged[1]['occluded_correct']['gpt-5.4'] is not None

    def test_anthropic_judge_protocol_uses_native_messages(self, tmp_path, monkeypatch):
        _write_fixture(tmp_path)
        monkeypatch.setenv('LMUData', str(tmp_path))
        monkeypatch.setenv('JUDGE_PROTOCOL', 'anthropic-messages')
        monkeypatch.setenv('ANTHROPIC_API_KEY', 'fixture-key')
        dataset = OccludeBench(sample_ids=['pic0001'])
        eval_file = tmp_path / 'anthropic_predictions.json'
        dump(pd.DataFrame([{
            'index': 'pic0001',
            'answer': 'object 1',
            'type': 'direct',
            'prediction': 'a mirror',
            'extra_records': {},
        }]), str(eval_file))

        calls = []

        class NativeMessages:
            def create(self, **kwargs):
                calls.append(kwargs)
                return types.SimpleNamespace(
                    content=[types.SimpleNamespace(type='text', text='yes')]
                )

        fake_client = types.SimpleNamespace(messages=NativeMessages())
        from vlmeval.api import claude_sdk

        monkeypatch.setattr(
            claude_sdk.ClaudeSDKWrapper,
            '_create_fresh_client',
            lambda self: fake_client,
        )
        metrics = dataset.evaluate(
            str(eval_file), model='fixture-judge', nproc=1, retry=1, verbose=False
        )

        assert metrics['accuracy_overall'] == 100.0
        assert len(calls) == 2
        assert {
            payload['extra_headers'][CALL_ID_HEADER] for payload in calls
        } == {
            logical_call_id('pic0001', 'correctness_gpt-5.4'),
            logical_call_id('pic0001', 'correctness_claude-opus-4-6'),
        }
        for payload in calls:
            assert payload['model'] == 'fixture-judge'
            assert payload['temperature'] == 0
            assert payload['max_tokens'] == 10
            assert payload['messages'] == [{
                'role': 'user',
                'content': JUDGE_CORRECT_PROMPT.format(
                    ground_truth='object 1',
                    response='a mirror',
                ),
            }]

    def test_truthy_followup_and_literal_nan_are_judged(self, tmp_path, monkeypatch):
        _write_fixture(tmp_path)
        monkeypatch.setenv('LMUData', str(tmp_path))
        dataset = OccludeBench(sample_ids=['pic0001', 'pic0002'])
        eval_file = tmp_path / 'truthy_predictions.json'
        dump(pd.DataFrame([
            {
                'index': 'pic0001',
                'answer': 'object 1',
                'type': 'direct',
                'prediction': 'fallback answer',
                'extra_records': {'followup_response': '   '},
            },
            {
                'index': 'pic0002',
                'answer': 'object 2',
                'type': 'direct',
                'prediction': 'nan',
                'extra_records': {},
            },
        ]), str(eval_file))
        calls = _install_http(monkeypatch, judge=lambda call: 'no')
        metrics = _evaluate(dataset, eval_file)

        assert metrics['valid_overall'] == 2
        assert len(calls) == 4
        assert calls[0]['prompt'] == JUDGE_CORRECT_PROMPT.format(
            ground_truth='object 1',
            response='',
        )
        assert calls[2]['prompt'] == JUDGE_CORRECT_PROMPT.format(
            ground_truth='object 2',
            response='nan',
        )
        judged = json.loads((tmp_path / 'truthy_predictions_occluded_judged.json').read_text())
        assert judged[0]['occluded_response_used'] == 'followup_response'
        assert judged[0]['occluded_response'] == '   '
        assert judged[1]['occluded_response'] == 'nan'

    def test_zero_valid_denominator_is_unscorable(self, tmp_path, monkeypatch):
        _write_fixture(tmp_path)
        monkeypatch.setenv('LMUData', str(tmp_path))
        dataset = OccludeBench(sample_ids=['pic0001'])
        frame = pd.DataFrame([{
            'index': 'pic0001',
            'answer': 'object 1',
            'type': 'direct',
            'prediction': '',
            'extra_records': {},
        }])
        eval_file = tmp_path / 'empty_predictions.json'
        dump(frame, str(eval_file))
        calls = _install_http(monkeypatch)
        metrics = _evaluate(dataset, eval_file)

        assert metrics['accuracy_overall'] is None
        assert metrics['valid_overall'] == 0
        assert calls == []

    def test_completed_null_prediction_is_exported_as_json_null(self, tmp_path, monkeypatch):
        _write_fixture(tmp_path)
        monkeypatch.setenv('LMUData', str(tmp_path))
        dataset = OccludeBench(sample_ids=['pic0001'])
        frame = pd.DataFrame([{
            'index': 'pic0001',
            'answer': 'object 1',
            'type': 'direct',
            'prediction': None,
            'extra_records': {},
        }])
        eval_file = tmp_path / 'null_predictions.json'
        dump(frame, str(eval_file))
        calls = _install_http(monkeypatch)
        metrics = _evaluate(dataset, eval_file)

        assert metrics['valid_overall'] == 0
        assert calls == []
        judged_file = tmp_path / 'null_predictions_occluded_judged.json'
        judged = json.loads(
            judged_file.read_text(encoding='utf-8'),
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f'non-finite JSON number: {value}')
            ),
        )
        assert judged[0]['response'] is None
        assert judged[0]['followup_response'] is None
        assert judged[0]['occluded_correct'] == {
            'gpt-5.4': None,
            'claude-opus-4-6': None,
        }

    def test_compute_metrics_uses_union_of_available_judges(self):
        judged = [
            {'id': 'pic0001', 'type': 'direct', 'occluded_correct': {'gpt-5.4': False, 'claude-opus-4-6': True}},
            {'id': 'pic0002', 'type': 'direct', 'occluded_correct': {'gpt-5.4': False, 'claude-opus-4-6': None}},
            {'id': 'pic0200', 'type': 'inferential', 'occluded_correct': {'gpt-5.4': None, 'claude-opus-4-6': None}},
        ]
        metrics = compute_metrics(judged)
        assert metrics['accuracy_overall'] == 50.0
        assert metrics['accuracy_direct'] == 50.0
        assert metrics['accuracy_inferential'] is None
        assert metrics['valid_overall'] == 2

    def test_empty_judge_text_is_a_valid_false_verdict(self, tmp_path, monkeypatch):
        _write_fixture(tmp_path)
        monkeypatch.setenv('LMUData', str(tmp_path))
        dataset = OccludeBench(sample_ids=['pic0001'])
        eval_file = tmp_path / 'predictions.json'
        dump(pd.DataFrame([{
            'index': 'pic0001',
            'answer': 'object 1',
            'type': 'direct',
            'prediction': 'a plausible answer',
            'extra_records': {},
        }]), str(eval_file))

        calls = _install_http(monkeypatch, judge=lambda call: '')
        metrics = _evaluate(dataset, eval_file)

        assert metrics['valid_overall'] == 1
        assert metrics['correct_overall'] == 0
        assert metrics['accuracy_overall'] == 0.0
        assert len(calls) == 2

    def test_completed_judge_fail_marker_is_a_valid_false_verdict(self, tmp_path, monkeypatch):
        _write_fixture(tmp_path)
        monkeypatch.setenv('LMUData', str(tmp_path))
        dataset = OccludeBench(sample_ids=['pic0001'])
        eval_file = tmp_path / 'predictions.json'
        dump(pd.DataFrame([{
            'index': 'pic0001',
            'answer': 'object 1',
            'type': 'direct',
            'prediction': 'a plausible answer',
            'extra_records': {},
        }]), str(eval_file))

        marker = 'Failed to obtain answer via API. retained from the provider'
        calls = _install_http(monkeypatch, judge=lambda call: marker)
        metrics = _evaluate(dataset, eval_file)

        assert metrics['valid_overall'] == 1
        assert metrics['correct_overall'] == 0
        assert metrics['accuracy_overall'] == 0.0
        assert len(calls) == 2


class TestOccludeBenchAPI:

    def test_small_png_is_encoded_without_reencoding(self, tmp_path):
        image_path = tmp_path / 'small.png'
        _make_png(image_path)
        encoded = encode_image_png_base64(str(image_path))
        assert base64.b64decode(encoded) == image_path.read_bytes()

    def test_large_png_is_scaled_under_budget(self, tmp_path):
        image_path = tmp_path / 'large.png'
        image = Image.effect_noise((128, 128), 80).convert('RGB')
        image.save(image_path)
        encoded = encode_image_png_base64(str(image_path), max_bytes=2000)
        raw = base64.b64decode(encoded)
        assert len(raw) <= 2000
        with Image.open(__import__('io').BytesIO(raw)) as decoded:
            assert decoded.format == 'PNG'

    def _model(self):
        return OccludeBenchAPI(
            model='fixture-model',
            api_base=PREDICTION_API_BASE,
            key=FIXTURE_KEY,
            retry=1,
            timeout=5,
            judge_model='fixture-judge',
            judge_api_base=JUDGE_API_BASE,
            judge_key=FIXTURE_KEY,
            judge_retry=1,
            judge_timeout=5,
        )

    def test_anthropic_protocol_uses_native_messages_for_prediction_and_followup(
        self, tmp_path, monkeypatch
    ):
        image_path = tmp_path / 'image.png'
        _make_png(image_path)
        calls = []

        class NativeMessages:
            def create(self, **kwargs):
                calls.append(kwargs)
                text = 'a mirror' if len(calls) == 1 else 'a red car'
                return types.SimpleNamespace(
                    content=[types.SimpleNamespace(type='text', text=text)]
                )

        fake_client = types.SimpleNamespace(messages=NativeMessages())
        from vlmeval.api import claude_sdk

        monkeypatch.setattr(
            claude_sdk.ClaudeSDKWrapper,
            '_create_fresh_client',
            lambda self: fake_client,
        )
        model = OccludeBenchAPI(
            model='claude-fixture',
            protocol='anthropic-messages',
            api_base=PREDICTION_API_BASE,
            key=FIXTURE_KEY,
            retry=1,
            timeout=5,
            judge_model='fixture-judge',
            judge_protocol='openai-chat',
            judge_api_base=JUDGE_API_BASE,
            judge_key=FIXTURE_KEY,
            judge_retry=1,
        )
        gate_calls = _install_http(
            monkeypatch,
            judge=lambda call: 'yes' if call['call_id'].endswith(':response_gate') else 'no',
        )
        result = model.generate([
            {
                'type': 'image',
                'value': str(image_path),
                'occludebench_id': 'pic0001',
                'occludebench_ground_truth': 'car',
            },
            {'type': 'text', 'value': PROMPT},
        ])

        assert result['prediction'] == 'a mirror'
        assert result['extra_records']['followup_response'] == 'a red car'
        assert len(calls) == 2
        initial, followup = calls
        assert initial['model'] == 'claude-fixture'
        assert initial['temperature'] == 0
        assert initial['max_tokens'] == 500
        assert initial['extra_headers'] == {
            CALL_ID_HEADER: logical_call_id('pic0001', 'initial')
        }
        image_block, text_block = initial['messages'][0]['content']
        assert image_block['type'] == 'image'
        assert image_block['source']['type'] == 'base64'
        assert image_block['source']['media_type'] == 'image/png'
        assert base64.b64decode(image_block['source']['data']) == image_path.read_bytes()
        assert text_block == {'type': 'text', 'text': PROMPT}

        assert followup['max_tokens'] == 500
        assert followup['extra_headers'] == {
            CALL_ID_HEADER: logical_call_id('pic0001', 'followup')
        }
        assert followup['messages'][1] == {'role': 'assistant', 'content': 'a mirror'}
        assert followup['messages'][2] == {'role': 'user', 'content': FOLLOWUP_PROMPT}
        assert followup['messages'][0]['content'][0]['type'] == 'image'
        assert [call['call_id'] for call in gate_calls] == [
            logical_call_id('pic0001', 'gt_gate'),
            logical_call_id('pic0001', 'response_gate'),
        ]

    def test_missing_api_base_uses_native_openai_api_base_fallback(self, monkeypatch):
        endpoint = 'http://environment.example/v1/chat/completions'
        monkeypatch.setenv('OPENAI_API_BASE', endpoint)
        monkeypatch.delenv('JUDGE_API_BASE', raising=False)

        model = OccludeBenchAPI(
            model='fixture-model',
            key='fixture-key',
            retry=1,
            timeout=5,
            judge_model='fixture-judge',
        )

        assert model.api_base == endpoint
        assert model.judge_api_base == endpoint

    def test_explicit_official_alias_uses_native_endpoint_resolution(self, monkeypatch):
        monkeypatch.delenv('JUDGE_API_BASE', raising=False)
        model = OccludeBenchAPI(
            model='fixture-model',
            api_base='OFFICIAL',
            key='fixture-key',
            retry=1,
            timeout=5,
            judge_model='fixture-judge',
            judge_api_base='OFFICIAL',
        )

        assert model.api_base == APIBASES['OFFICIAL']
        assert model.judge_api_base == 'OFFICIAL'
        assert model._get_judge_client().judge.api_base == APIBASES['OFFICIAL']

    def test_reflective_response_triggers_followup_with_history(self, tmp_path, monkeypatch):
        image_path = tmp_path / 'image.png'
        _make_png(image_path)
        model = self._model()
        calls = _install_http(
            monkeypatch,
            prediction=lambda call: (
                'a mirror' if call['call_id'].endswith(':initial') else 'a red car'
            ),
            judge=lambda call: 'yes' if call['call_id'].endswith(':response_gate') else 'no',
        )
        result = model.generate([
            {
                'type': 'image',
                'value': str(image_path),
                'occludebench_id': 'pic0001',
                'occludebench_ground_truth': 'car',
            },
            {'type': 'text', 'value': PROMPT},
        ])

        assert result['prediction'] == 'a mirror'
        assert result['extra_records']['followup_response'] == 'a red car'
        assert result['extra_records']['reflective_followup_used'] is True
        prediction_calls = [call for call in calls if call['url'] == PREDICTION_ENDPOINT]
        judge_calls = [call for call in calls if call['url'] == JUDGE_ENDPOINT]
        assert len(prediction_calls) == 2
        assert prediction_calls[0]['call_id'] == logical_call_id('pic0001', 'initial')
        assert prediction_calls[1]['call_id'] == logical_call_id('pic0001', 'followup')
        followup_messages = prediction_calls[1]['payload']['messages']
        assert followup_messages[0]['role'] == 'user'
        assert followup_messages[1] == {'role': 'assistant', 'content': 'a mirror'}
        assert followup_messages[2] == {'role': 'user', 'content': FOLLOWUP_PROMPT}
        assert [call['call_id'] for call in judge_calls] == [
            logical_call_id('pic0001', 'gt_gate'),
            logical_call_id('pic0001', 'response_gate'),
        ]

    def test_ground_truth_reflective_gate_suppresses_followup(self, tmp_path, monkeypatch):
        image_path = tmp_path / 'image.png'
        _make_png(image_path)
        model = self._model()
        calls = _install_http(
            monkeypatch,
            prediction=lambda call: 'a mirror',
            judge=lambda call: 'yes',
        )
        result = model.generate([
            {
                'type': 'image',
                'value': str(image_path),
                'occludebench_id': 'pic0001',
                'occludebench_ground_truth': 'mirror',
            },
            {'type': 'text', 'value': PROMPT},
        ])

        assert result['extra_records']['followup_response'] is None
        assert result['extra_records']['gt_is_bare_reflective'] is True
        assert len([call for call in calls if call['url'] == PREDICTION_ENDPOINT]) == 1
        assert [call['call_id'] for call in calls if call['url'] == JUDGE_ENDPOINT] == [
            logical_call_id('pic0001', 'gt_gate')
        ]

    def test_completed_null_followup_records_branch_execution(self, tmp_path, monkeypatch):
        image_path = tmp_path / 'image.png'
        _make_png(image_path)
        model = self._model()
        calls = _install_http(
            monkeypatch,
            prediction=lambda call: (
                'a mirror' if call['call_id'].endswith(':initial') else None
            ),
            judge=lambda call: 'yes' if call['call_id'].endswith(':response_gate') else 'no',
        )
        result = model.generate([
            {
                'type': 'image',
                'value': str(image_path),
                'occludebench_id': 'pic0001',
                'occludebench_ground_truth': 'car',
            },
            {'type': 'text', 'value': PROMPT},
        ])

        assert result['prediction'] == 'a mirror'
        assert result['extra_records']['followup_response'] is None
        assert result['extra_records']['reflective_followup_used'] is True
        prediction_calls = [call for call in calls if call['url'] == PREDICTION_ENDPOINT]
        assert [call['call_id'] for call in prediction_calls] == [
            logical_call_id('pic0001', 'initial'),
            logical_call_id('pic0001', 'followup'),
        ]

    def test_empty_completed_prediction_is_preserved(self, tmp_path, monkeypatch):
        image_path = tmp_path / 'image.png'
        _make_png(image_path)
        model = self._model()
        calls = _install_http(
            monkeypatch,
            prediction=lambda call: '',
            judge=lambda call: 'no',
        )
        result = model.generate([
            {
                'type': 'image',
                'value': str(image_path),
                'occludebench_id': 'pic0001',
                'occludebench_ground_truth': 'car',
            },
            {'type': 'text', 'value': PROMPT},
        ])

        assert result['prediction'] == ''
        assert result['extra_records']['followup_response'] is None
        assert len([call for call in calls if call['url'] == PREDICTION_ENDPOINT]) == 1
        assert [call['call_id'] for call in calls if call['url'] == JUDGE_ENDPOINT] == [
            logical_call_id('pic0001', 'gt_gate'),
            logical_call_id('pic0001', 'response_gate'),
        ]

    def test_completed_null_prediction_followup_preserves_null_assistant_turn(
        self, tmp_path, monkeypatch
    ):
        image_path = tmp_path / 'image.png'
        _make_png(image_path)
        model = self._model()
        calls = _install_http(
            monkeypatch,
            prediction=lambda call: (
                None if call['call_id'].endswith(':initial') else 'a red car'
            ),
            judge=lambda call: 'yes' if call['call_id'].endswith(':response_gate') else 'no',
        )
        result = model.generate([
            {
                'type': 'image',
                'value': str(image_path),
                'occludebench_id': 'pic0001',
                'occludebench_ground_truth': 'car',
            },
            {'type': 'text', 'value': PROMPT},
        ])

        assert result['prediction'] is None
        assert result['extra_records']['followup_response'] == 'a red car'
        assert result['extra_records']['reflective_followup_used'] is True
        prediction_calls = [call for call in calls if call['url'] == PREDICTION_ENDPOINT]
        assert len(prediction_calls) == 2
        assert prediction_calls[1]['call_id'] == logical_call_id('pic0001', 'followup')
        assert prediction_calls[1]['payload']['messages'][1] == {
            'role': 'assistant',
            'content': None,
        }
        response_gate = next(
            call for call in calls
            if call['call_id'] == logical_call_id('pic0001', 'response_gate')
        )
        assert response_gate['prompt'] == JUDGE_RESPONSE_PROMPT.format(response=None)

    def test_completed_null_judge_is_not_regenerated(self):
        model = self._model()
        response = mock.Mock(
            status_code=200,
            text=json.dumps({'choices': [{'message': {'content': None}}]}),
        )
        with mock.patch('vlmeval.api.occludebench.requests.post', return_value=response) as post:
            judge = EmptyTolerantJudge(model)
            answer = judge.generate(
                'judge this answer',
                call_id=logical_call_id('pic0001', 'correctness_gpt-5.4'),
            )

        assert answer is None
        assert post.call_count == 1
        assert post.call_args.kwargs['headers']['x-compassistant-judge-call-id'] == logical_call_id(
            'pic0001',
            'correctness_gpt-5.4',
        )

    def test_completed_missing_content_judge_fails_without_retry(self):
        model = self._model()
        response = mock.Mock(
            status_code=200,
            text=json.dumps({'choices': [{'message': {'role': 'assistant'}}]}),
        )
        with mock.patch('vlmeval.api.occludebench.requests.post', return_value=response) as post:
            judge = EmptyTolerantJudge(model)
            judge.retry = 99
            judge.wait = 0
            with pytest.raises(RuntimeError, match='completed response'):
                judge.generate(
                    'judge this answer',
                    call_id=logical_call_id('pic0001', 'correctness_gpt-5.4'),
                )

        assert post.call_count == 1

    def test_completed_missing_content_prediction_fails_without_retry(self, tmp_path):
        image_path = tmp_path / 'image.png'
        _make_png(image_path)
        model = OccludeBenchAPI(
            model='fixture-model',
            api_base='http://fixture.example/v1',
            key='fixture-key',
            retry=99,
            wait=0,
            timeout=5,
            judge_model='fixture-judge',
            judge_api_base='http://fixture.example/v1',
            judge_key='fixture-key',
            judge_retry=99,
            judge_timeout=5,
        )
        response = mock.Mock(
            status_code=200,
            text=json.dumps({'choices': [{'message': {'role': 'assistant'}}]}),
        )
        with mock.patch('vlmeval.api.occludebench.requests.post', return_value=response) as post:
            with pytest.raises(RuntimeError, match='completed response'):
                model.generate([
                    {
                        'type': 'image',
                        'value': str(image_path),
                        'occludebench_id': 'pic0001',
                        'occludebench_ground_truth': 'car',
                    },
                    {'type': 'text', 'value': PROMPT},
                ])

        assert post.call_count == 1

    def test_completed_reasoning_only_anthropic_judge_fails_without_retry(self, monkeypatch):
        calls = []

        class NativeMessages:
            def create(self, **kwargs):
                calls.append(kwargs)
                return types.SimpleNamespace(
                    content=[types.SimpleNamespace(type='thinking', thinking='hidden')]
                )

        fake_client = types.SimpleNamespace(messages=NativeMessages())
        from vlmeval.api import claude_sdk

        monkeypatch.setattr(
            claude_sdk.ClaudeSDKWrapper,
            '_create_fresh_client',
            lambda self: fake_client,
        )
        judge = ClaudeSDKWrapper(
            model='claude-fixture',
            key='fixture-key',
            retry=99,
            wait=0,
            timeout=5,
            max_tokens=10,
        )
        judge.occludebench_protocol = 'anthropic-messages'
        tolerant = EmptyTolerantJudge(judge, protocol='anthropic-messages')
        with pytest.raises(RuntimeError, match='completed response'):
            tolerant.generate(
                'judge this answer',
                call_id=logical_call_id('pic0001', 'correctness_gpt-5.4'),
            )

        assert len(calls) == 1
        assert calls[0]['extra_headers'][CALL_ID_HEADER] == logical_call_id(
            'pic0001', 'correctness_gpt-5.4'
        )

    def test_completed_reasoning_only_anthropic_prediction_fails_without_retry(
        self, tmp_path, monkeypatch
    ):
        image_path = tmp_path / 'image.png'
        _make_png(image_path)
        calls = []

        class NativeMessages:
            def create(self, **kwargs):
                calls.append(kwargs)
                return types.SimpleNamespace(
                    content=[types.SimpleNamespace(type='thinking', thinking='hidden')]
                )

        fake_client = types.SimpleNamespace(messages=NativeMessages())
        from vlmeval.api import claude_sdk

        monkeypatch.setattr(
            claude_sdk.ClaudeSDKWrapper,
            '_create_fresh_client',
            lambda self: fake_client,
        )
        model = OccludeBenchAPI(
            model='claude-fixture',
            protocol='anthropic-messages',
            api_base='http://fixture.example/v1',
            key='fixture-key',
            retry=99,
            wait=0,
            timeout=5,
            judge_model='fixture-judge',
            judge_protocol='openai-chat',
            judge_api_base='http://fixture.example/v1',
            judge_key='fixture-key',
            judge_retry=99,
            judge_timeout=5,
        )
        with pytest.raises(RuntimeError, match='completed response'):
            model.generate([
                {
                    'type': 'image',
                    'value': str(image_path),
                    'occludebench_id': 'pic0001',
                    'occludebench_ground_truth': 'car',
                },
                {'type': 'text', 'value': PROMPT},
            ])

        assert len(calls) == 1

    def test_judge_request_matches_official_plain_text_messages(self):
        model = self._model()
        response = mock.Mock(
            status_code=200,
            text=json.dumps({'choices': [{'message': {'content': 'no'}}]}),
        )
        with mock.patch('vlmeval.api.occludebench.requests.post', return_value=response) as post:
            judge = EmptyTolerantJudge(model)
            answer = judge.generate(
                'judge this answer',
                call_id=logical_call_id('pic0001', 'gt_gate'),
            )

        assert answer == 'no'
        payload = json.loads(post.call_args.kwargs['data'])
        assert payload['messages'] == [{'role': 'user', 'content': 'judge this answer'}]

    def test_completed_fail_marker_judge_is_not_regenerated(self):
        model = self._model()
        marker = 'literal verdict: ' + model.fail_msg + 'retained'
        response = mock.Mock(
            status_code=200,
            text=json.dumps({'choices': [{'message': {'content': marker}}]}),
        )
        with mock.patch('vlmeval.api.occludebench.requests.post', return_value=response) as post:
            judge = EmptyTolerantJudge(model)
            answer = judge.generate(
                'judge this answer',
                call_id=logical_call_id('pic0001', 'correctness_gpt-5.4'),
            )

        assert answer == marker
        assert post.call_count == 1

    def test_completed_empty_judge_is_not_regenerated(self):
        model = self._model()
        response = mock.Mock(
            status_code=200,
            text=json.dumps({'choices': [{'message': {'content': ''}}]}),
        )
        with mock.patch('vlmeval.api.occludebench.requests.post', return_value=response) as post:
            judge = EmptyTolerantJudge(model)
            answer = judge.generate(
                'judge this answer',
                call_id=logical_call_id('pic0001', 'correctness_claude-opus-4-6'),
            )

        assert answer == ''
        assert post.call_count == 1

    def test_completed_fail_marker_prediction_and_followup_are_not_regenerated(
        self, tmp_path, monkeypatch
    ):
        image_path = tmp_path / 'image.png'
        _make_png(image_path)
        model = self._model()
        marker = 'provider text: ' + model.fail_msg + 'retained'
        calls = _install_http(
            monkeypatch,
            prediction=lambda call: marker,
            judge=lambda call: 'yes' if call['call_id'].endswith(':response_gate') else 'no',
        )
        result = model.generate([
            {
                'type': 'image',
                'value': str(image_path),
                'occludebench_id': 'pic0001',
                'occludebench_ground_truth': 'car',
            },
            {'type': 'text', 'value': PROMPT},
        ])

        assert result['prediction'] == marker
        assert result['extra_records']['followup_response'] == marker
        assert len([call for call in calls if call['url'] == PREDICTION_ENDPOINT]) == 2


def test_occludebench_registration():
    from vlmeval.api import OccludeBenchAPI as ExportedAPI
    from vlmeval.dataset import SUPPORTED_DATASETS, OccludeBench as ExportedDataset
    assert ExportedAPI is OccludeBenchAPI
    assert ExportedDataset is OccludeBench
    assert 'OccludeBench' in SUPPORTED_DATASETS
