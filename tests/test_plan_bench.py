import json
import os
import os.path as osp
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

import pandas as pd
import pytest
from PIL import Image

from vlmeval.api.plan_bench import PlanBenchOpenAIWrapper
from vlmeval.dataset import build_dataset
from vlmeval.dataset.image_mixedqa import (
    ImageMixedQADataset,
    build_mixedqa_open_judge_prompt,
    plan_bench_call_id,
    plan_bench_can_infer,
    validate_plan_bench_metadata,
)
from vlmeval.dataset.utils.multiple_choice import report_acc


def _jpeg_bytes():
    buffer = BytesIO()
    Image.new('RGB', (2, 2), color=(120, 30, 200)).save(buffer, format='JPEG')
    return buffer.getvalue()


JPEG = _jpeg_bytes()


def _columns():
    return ['index', 'question', 'question_type', 'A', 'B', 'C', 'D', 'answer',
            'answer_hint', 'category', 'category_2', 'question_image']


def _write_dataset(root, rows):
    os.makedirs(root, exist_ok=True)
    image_dir = osp.join(root, 'image')
    os.makedirs(image_dir, exist_ok=True)
    for row in rows:
        for reference in str(row['question_image']).split(','):
            reference = reference.strip()
            path = osp.join(root, reference)
            os.makedirs(osp.dirname(path), exist_ok=True)
            with open(path, 'wb') as fout:
                fout.write(JPEG)
    frame = pd.DataFrame(rows, columns=_columns())
    frame.to_csv(osp.join(root, 'Plan-Bench.tsv'), sep='\t', index=False)
    return frame


def _build_full_dataset(tmp_path, monkeypatch, index_subset=None):
    root = tmp_path / 'full_lmu'
    _write_dataset(str(root), _full_fixture_rows())
    monkeypatch.setenv('LMUData', str(root))
    dataset = build_dataset('Plan-Bench', index_subset=index_subset)
    assert isinstance(dataset, ImageMixedQADataset)
    return dataset


def _text_of(messages):
    texts = [message['value'] for message in messages if message['type'] == 'text']
    assert len(texts) == 1
    return texts[0]


def _images_of(messages):
    return [message['value'] for message in messages if message['type'] == 'image']


ANSWER_BASE = (
    'Answer directly. Do not explain your reasoning.\n'
    'For single-choice questions, answer with one option letter only, such as A.\n'
    'For multiple-answer questions, answer with all correct option letters separated by commas, such as A,C,E.\n'
    'For open questions, follow the required answer format exactly.\n'
)


def test_prompt_single_image_open(tmp_path, monkeypatch):
    dataset = _build_full_dataset(tmp_path, monkeypatch, ['184'])
    messages = dataset.build_prompt(0)
    assert _images_of(messages) == [osp.join(str(tmp_path), 'full_lmu/image/184_1.jpg')]
    expected = (
        'Question: Synthetic open question 184\n'
        + ANSWER_BASE
        + 'This is an open question. Return only the requested structured answer.\n'
    )
    assert _text_of(messages) == expected
    assert 'Hint:' not in _text_of(messages)
    assert 'Synthetic hint 184' not in _text_of(messages)


def test_prompt_multi_image_open(tmp_path, monkeypatch):
    dataset = _build_full_dataset(tmp_path, monkeypatch, ['185'])
    messages = dataset.build_prompt(0)
    images = _images_of(messages)
    assert [osp.basename(path) for path in images] == ['185_1.jpg', '185_2.jpg', '185_3.jpg']
    expected = (
        'Question: Synthetic open question 185\n'
        'Images 1-3 are question/reference images.\n'
        'Use all question/reference images together in the order provided.\n'
        + ANSWER_BASE
        + 'This is an open question. Return only the requested structured answer.\n'
    )
    assert _text_of(messages) == expected
    assert 'Synthetic hint 185' not in _text_of(messages)


def test_prompt_single_choice(tmp_path, monkeypatch):
    dataset = _build_full_dataset(tmp_path, monkeypatch, ['1'])
    messages = dataset.build_prompt(0)
    assert [osp.basename(path) for path in _images_of(messages)] == ['1_1.jpg']
    expected = (
        'Question: Synthetic single question 1\n'
        'Options:\n'
        'A. Option A for 1\n'
        'B. Option B for 1\n'
        'C. Option C for 1\n'
        'D. Option D for 1\n'
        + ANSWER_BASE
        + 'This is a single-choice question. Return one option letter only.\n'
    )
    assert _text_of(messages) == expected


def test_open_judge_prompt_includes_hint_only_when_present():
    with_hint = build_mixedqa_open_judge_prompt(
        'Q?', 'reference', 'prediction', 'Numbers may be reordered.'
    )
    assert 'Answer hint:\nNumbers may be reordered.' in with_hint
    assert 'alternatives or equivalence conditions explicitly named in the answer hint' in with_hint
    assert with_hint.endswith('Judgement:')
    assert 'Question:\nQ?\n' in with_hint
    assert 'Reference answer:\nreference\n' in with_hint
    assert 'Model response:\nprediction\n' in with_hint

    without_hint = build_mixedqa_open_judge_prompt('Q?', 'reference', 'prediction', 'none')
    assert 'Answer hint:' not in without_hint
    assert without_hint.endswith(
        'Question:\nQ?\n\nReference answer:\nreference\n\nModel response:\nprediction\n\nJudgement:'
    )


class FakeJudge:
    fail_msg = 'Failed to obtain answer via API. '

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.call_ids = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        self.call_ids.append(kwargs.get('call_id'))
        if not self.responses:
            return 'Incorrect'
        return self.responses.pop(0)


def _open_item(prediction):
    return {
        'index': 9,
        'question': 'How many objects remain?',
        'question_type': 'open',
        'GT': '2,5,6',
        'prediction': prediction,
        'answer_hint': 'The order of the numbers is fixed.',
        'A': None,
        'B': None,
        'C': None,
        'D': None,
    }


def _single_item(prediction):
    return {
        'index': 10,
        'question': 'Pick one option.',
        'question_type': 'single',
        'GT': 'C',
        'prediction': prediction,
        'answer_hint': 'none',
        'A': 'The first candidate',
        'B': 'The second candidate',
        'C': 'The third candidate',
        'D': 'The fourth candidate',
    }


def test_eval_item_open_exact_match_without_judge():
    dataset = object.__new__(ImageMixedQADataset)
    judge = FakeJudge(['Incorrect'])
    result = dataset.eval_item(judge, _open_item(' 2,5,6. '))
    assert result['hit'] == 1
    assert judge.prompts == []


def test_eval_item_open_judge_correct_and_hint_transmission():
    dataset = object.__new__(ImageMixedQADataset)
    judge = FakeJudge(['Correct'])
    result = dataset.eval_item(judge, _open_item('six, five, two'))
    assert result['hit'] == 1
    assert len(judge.prompts) == 1
    assert 'The order of the numbers is fixed.' in judge.prompts[0]


def test_eval_item_open_judge_incorrect_and_empty_prediction():
    dataset = object.__new__(ImageMixedQADataset)
    judge = FakeJudge(['Incorrect', 'Incorrect'])
    assert dataset.eval_item(judge, _open_item('wrong'))['hit'] == 0
    assert dataset.eval_item(judge, _open_item(''))['hit'] == 0
    assert len(judge.prompts) == 2


def test_eval_item_choice_paths():
    dataset = object.__new__(ImageMixedQADataset)
    assert dataset.eval_item(None, _single_item('B'))['hit'] == 0
    assert dataset.eval_item(None, _single_item('C'))['hit'] == 1
    assert dataset.eval_item(None, _single_item('The third candidate'))['hit'] == 1

    judge = FakeJudge(['Z'])
    assert dataset.eval_item(judge, _single_item('no unique option here'))['hit'] == 0
    assert len(judge.prompts) == 1

    judge = FakeJudge(['not an option', 'still not an option', 'no letter available'])
    result = dataset.eval_item(judge, _single_item('no unique option here'))
    assert result['hit'] == 0
    assert len(judge.prompts) == 3
    assert judge.call_ids == [plan_bench_call_id(10, 'extract', index) for index in range(3)]


def test_choice_parser_matches_pinned_helpers():
    choices = {
        'A': 'The first candidate',
        'B': 'The second candidate',
        'C': 'The third candidate',
        'D': 'The fourth candidate',
    }
    assert plan_bench_can_infer('B and C are possible.', dict(choices)) is False
    dataset = object.__new__(ImageMixedQADataset)
    judge = FakeJudge(['Z'])
    result = dataset.eval_item(judge, _single_item('The answer is B. Another option is C.'))
    assert result['hit'] == 0
    assert len(judge.prompts) == 1


def test_eval_item_judge_failure_aborts():
    dataset = object.__new__(ImageMixedQADataset)
    judge = FakeJudge([FakeJudge.fail_msg])
    with pytest.raises(RuntimeError, match='judge call failed'):
        dataset.eval_item(judge, _open_item('wrong'))


def test_eval_item_empty_judge_completion_reaches_parser():
    dataset = object.__new__(ImageMixedQADataset)
    judge = FakeJudge([''])
    result = dataset.eval_item(judge, _open_item('wrong'))
    assert result['hit'] == 0
    assert len(judge.prompts) == 1
    assert judge.call_ids == [plan_bench_call_id(9, 'judge', 0)]


def test_report_acc_literal_keys_and_means():
    data = pd.DataFrame({
        'index': [1, 2, 3, 4],
        'hit': [1, 0, 1, 1],
        'category': ['observation', 'observation', 'temporal', 'planning'],
    })
    acc = report_acc(data)
    assert list(acc['split']) == ['none']
    assert acc.loc[0, 'Overall'] == pytest.approx(0.75)
    assert acc.loc[0, 'observation'] == pytest.approx(0.5)
    assert acc.loc[0, 'temporal'] == pytest.approx(1.0)
    assert acc.loc[0, 'planning'] == pytest.approx(1.0)


def _full_fixture_rows():
    rows = []
    categories = (['observation'] * 259) + (['temporal'] * 210) + (['planning'] * 230)
    subtasks = [
        'Action Recorvery', 'Capacity Planning', 'Constraint Sequencing', 'Dependency Planning',
        'Instruction Alignment', 'Mirror Distinction', 'Motion Retrieval', 'Occlusion Order',
        'Persistent Counting', 'Progress Tracking', 'Rearrangement Planning', 'Route Planning',
        'Spatial Relations', 'State Recognition', 'Target Discovery', 'Temporal Ordering',
    ]
    for offset in range(699):
        index = offset + 1
        category = categories[offset]
        category_2 = subtasks[offset % len(subtasks)]
        if index <= 183:
            row = {
                'index': index,
                'question': f'Synthetic single question {index}',
                'question_type': 'single',
                'A': f'Option A for {index}',
                'B': f'Option B for {index}',
                'C': f'Option C for {index}',
                'D': f'Option D for {index}',
                'answer': 'B',
                'answer_hint': '',
                'category': category,
                'category_2': category_2,
                'question_image': f'image/{index}_1.jpg',
            }
        else:
            open_position = index - 184
            if open_position == 0:
                image_count = 1
            elif open_position == 1:
                image_count = 3
            else:
                image_count = 6 if open_position <= 251 else 5
            hint = f'Synthetic hint {index} unique-token-{index}' if open_position < 486 else 'none'
            row = {
                'index': index,
                'question': f'Synthetic open question {index}',
                'question_type': 'open',
                'A': '',
                'B': '',
                'C': '',
                'D': '',
                'answer': f'answer-{index}',
                'answer_hint': hint,
                'category': category,
                'category_2': category_2,
                'question_image': ','.join(
                    f'image/{index}_{number}.jpg' for number in range(1, image_count + 1)
                ),
            }
        rows.append(row)
    assert sum(len(str(row['question_image']).split(',')) for row in rows) == 3007
    return rows


def test_validate_full_metadata_contract():
    frame = pd.DataFrame(_full_fixture_rows(), columns=_columns())
    validate_plan_bench_metadata(frame, check_images=False, require_full=True)

    bad = frame.copy()
    bad.loc[0, 'category'] = 'temporal'
    with pytest.raises(AssertionError):
        validate_plan_bench_metadata(bad, check_images=False, require_full=True)

    bad_hint = frame.copy()
    bad_hint.loc[0, 'answer_hint'] = 'Should not be on a single-choice row'
    with pytest.raises(AssertionError):
        validate_plan_bench_metadata(bad_hint, check_images=False, require_full=True)

    bad_index = frame.copy()
    bad_index.loc[0, 'index'] = 700
    with pytest.raises(AssertionError, match='frozen indices 1 through 699'):
        validate_plan_bench_metadata(bad_index, check_images=False, require_full=True)

    with pytest.raises(AssertionError, match='must have 699 rows'):
        validate_plan_bench_metadata(frame.iloc[:-1].copy(), check_images=False, require_full=True)


def test_dataset_acquires_pinned_root_artifacts_separately(tmp_path, monkeypatch):
    rows = _full_fixture_rows()
    source_root = tmp_path / 'acquisition_source'
    _write_dataset(str(source_root), rows)
    lmu_root = tmp_path / 'acquired_lmu'
    lmu_root.mkdir()
    monkeypatch.setenv('LMUData', str(lmu_root))

    import vlmeval.dataset.image_base as image_base
    import vlmeval.dataset.image_mixedqa as mixedqa

    calls = []

    def fake_download(url, filename=None):
        calls.append(url)
        relative = url.split(f'/{mixedqa.PLAN_BENCH_REVISION}/', 1)[1]
        source = source_root / ('Plan-Bench.tsv' if relative == 'questions.tsv' else relative)
        os.makedirs(osp.dirname(filename), exist_ok=True)
        shutil.copyfile(source, filename)
        return filename

    monkeypatch.setattr(image_base, 'download_file', fake_download)
    monkeypatch.setattr(mixedqa, 'download_file', fake_download)
    dataset = build_dataset('Plan-Bench', index_subset=['184'])
    assert calls[0] == mixedqa.PLAN_BENCH_METADATA_URL
    assert len(calls) == 3008
    assert (lmu_root / 'Plan-Bench.tsv').is_file()
    assert (lmu_root / 'image' / '184_1.jpg').is_file()
    assert dataset.data['image_path'].iloc[0] == str(lmu_root / 'image' / '184_1.jpg')

    calls.clear()
    dataset = build_dataset('Plan-Bench', index_subset=['185'])
    assert calls == []
    assert [osp.basename(path) for path in dataset.data['image_path'].iloc[0]] == [
        '185_1.jpg', '185_2.jpg', '185_3.jpg'
    ]


def test_build_dataset_rejects_shortened_metadata(tmp_path, monkeypatch):
    root = tmp_path / 'short_lmu'
    rows = _full_fixture_rows()[:-1]
    _write_dataset(str(root), rows)
    monkeypatch.setenv('LMUData', str(root))
    with pytest.raises(AssertionError, match='must have 699 rows'):
        build_dataset('Plan-Bench')


def test_evaluate_rejects_duplicate_or_short_prediction_rows(tmp_path, monkeypatch):
    dataset = _build_full_dataset(tmp_path, monkeypatch, ['1', '2'])
    duplicate_file = tmp_path / 'duplicate.tsv'
    pd.DataFrame([
        {'index': '1', 'prediction': 'B'},
        {'index': '1', 'prediction': 'B'},
    ]).to_csv(duplicate_file, sep='\t', index=False)
    with pytest.raises(RuntimeError, match='duplicate indices'):
        dataset.evaluate(str(duplicate_file), model='exact_matching', nproc=1)

    short_file = tmp_path / 'short.tsv'
    pd.DataFrame([{'index': '1', 'prediction': 'B'}]).to_csv(
        short_file, sep='\t', index=False
    )
    with pytest.raises(RuntimeError, match='explicit evaluated scope of 2'):
        dataset.evaluate(str(short_file), model='exact_matching', nproc=1)


def test_evaluate_uses_pinned_tsv_na_prediction_parsing(tmp_path, monkeypatch):
    dataset = _build_full_dataset(tmp_path, monkeypatch, ['184'])
    prediction_file = tmp_path / 'predictions.tsv'
    predictions = dataset.data[
        ['index', 'question', 'question_type', 'A', 'B', 'C', 'D', 'answer_hint']
    ].copy()
    predictions['prediction'] = 'N/A'
    predictions.to_csv(prediction_file, sep='\t', index=False)

    server, handler, thread = _start_server({})
    api_base = f'http://127.0.0.1:{server.server_port}/chat/completions'
    try:
        dataset.evaluate(
            str(prediction_file),
            model='deepseek-v4-flash',
            key='test-key',
            api_base=api_base,
            retry=1,
            timeout=10,
            nproc=1,
        )
        assert handler.requests[0]['text'].strip() == 'hello'
        judge_requests = [
            request for request in handler.requests if 'Model response:' in request['text']
        ]
        assert len(judge_requests) == 1
        assert 'Model response:\nnan\n' in judge_requests[0]['text']
        assert 'N/A' not in judge_requests[0]['text']
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


class _MockProvider(BaseHTTPRequestHandler):
    answers = {}
    requests = []

    def log_message(self, *args):
        return

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        payload = json.loads(self.rfile.read(length))
        texts = []
        for message in payload.get('messages', []):
            content = message.get('content')
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                texts.extend(part.get('text', '') for part in content if part.get('type') == 'text')
        text = '\n'.join(texts)
        type(self).requests.append({
            'model': payload.get('model'),
            'text': text,
            'payload': payload,
            'path': self.path,
            'headers': {key.lower(): value for key, value in self.headers.items()},
        })
        if 'You are a strict judge' in text:
            content = 'Correct'
        elif 'You are an answer extractor' in text:
            content = 'B'
        elif text.strip() == 'hello':
            content = 'ok'
        else:
            import re
            match = re.search(r'Question: (.*?)\n', text)
            question = match.group(1).strip() if match else ''
            content = self.answers.get(question, 'unknown')
        body = json.dumps({
            'id': 'mock',
            'object': 'chat.completion',
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': content},
                         'finish_reason': 'stop'}],
        }).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start_server(answers):
    handler = type('PlanBenchMockProvider', (_MockProvider,), {'answers': answers, 'requests': []})
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, handler, thread


class _FixedResponseProvider(BaseHTTPRequestHandler):
    status = 200
    content = 'ok'
    requests = []

    def log_message(self, *args):
        return

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        self.rfile.read(length)
        type(self).requests.append({key.lower(): value for key, value in self.headers.items()})
        body = json.dumps({
            'id': 'mock',
            'object': 'chat.completion',
            'choices': [{
                'index': 0,
                'message': {'role': 'assistant', 'content': type(self).content},
                'finish_reason': 'stop',
            }],
        }).encode()
        self.send_response(type(self).status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start_fixed_response_server(status, content):
    handler = type(
        'PlanBenchFixedResponseProvider',
        (_FixedResponseProvider,),
        {'status': status, 'content': content, 'requests': []},
    )
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, handler, thread


class _PayloadProvider(BaseHTTPRequestHandler):
    payloads = []

    def log_message(self, *args):
        return

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        type(self).payloads.append(json.loads(self.rfile.read(length)))
        body = json.dumps({
            'id': 'mock',
            'object': 'chat.completion',
            'choices': [{
                'index': 0,
                'message': {'role': 'assistant', 'content': 'ok'},
                'finish_reason': 'stop',
            }],
        }).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start_payload_server():
    handler = type('PlanBenchPayloadProvider', (_PayloadProvider,), {'payloads': []})
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, handler, thread


@pytest.mark.parametrize('content', ['', None])
def test_plan_bench_wrapper_preserves_empty_completion(content):
    server, handler, thread = _start_fixed_response_server(200, content)
    try:
        wrapper = PlanBenchOpenAIWrapper(
            model='mock-model',
            api_base=f'http://127.0.0.1:{server.server_port}/chat/completions',
            key='test-key',
            retry=1,
            timeout=10,
        )
        call_id = plan_bench_call_id(7, 'judge', 0)
        assert wrapper.generate('hello', call_id=call_id) == ''
        assert len(handler.requests) == 1
        assert handler.requests[0]['x-compassistant-judge-call-id'] == call_id
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_plan_bench_wrapper_exhausted_http_failure_aborts():
    server, handler, thread = _start_fixed_response_server(500, 'B')
    try:
        wrapper = PlanBenchOpenAIWrapper(
            model='mock-model',
            api_base=f'http://127.0.0.1:{server.server_port}/chat/completions',
            key='test-key',
            retry=2,
            timeout=10,
        )
        with pytest.raises(RuntimeError, match='failed after 2 attempts'):
            wrapper.generate('hello', call_id=plan_bench_call_id(8, 'prediction', 0))
        assert len(handler.requests) == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


@pytest.mark.parametrize('content', [
    'Failed to obtain answer via API.',
    'Failed to obtain answer via API. I cannot interpret the image.',
])
def test_plan_bench_wrapper_preserves_completed_refusal(content):
    server, handler, thread = _start_fixed_response_server(200, content)
    try:
        wrapper = PlanBenchOpenAIWrapper(
            model='mock-model',
            api_base=f'http://127.0.0.1:{server.server_port}/chat/completions',
            key='test-key',
            retry=3,
            timeout=10,
        )
        call_id = plan_bench_call_id(11, 'judge', 0)
        assert wrapper.generate('hello', call_id=call_id) == content
        assert len(handler.requests) == 1
        assert handler.requests[0]['x-compassistant-judge-call-id'] == call_id
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_plan_bench_wrapper_matches_pinned_generation_branches():
    server, handler, thread = _start_payload_server()
    api_base = f'http://127.0.0.1:{server.server_port}/chat/completions'
    try:
        gemini = PlanBenchOpenAIWrapper(
            model='gemini-3.1-pro-preview',
            api_base=api_base,
            key='test-key',
            retry=1,
            timeout=10,
            temperature=0.7,
            max_tokens=1234,
            reasoning_effort='medium',
            extra_body={'top_p': 0.8, 'reasoning_effort': 'high'},
        )
        assert gemini.generate('hello', call_id=plan_bench_call_id(1, 'prediction', 0)) == 'ok'
        gemini_payload = handler.payloads[0]
        assert gemini_payload['temperature'] == pytest.approx(0.7)
        assert gemini_payload['top_p'] == pytest.approx(0.8)
        assert gemini_payload['reasoning_effort'] == 'low'
        assert 'max_tokens' not in gemini_payload
        assert 'n' not in gemini_payload

        claude = PlanBenchOpenAIWrapper(
            model='claude-opus-4.8',
            api_base=api_base,
            key='test-key',
            retry=1,
            timeout=10,
            temperature=0.4,
            max_tokens=2048,
        )
        assert claude.generate('hello', call_id=plan_bench_call_id(2, 'prediction', 0)) == 'ok'
        claude_payload = handler.payloads[1]
        assert 'temperature' not in claude_payload
        assert 'n' not in claude_payload
        assert claude_payload['thinking'] == {'type': 'adaptive'}
        assert claude_payload['output_config'] == {'effort': 'high'}
        assert claude_payload['max_tokens'] == 2048

        claude_override = PlanBenchOpenAIWrapper(
            model='claude-opus-4.8',
            api_base=api_base,
            key='test-key',
            retry=1,
            timeout=10,
            max_tokens=2048,
            extra_body={
                'thinking': {'type': 'enabled'},
                'output_config': {'effort': 'low'},
                'top_p': 0.3,
            },
        )
        assert claude_override.generate(
            'hello', call_id=plan_bench_call_id(3, 'prediction', 0)
        ) == 'ok'
        override_payload = handler.payloads[2]
        assert override_payload['thinking'] == {'type': 'enabled'}
        assert override_payload['output_config'] == {'effort': 'low'}
        assert override_payload['top_p'] == pytest.approx(0.3)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_deepseek_judge_uses_pinned_extra_body_thinking_default():
    server, handler, thread = _start_payload_server()
    api_base = f'http://127.0.0.1:{server.server_port}/chat/completions'
    dataset = object.__new__(ImageMixedQADataset)
    common = dict(
        model='deepseek-v4-flash',
        key='test-key',
        api_base=api_base,
        retry=1,
        timeout=10,
        max_tokens=2048,
    )
    try:
        dataset.build_judge_model(**common)
        default_payload = handler.payloads[-1]
        assert default_payload['reasoning_effort'] == 'high'
        assert default_payload['thinking'] == {'type': 'enabled'}

        handler.payloads.clear()
        dataset.build_judge_model(**dict(common, extra_body={'top_p': 0.5}))
        unrelated_payload = handler.payloads[-1]
        assert unrelated_payload['top_p'] == pytest.approx(0.5)
        assert 'thinking' not in unrelated_payload

        handler.payloads.clear()
        dataset.build_judge_model(**dict(
            common,
            extra_body={'top_p': 0.4, 'thinking': {'type': 'disabled'}},
        ))
        explicit_payload = handler.payloads[-1]
        assert explicit_payload['top_p'] == pytest.approx(0.4)
        assert explicit_payload['thinking'] == {'type': 'disabled'}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_plan_bench_wrapper_forwards_per_call_request_kwargs():
    server, handler, thread = _start_payload_server()
    try:
        wrapper = PlanBenchOpenAIWrapper(
            model='mock-model',
            api_base=f'http://127.0.0.1:{server.server_port}/chat/completions',
            key='test-key',
            retry=1,
            timeout=10,
            max_tokens=2048,
            top_p=0.1,
        )
        assert wrapper.generate(
            'hello',
            call_id=plan_bench_call_id(5, 'judge', 0),
            top_p=0.8,
            seed=99,
            max_tokens=32,
        ) == 'ok'
        payload = handler.payloads[0]
        assert payload['top_p'] == pytest.approx(0.8)
        assert payload['seed'] == 99
        assert payload['max_tokens'] == 32
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_runner_export_retains_completed_refusal_prediction(tmp_path, monkeypatch):
    work_dir = tmp_path / 'work'
    run_dir = work_dir / 'planbench-parity' / 'run-1'
    run_dir.mkdir(parents=True)
    refusal = 'Failed to obtain answer via API. I cannot interpret the image.'
    (run_dir / 'status.json').write_text(
        json.dumps({'datasets': {'Plan-Bench': {'prediction_file': 'mock_Plan-Bench.tsv'}}}),
        encoding='utf-8',
    )
    pd.DataFrame([{'index': 1, 'prediction': refusal}]).to_csv(
        run_dir / 'mock_Plan-Bench.tsv', sep='\t', index=False
    )
    pd.DataFrame([{'index': 1, 'hit': 0, 'log': 'Judge: Incorrect.'}]).to_csv(
        run_dir / 'mock_result.tsv', sep='\t', index=False
    )
    pd.DataFrame([{'split': 'none', 'Overall': 0.0, 'observation': 0.0}]).to_csv(
        run_dir / 'mock_acc.csv', index=False
    )
    dataset = type('Dataset', (), {'data': pd.DataFrame([{
        'index': 1,
        'category': 'observation',
        'category_2': 'Spatial Relations',
        'question_type': 'open',
    }])})()
    monkeypatch.delenv('COMPASSISTANT_REPRODUCTION_BASELINES', raising=False)
    monkeypatch.delenv('COMPASSISTANT_SAMPLE_RESULTS', raising=False)
    import plan_bench_runner
    output = tmp_path / 'export.json'
    payload = plan_bench_runner.export_results(dataset, str(work_dir), ['1'], str(output))
    assert payload['sample_results'][0]['prediction'] == refusal
    assert payload['sample_results'][0]['score'] == 0
    assert payload['metrics']['Overall'] == pytest.approx(0.0)


def test_model_url_applies_injected_version_to_complete_endpoint(monkeypatch):
    import plan_bench_runner

    monkeypatch.setenv('REPRODUCTION_API_VERSION', '2026-01-01')
    assert plan_bench_runner._chat_completions_url(
        'https://example.test/v1/chat/completions?route=model'
    ) == 'https://example.test/v1/chat/completions?route=model&api-version=2026-01-01'
    assert plan_bench_runner._chat_completions_url(
        'https://example.test/v1/chat/completions?api-version=operator'
    ) == 'https://example.test/v1/chat/completions?api-version=operator'


def test_judge_url_applies_injected_version_to_complete_endpoint(monkeypatch):
    import plan_bench_runner

    monkeypatch.setenv('JUDGE_API_VERSION', '2026-02-02')
    assert plan_bench_runner._judge_chat_url(
        'https://example.test/v1/chat/completions?route=judge'
    ) == 'https://example.test/v1/chat/completions?route=judge&api-version=2026-02-02'
    assert plan_bench_runner._judge_chat_url(
        'https://example.test/v1/chat/completions?api-version=operator'
    ) == 'https://example.test/v1/chat/completions?api-version=operator'


def test_runner_native_judge_request_preserves_query_and_filters_nested_controls(
    tmp_path, monkeypatch
):
    rows = _full_fixture_rows()
    manifest = _manifest_for_fixture(tmp_path, rows)
    answers = {row['question'].strip(): row['answer'] for row in rows}
    answers['Synthetic open question 184'] = 'judge-equivalent-answer'
    server, handler, thread = _start_server(answers)
    monkeypatch.delenv('JUDGE_API_VERSION', raising=False)
    nested_reserved = {
        'model': 'hijacked-model',
        'messages': [{'role': 'user', 'content': 'hijacked prompt'}],
        'stop': ['BLOCKED'],
        'n': 7,
        'stream': True,
        'max_tokens': 3,
        'max_completion_tokens': 4,
        'api_base': 'http://127.0.0.1:1/not-used',
        'retry': 1,
        'timeout': 1,
    }
    try:
        result, _ = _run_runner(
            tmp_path,
            manifest,
            monkeypatch,
            server.server_port,
            extra_env={
                'JUDGE_API_BASE': (
                    f'http://127.0.0.1:{server.server_port}/openai/deployments/plan'
                    '?route=judge&api-version=operator#fragment'
                ),
                'REPRODUCTION_REQUEST_KWARGS': json.dumps({
                    'temperature': 0.15,
                    'extra_body': dict(nested_reserved, presence_penalty=0.2),
                }),
                'JUDGE_REQUEST_KWARGS': json.dumps({
                    'extra_body': dict(nested_reserved, top_k=13),
                }),
            },
        )
        assert result['sample_ids'] == ['1', '184']
        assert [item['score'] for item in result['sample_results']] == [1, 1]

        judge_requests = [
            item for item in handler.requests if 'You are a strict judge' in item['text']
        ]
        assert len(judge_requests) == 1
        judge_request = judge_requests[0]
        assert judge_request['path'] == (
            '/openai/deployments/plan/chat/completions'
            '?route=judge&api-version=operator'
        )
        judge_payload = judge_request['payload']
        assert judge_payload['model'] == 'mock-judge'
        assert judge_payload['top_k'] == 13
        assert judge_payload['max_tokens'] == 2048
        assert 'hijacked prompt' not in json.dumps(judge_payload)
        for key in ('stop', 'n', 'stream', 'max_completion_tokens', 'api_base', 'retry', 'timeout'):
            assert key not in judge_payload

        model_requests = [
            item for item in handler.requests
            if 'You are a strict judge' not in item['text']
            and 'You are an answer extractor' not in item['text']
            and item['text'].strip() != 'hello'
        ]
        assert len(model_requests) == 2
        for item in model_requests:
            payload = item['payload']
            assert item['path'] == '/v1/chat/completions'
            assert payload['model'] == 'mock-model'
            assert payload['temperature'] == pytest.approx(0.15)
            assert payload['presence_penalty'] == pytest.approx(0.2)
            assert payload['max_tokens'] == 16384
            assert 'hijacked prompt' not in json.dumps(payload)
            for key in ('stop', 'n', 'stream', 'max_completion_tokens', 'api_base', 'retry', 'timeout'):
                assert key not in payload
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_request_kwargs_reject_non_mapping_extra_body(monkeypatch):
    import plan_bench_runner

    monkeypatch.setenv('TEST_REQUEST_KWARGS', json.dumps({'extra_body': ['not', 'an', 'object']}))
    with pytest.raises(ValueError, match='extra_body must contain a JSON object'):
        plan_bench_runner.load_request_kwargs('TEST_REQUEST_KWARGS')


def _manifest_for_fixture(tmp_path, rows):
    root = tmp_path / 'fixture_data'
    _write_dataset(str(root), rows)
    items = [{
        'id': 'questions',
        'original_source': 'repository:E1:questions.tsv',
        'path': str(root / 'Plan-Bench.tsv'),
    }]
    seen = set()
    for row in rows:
        for reference in str(row['question_image']).split(','):
            reference = reference.strip()
            if reference in seen:
                continue
            seen.add(reference)
            items.append({
                'id': reference.split('/')[-1].rsplit('.', 1)[0],
                'original_source': f'repository:E1:{reference}',
                'path': str(root / reference),
            })
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'items': items}), encoding='utf-8')
    return manifest


def _run_runner(tmp_path, manifest, monkeypatch, port, extra_env=None):
    run_root = tmp_path / 'run_root'
    run_root.mkdir(exist_ok=True)
    subset = tmp_path / 'subset.json'
    subset.write_text(json.dumps(['1', '184']), encoding='utf-8')
    output = tmp_path / 'runner_output.json'
    samples = tmp_path / 'runner_samples.json'
    env = os.environ.copy()
    env.update({
        'COMPASSISTANT_RUN_DIR': str(run_root),
        'COMPASSISTANT_DATASET_MANIFEST': str(manifest),
        'COMPASSISTANT_ALIGNMENT_OUTPUT': str(output),
        'COMPASSISTANT_SAMPLE_RESULTS': str(samples),
        'COMPASSISTANT_ALIGNMENT_SUBSET': str(subset),
        'COMPASSISTANT_REPRODUCTION_MODE': 'execute',
        'REPRODUCTION_API_BASE': f'http://127.0.0.1:{port}/v1',
        'REPRODUCTION_MODEL': 'mock-model',
        'REPRODUCTION_API_KEY': 'test-key',
        'JUDGE_API_BASE': f'http://127.0.0.1:{port}/v1',
        'JUDGE_MODEL': 'mock-judge',
        'JUDGE_API_KEY': 'test-key',
        'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS': '60',
        'PRED_FORMAT': 'tsv',
        'EVAL_FORMAT': 'csv',
    })
    if extra_env:
        env.update(extra_env)
    completed = subprocess.run(
        [sys.executable, 'plan_bench_runner.py'],
        cwd=osp.dirname(osp.dirname(osp.abspath(__file__))),
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    return json.loads(output.read_text(encoding='utf-8')), json.loads(samples.read_text(encoding='utf-8'))


def test_runner_preflight_and_execute_with_mock_provider(tmp_path):
    rows = _full_fixture_rows()
    manifest = _manifest_for_fixture(tmp_path, rows)
    answers = {row['question'].strip(): row['answer'] for row in rows}
    answers['Synthetic open question 184'] = 'judge-equivalent-answer'
    server, handler, thread = _start_server(answers)
    try:
        run_root = tmp_path / 'preflight_root'
        run_root.mkdir()
        preflight_output = tmp_path / 'preflight.json'
        env = os.environ.copy()
        env.update({
            'COMPASSISTANT_RUN_DIR': str(run_root),
            'COMPASSISTANT_DATASET_MANIFEST': str(manifest),
            'COMPASSISTANT_ALIGNMENT_OUTPUT': str(preflight_output),
            'COMPASSISTANT_REPRODUCTION_MODE': 'preflight',
            'COMPASSISTANT_REPRODUCTION_BASELINES': '[]',
        })
        completed = subprocess.run(
            [sys.executable, 'plan_bench_runner.py'],
            cwd=osp.dirname(osp.dirname(osp.abspath(__file__))),
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
        )
        assert completed.returncode == 0, completed.stderr[-4000:]
        preflight = json.loads(preflight_output.read_text(encoding='utf-8'))
        assert preflight['status'] == 'ready'
        assert preflight['expected_evidence'] == {'sample_count': 699, 'prediction_count': 699}
        assert preflight['evaluation_scope']['sample_ids'] == sorted(
            preflight['evaluation_scope']['sample_ids']
        )
        assert len(preflight['evaluation_scope']['sample_ids']) == 699

        result, samples = _run_runner(
            tmp_path,
            manifest,
            None,
            server.server_port,
            extra_env={
                'REPRODUCTION_REQUEST_KWARGS': json.dumps({
                    'temperature': 0.25,
                    'top_p': 0.37,
                    'seed': 1234,
                    'stream': True,
                    'api_base': 'http://127.0.0.1:1/not-used',
                    'retry': 1,
                    'timeout': 1,
                    'max_tokens': 1,
                }),
                'JUDGE_REQUEST_KWARGS': json.dumps({
                    'top_p': 0.21,
                    'seed': 4321,
                    'stream': True,
                    'api_base': 'http://127.0.0.1:1/not-used',
                    'retry': 1,
                    'timeout': 1,
                    'max_tokens': 1,
                }),
            },
        )
        assert result['sample_ids'] == ['1', '184']
        assert [item['prediction'] for item in result['sample_results']] == ['B', 'judge-equivalent-answer']
        assert [item['score'] for item in result['sample_results']] == [1, 1]
        assert result['metrics']['Overall'] == pytest.approx(1.0)
        assert result['metrics']['observation'] == pytest.approx(1.0)
        assert set(result['undefined_metrics']) == {'temporal', 'planning'}
        assert samples['items'][1]['sample_id'] == '184'
        judge_prompts = [item['text'] for item in handler.requests if 'You are a strict judge' in item['text']]
        assert len(judge_prompts) == 1
        assert 'Synthetic hint 184 unique-token-184' in judge_prompts[0]
        judge_call_ids = [
            item['headers'].get('x-compassistant-judge-call-id')
            for item in handler.requests if 'You are a strict judge' in item['text']
        ]
        assert judge_call_ids == [plan_bench_call_id(184, 'judge', 0)]
        model_prompts = [
            item['text'] for item in handler.requests
            if 'You are a strict judge' not in item['text']
            and 'You are an answer extractor' not in item['text']
            and item['text'].strip() != 'hello'
        ]
        assert len(model_prompts) == 2
        assert all('unique-token-184' not in prompt for prompt in model_prompts)
        model_call_ids = [
            item['headers'].get('x-compassistant-judge-call-id')
            for item in handler.requests
            if 'You are a strict judge' not in item['text']
            and 'You are an answer extractor' not in item['text']
            and item['text'].strip() != 'hello'
        ]
        assert set(model_call_ids) == {
            plan_bench_call_id(1, 'prediction', 0),
            plan_bench_call_id(184, 'prediction', 0),
        }
        model_request_items = [
            item for item in handler.requests
            if 'You are a strict judge' not in item['text']
            and 'You are an answer extractor' not in item['text']
            and item['text'].strip() != 'hello'
        ]
        assert len(model_request_items) == 2
        for item in model_request_items:
            payload = item['payload']
            assert payload['temperature'] == pytest.approx(0.25)
            assert payload['top_p'] == pytest.approx(0.37)
            assert payload['seed'] == 1234
            assert payload['max_tokens'] == 16384
            assert 'stream' not in payload
            assert 'api_base' not in payload
            assert 'retry' not in payload
        judge_request_items = [
            item for item in handler.requests if 'You are a strict judge' in item['text']
        ]
        assert len(judge_request_items) == 1
        judge_payload = judge_request_items[0]['payload']
        assert judge_payload['top_p'] == pytest.approx(0.21)
        assert judge_payload['seed'] == 4321
        assert judge_payload['max_tokens'] == 2048
        assert 'stream' not in judge_payload
        assert 'api_base' not in judge_payload
        assert 'retry' not in judge_payload
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_smoke_mode_honors_frozen_subset(tmp_path):
    rows = _full_fixture_rows()
    manifest = _manifest_for_fixture(tmp_path, rows)
    answers = {row['question'].strip(): row['answer'] for row in rows}
    answers['Synthetic open question 184'] = 'judge-equivalent-answer'
    server, handler, thread = _start_server(answers)
    try:
        result, _ = _run_runner(
            tmp_path,
            manifest,
            None,
            server.server_port,
            extra_env={
                'COMPASSISTANT_REPRODUCTION_MODE': 'smoke',
                'COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT': '1',
            },
        )
        assert result['sample_ids'] == ['1', '184']
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


