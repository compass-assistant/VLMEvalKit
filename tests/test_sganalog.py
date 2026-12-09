import base64
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vlmeval.api.sganalog import SGAnalogAPI, SGAnalogClaudeAPI
from vlmeval.dataset.sganalog import PROMPT_V1, SGAnalog, load_sganalog_tasks
from vlmeval.dataset.utils.sganalog_compare import compare, parse

PNG = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9Zl1sAAAAASUVORK5CYII='
)
NETLIST = (
    'XM1 OUT IN VSS VSS sky130_fd_pr__nfet_01v8 L=0.15 W=1 nf=1\n'
    'XM2 OUT IN VDD VDD sky130_fd_pr__pfet_01v8 L=0.15 W=2 nf=1\n'
)
WRONG = (
    'XM1 OUT VSS VSS VSS sky130_fd_pr__nfet_01v8 L=0.15 W=1 nf=1\n'
    'XM2 OUT IN VDD VDD sky130_fd_pr__pfet_01v8 L=0.15 W=2 nf=1\n'
)


def make_benchmark(root, count=2):
    circuits = root / 'circuits'
    circuits.mkdir(parents=True)
    tasks = []
    for index in range(count):
        task_id = f'vlm{index:03d}'
        directory = circuits / task_id
        directory.mkdir()
        image = directory / f'{task_id}.png'
        blind = directory / f'{task_id}.blind.png'
        netlist = directory / f'{task_id}.spice'
        image.write_bytes(PNG)
        blind.write_bytes(PNG)
        netlist.write_text(NETLIST)
        tasks.append({
            'task_id': task_id,
            'repo_slug': 'acme__one',
            'sch_path': 'xschem/one.sch',
            'era': '2025',
            'tier': 'trivial',
            'n_actives': 2,
            'n_gt_devices': 2,
            'gt_netlist': f'circuits/{task_id}/{task_id}.spice',
            'image': f'circuits/{task_id}/{task_id}.png',
        })
    path = root / 'eval' / 'vlm' / 'tasks.jsonl'
    path.parent.mkdir(parents=True)
    path.write_text('\n'.join(json.dumps(task) for task in tasks) + '\n')
    (root / 'data').mkdir()
    (root / 'data' / 'commit_dates.csv').write_text(
        'shuttle,repo,commit,commit_date\ntt10,acme/one,deadbeef,2025-02-01\n'
    )
    return tasks


def prediction_file(path, rows):
    path.write_text(json.dumps(rows))
    return str(path)


def test_comparator_preserves_pinned_symmetry_rules(tmp_path):
    netlist = tmp_path / 'gt.spice'
    netlist.write_text(NETLIST)
    text = netlist.read_text()
    assert compare(text, text)['isomorphic']
    assert compare(text, text)['param_acc'] == 1.0
    renamed = text.replace('VDD', 'RAIL').replace('VSS', 'GNDX')
    assert compare(text, renamed)['isomorphic']
    swapped = text.replace('XM1 OUT IN VSS VSS', 'XM1 VSS IN OUT VSS')
    assert compare(text, swapped)['isomorphic']
    rewired = text.replace('XM1 OUT IN VSS VSS', 'XM1 OUT VSS VSS VSS')
    assert not compare(text, rewired)['isomorphic']
    resistor_gt = (
        'XR1 A X VSS sky130_fd_pr__res_xhigh_po_0p35 W=0.35 L=500\n'
        'XC1 X Y sky130_fd_pr__cap_mim_m3_1 W=5 L=5'
    )
    resistor_swap = resistor_gt.replace('XR1 A X VSS', 'XR1 X A VSS')
    capacitor_swap = resistor_gt.replace('XC1 X Y', 'XC1 Y X')
    assert compare(resistor_gt, resistor_swap)['isomorphic']
    assert not compare(resistor_gt, capacitor_swap)['isomorphic']


def test_dataset_loads_frozen_shape_and_builds_exact_image_prompt(tmp_path):
    make_benchmark(tmp_path)
    tasks = load_sganalog_tasks(data_root=str(tmp_path))
    dataset = SGAnalog(dataset='SGAnalog', data_root=str(tmp_path), strict=True)
    blinded = SGAnalog(dataset='SGAnalog_blinded', data_root=str(tmp_path), strict=True)
    assert [row['task_id'] for row in tasks] == ['vlm000', 'vlm001']
    assert dataset.data['question'].tolist() == [PROMPT_V1, PROMPT_V1]
    prompt = dataset.build_prompt(0)
    assert [item['type'] for item in prompt] == ['image', 'text']
    assert prompt[0]['value'].endswith('vlm000.png')
    assert prompt[1]['value'] == PROMPT_V1
    assert prompt[1]['sample_id'] == 'vlm000'
    assert blinded.build_prompt(0)[0]['value'].endswith('vlm000.blind.png')
    reversed_rows = load_sganalog_tasks(
        data_root=str(tmp_path), index_whitelist=['vlm001', 'vlm000']
    )
    assert [row['task_id'] for row in reversed_rows] == ['vlm001', 'vlm000']


def test_evaluator_keeps_empty_answers_in_denominator_and_emits_native_fields(tmp_path):
    make_benchmark(tmp_path)
    dataset = SGAnalog(dataset='SGAnalog', data_root=str(tmp_path))
    output = prediction_file(tmp_path / 'predictions.json', [
        {'index': 'vlm000', 'prediction': f'```spice\n{NETLIST}\n```'},
        {'index': 'vlm001', 'prediction': ''},
    ])
    metrics = dataset.evaluate(output, nproc=128, retry=99, cutoff='2025-01-01')
    assert metrics['Exact Isomorphism'] == 50.0
    assert metrics['Structural F1'] == 0.5
    assert metrics['W/L Accuracy'] == 1.0
    assert metrics['cutoff=post-2025-01-01|Exact Isomorphism'] == 50.0
    detail = Path(output.replace('.json', '_results.csv')).read_text()
    for field in (
        'task_id', 'parse_ok', 'n_dev_gt', 'n_dev_cand', 'device_f1',
        'net_sig_f1', 'isomorphic', 'iso_timeout', 'param_acc', 'structural',
    ):
        assert field in detail.splitlines()[0]
    assert SGAnalog.report_primary_metric(metrics) == {'Exact Isomorphism': 50.0}


def test_evaluator_omits_unscorable_wl_aggregates(tmp_path):
    make_benchmark(tmp_path)
    dataset = SGAnalog(dataset='SGAnalog', data_root=str(tmp_path))
    output = prediction_file(tmp_path / 'empty_predictions.json', [
        {'index': 'vlm000', 'prediction': ''},
        {'index': 'vlm001', 'prediction': ''},
    ])
    metrics = dataset.evaluate(output, nproc=128, retry=99)
    assert metrics['Exact Isomorphism'] == 0.0
    assert 'W/L Accuracy' not in metrics
    assert 'era=2025|W/L Accuracy' not in metrics
    assert 'tier=trivial|W/L Accuracy' not in metrics
    status = json.loads(Path(output.replace('.json', '_wl_status.json')).read_text())
    assert status['status'] == 'unscorable'
    for key in ('W/L Accuracy', 'era=2025|W/L Accuracy', 'tier=trivial|W/L Accuracy'):
        assert status['aggregates'][key]['status'] == 'unscorable'
        assert status['aggregates'][key]['denominator'] == 0
        assert status['aggregates'][key]['reason']


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status_code = status
        self.text = json.dumps(payload)

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f'{self.status_code}', response=self)

    def json(self):
        return self.payload


@pytest.mark.parametrize(('model', 'budget_key'), [
    ('gpt-5-test', 'max_completion_tokens'),
    ('gemini-test', 'max_tokens'),
])
def test_sganalog_api_payload_is_pinned_and_empty_answer_survives(
    tmp_path, monkeypatch, model, budget_key,
):
    image = tmp_path / 'image.png'
    image.write_bytes(PNG)
    captured = {}

    def post(url, headers, data, timeout):
        captured.update(url=url, headers=headers, payload=json.loads(data), timeout=timeout)
        return FakeResponse({
            'choices': [{'message': {'content': ''}, 'finish_reason': 'stop'}]
        })

    monkeypatch.setattr('vlmeval.api.sganalog.requests.post', post)
    api = SGAnalogAPI(
        model=model,
        api_base='http://mock.invalid/v1',
        key='secret',
        retry=2,
        timeout=7,
        max_tokens=16000,
        temperature=None,
        top_p=False,
    )
    answer = api.generate([
        {'type': 'image', 'value': str(image)},
        {'type': 'text', 'value': PROMPT_V1, 'sample_id': 'vlm000'},
    ])
    assert answer == {'prediction': '', 'extra_records': {'stop_reason': 'stop'}}
    assert captured['url'] == 'http://mock.invalid/v1/chat/completions'
    assert captured['headers']['Authorization'] == 'Bearer secret'
    assert captured['headers']['x-compassistant-judge-call-id'] == (
        'sga_vlm_tasks:vlm000:0:0'
    )
    assert captured['timeout'] == 7
    assert set(captured['payload']) == {'model', 'messages', budget_key}
    assert captured['payload'][budget_key] == 16000
    content = captured['payload']['messages'][0]['content']
    assert [item['type'] for item in content] == ['image_url', 'text']
    assert content[0]['image_url']['url'] == (
        'data:image/png;base64,' + base64.b64encode(PNG).decode('ascii')
    )
    assert content[1]['text'] == PROMPT_V1


def test_sganalog_api_preserves_completed_failure_marker_without_regeneration(
    monkeypatch,
):
    calls = []
    api = SGAnalogAPI(
        model='gpt-5-test', api_base='http://mock.invalid/v1',
        key='secret', retry=2, timeout=7,
    )
    marker = api.fail_msg
    assert marker == 'Failed to obtain answer via API. '
    completion = 'Provider completion before. ' + marker + 'Completion after.'

    def post(*args, **kwargs):
        calls.append(1)
        return FakeResponse({
            'choices': [{
                'message': {'content': completion},
                'finish_reason': 'stop',
            }]
        })

    monkeypatch.setattr('vlmeval.api.sganalog.requests.post', post)
    answer = api.generate([{'type': 'text', 'value': 'hello'}])
    assert answer == {
        'prediction': completion,
        'extra_records': {'stop_reason': 'stop'},
    }
    assert len(calls) == 1


def test_sganalog_api_keeps_explicit_endpoint_and_key_after_wrapper_init(monkeypatch):
    captured = {}
    monkeypatch.setenv('BOYUE', '1')
    monkeypatch.setenv(
        'BOYUE_API_BASE', 'http://boyue.invalid/v1/chat/completions'
    )
    monkeypatch.setenv('BOYUE_API_KEY', 'boyue-secret')

    def post(url, headers, data, timeout):
        captured.update(url=url, headers=headers, payload=json.loads(data))
        return FakeResponse({
            'choices': [{'message': {'content': 'ok'}, 'finish_reason': 'stop'}]
        })

    monkeypatch.setattr('vlmeval.api.sganalog.requests.post', post)
    api = SGAnalogAPI(
        model='ernie-test',
        api_base='http://explicit.invalid/v1',
        key='explicit-secret',
        retry=1,
        timeout=7,
    )
    answer = api.generate([{'type': 'text', 'value': 'hello'}])
    assert answer['prediction'] == 'ok'
    assert captured['url'] == 'http://explicit.invalid/v1/chat/completions'
    assert captured['headers']['Authorization'] == 'Bearer explicit-secret'


def test_sganalog_api_uses_native_retry_budget_for_http_errors(monkeypatch):
    calls = []
    monkeypatch.setattr('vlmeval.api.base.time.sleep', lambda _: None)

    def post(*args, **kwargs):
        calls.append(1)
        return FakeResponse({'error': 'bad request'}, status=400)

    monkeypatch.setattr('vlmeval.api.sganalog.requests.post', post)
    api = SGAnalogAPI(
        model='gpt-5-test', api_base='http://mock.invalid/v1',
        key='secret', retry=2, timeout=7,
    )
    with pytest.raises(Exception):
        api.generate([{'type': 'text', 'value': 'hello'}])
    assert len(calls) == 2


class FakeAnthropicBlock:
    def __init__(self, kind, text=''):
        self.type = kind
        self.text = text


class FakeAnthropicResponse:
    def __init__(self, blocks, stop_reason='end_turn'):
        self.content = blocks
        self.stop_reason = stop_reason


class FakeAnthropicStream:
    def __init__(self, response):
        self.response = response

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get_final_message(self):
        return self.response


class FakeAnthropicMessages:
    def __init__(self, captured, response):
        self.captured = captured
        self.response = response

    def stream(self, **payload):
        self.captured.append(payload)
        return FakeAnthropicStream(self.response)


class FakeAnthropicClient:
    def __init__(self, captured, response):
        self.messages = FakeAnthropicMessages(captured, response)


def test_sganalog_claude_api_payload_is_pinned_and_preserves_empty_text(
    tmp_path, monkeypatch,
):
    image = tmp_path / 'image.png'
    image.write_bytes(PNG)
    captured = []
    response = FakeAnthropicResponse([
        FakeAnthropicBlock('thinking', 'hidden'),
        FakeAnthropicBlock('text', ''),
    ])
    monkeypatch.setattr(
        SGAnalogClaudeAPI, '_create_fresh_client',
        lambda self: FakeAnthropicClient(captured, response),
    )
    api = SGAnalogClaudeAPI(
        model='claude-test', api_base='http://mock.invalid/v1',
        key='secret', retry=2, timeout=7, max_tokens=16000,
    )
    answer = api.generate([
        {'type': 'image', 'value': str(image)},
        {'type': 'text', 'value': PROMPT_V1, 'sample_id': 'vlm000'},
    ])
    assert answer == {'prediction': '', 'extra_records': {'stop_reason': 'end_turn'}}
    assert len(captured) == 1
    payload = captured[0]
    assert set(payload) == {'model', 'messages', 'max_tokens', 'extra_headers'}
    assert payload['extra_headers'] == {
        'x-compassistant-judge-call-id': 'sga_vlm_tasks:vlm000:0:0'
    }
    assert payload['model'] == 'claude-test'
    assert payload['max_tokens'] == 16000
    assert 'system' not in payload
    content = payload['messages'][0]['content']
    assert [item['type'] for item in content] == ['image', 'text']
    assert content[0]['source']['media_type'] == 'image/png'
    assert content[0]['source']['data'] == base64.b64encode(PNG).decode('ascii')
    assert content[1]['text'] == PROMPT_V1


def test_sganalog_claude_api_retries_transient_errors(monkeypatch):
    monkeypatch.setattr('time.sleep', lambda _: None)
    captured = []
    response = FakeAnthropicResponse([FakeAnthropicBlock('text', 'ok')])

    class FlakyClient:
        def __init__(self):
            self.calls = 0
            self.messages = self

        def stream(self, **payload):
            self.calls += 1
            captured.append(payload)
            if self.calls < 3:
                raise ConnectionError('reset')
            return FakeAnthropicStream(response)

    client = FlakyClient()
    monkeypatch.setattr(
        SGAnalogClaudeAPI, '_create_fresh_client', lambda self: client
    )
    api = SGAnalogClaudeAPI(
        model='claude-test', api_base='http://mock.invalid/v1',
        key='secret', retry=5, timeout=7,
    )
    answer = api.generate([{'type': 'text', 'value': 'hello'}])
    assert answer['prediction'] == 'ok'
    assert len(captured) == 3


def test_sganalog_api_transport_exhaustion_does_not_create_a_prediction(monkeypatch):
    calls = []
    monkeypatch.setattr('vlmeval.api.base.time.sleep', lambda _: None)

    def post(*args, **kwargs):
        calls.append(1)
        import requests
        raise requests.ConnectionError('down')

    monkeypatch.setattr('vlmeval.api.sganalog.requests.post', post)
    api = SGAnalogAPI(
        model='gpt-5-test', api_base='http://mock.invalid/v1',
        key='secret', retry=2, timeout=7,
    )
    with pytest.raises(Exception):
        api.generate([{'type': 'text', 'value': 'hello'}])
    assert len(calls) == 2


def test_native_run_cli_end_to_end_with_mocked_provider(tmp_path):
    import subprocess
    import sys

    make_benchmark(tmp_path)
    requests_seen = []
    headers_seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get('content-length', '0'))
            body = json.loads(self.rfile.read(length))
            requests_seen.append(body)
            headers_seen.append({key.lower(): value for key, value in self.headers.items()})
            content = '```spice\n' + NETLIST + '\n```'
            payload = json.dumps({
                'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}]
            }).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        target = Path(__file__).parents[1]
        work = tmp_path / 'work'
        config = tmp_path / 'config.json'
        config.write_text(json.dumps({
            'model': {
                'SGAnalogModel': {
                    'class': 'SGAnalogAPI',
                    'model': 'gpt-5-test',
                    'api_base': f'http://127.0.0.1:{server.server_port}/v1/chat/completions',
                    'key': 'secret',
                    'retry': 99,
                    'timeout': 30,
                    'max_tokens': 16000,
                }
            },
            'data': {
                'SGAnalog': {
                    'class': 'SGAnalog',
                    'dataset': 'SGAnalog',
                    'data_root': str(tmp_path),
                    'index_whitelist': ['vlm000'],
                }
            },
        }))
        env = {
            key: value for key, value in os.environ.items()
            if key not in ('MMEVAL_ROOT', 'HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy')
        }
        env.update({'PRED_FORMAT': 'json', 'EVAL_FORMAT': 'csv'})
        completed = subprocess.run(
            [
                sys.executable, str(target / 'run.py'),
                '--config', str(config),
                '--work-dir', str(work),
                '--api-nproc', '128',
                '--judge-api-nproc', '128',
                '--retry', '99',
                '--judge-retry', '99',
                '--mode', 'all',
            ],
            cwd=target,
            env=env,
            text=True,
            capture_output=True,
            timeout=300,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert len(requests_seen) == 1
        assert set(requests_seen[0]) == {'model', 'messages', 'max_completion_tokens'}
        assert headers_seen[0].get('x-compassistant-judge-call-id') == (
            'sga_vlm_tasks:vlm000:0:0'
        )
        predictions = list(work.rglob('SGAnalogModel_SGAnalog.json'))
        scores = list(work.rglob('SGAnalogModel_SGAnalog_score.json'))
        details = list(work.rglob('SGAnalogModel_SGAnalog_results.csv'))
        assert predictions and scores and details
        assert json.loads(scores[0].read_text())['Exact Isomorphism'] == 100.0
        records = json.loads(predictions[0].read_text())
        assert records[0]['index'] == 'vlm000'
        assert 'XM1' in records[0]['prediction']
    finally:
        server.shutdown()
        thread.join()

