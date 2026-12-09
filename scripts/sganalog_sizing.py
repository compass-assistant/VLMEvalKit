#!/usr/bin/env python3
"""Drive the pinned SGAnalog Task-2 sizing harness.

Task 2 stays on the official text-only simulation harness.  This wrapper loads
the frozen 17 sizing tasks, applies the documented ``out/sim_ui/netlists/`` ->
``circuits/`` deck erratum, stages a writable benchmark-shaped work directory,
and runs the pinned ``scripts/sizing_eval.py`` run/simulate/score stages.
"""
import argparse
import contextlib
import glob
import json
import os
import os.path as osp
import subprocess
import sys
import urllib.request
from urllib.parse import urlsplit

TARGET_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if TARGET_ROOT not in sys.path:
    sys.path.insert(0, TARGET_ROOT)

from vlmeval.dataset.utils import sganalog_sizing as sizing

NATIVE_RETRY = 99
TRANSIENT_STATUS = (429, 500, 502, 503, 504, 529)
RUNTIME_FAILURE_MARKERS = sizing.RUNTIME_FAILURE_MARKERS


def _chat_base(value):
    base = (value or '').rstrip('/')
    if base.endswith('/chat/completions'):
        base = base[:-len('/chat/completions')]
    return base


def _anthropic_base(value):
    return sizing.normalize_anthropic_base(value)


def _work_dir(args):
    return sizing.resolve_work_dir(args, TARGET_ROOT)


def _normalize_protocol(value):
    normalized = str(value or '').strip().lower()
    if normalized in ('anthropic', 'anthropic-messages', 'claude'):
        return 'anthropic'
    return 'openai-chat'


def _protocol(args):
    value = getattr(args, 'protocol', None)
    if not value:
        value = os.environ.get('REPRODUCTION_PROTOCOL')
    if not value:
        value = getattr(args, 'provider', None)
    return _normalize_protocol(value or 'openai-chat')


def _timeout(args):
    value = getattr(args, 'timeout', None)
    if value in (None, ''):
        value = os.environ.get(
            'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS', '900'
        )
    return max(1, int(float(value or 900)))


def _provider(args, official, model, protocol):
    if protocol == 'anthropic':
        return 'anthropic'
    provider = getattr(args, 'provider', None) or official.vlm_eval.infer_provider(model)
    provider = str(provider).strip().lower()
    if provider in ('anthropic', 'anthropic-messages', 'claude'):
        return 'openrouter'
    return provider


@contextlib.contextmanager
def _native_openai_transport(api_base, request_timeout):
    import urllib3

    previous = urllib.request.urlopen
    proxy = urllib.request.getproxies().get(urlsplit(api_base).scheme)
    manager = urllib3.ProxyManager(proxy) if proxy else urllib3.PoolManager()
    retries = urllib3.Retry(
        total=NATIVE_RETRY,
        connect=NATIVE_RETRY,
        read=NATIVE_RETRY,
        status=NATIVE_RETRY,
        other=NATIVE_RETRY,
        allowed_methods=None,
        status_forcelist=TRANSIENT_STATUS,
        backoff_factor=1.0,
        backoff_max=60,
        respect_retry_after_header=True,
        raise_on_status=True,
    )

    def configured_urlopen(request, data=None, timeout=None, *args, **kwargs):
        if isinstance(request, urllib.request.Request):
            url = request.full_url
            body = request.data if data is None else data
            headers = dict(request.header_items())
            method = request.get_method()
        else:
            url = str(request)
            body = data
            headers = {}
            method = 'GET' if data is None else 'POST'
        return manager.urlopen(
            method,
            url,
            body=body,
            headers=headers,
            preload_content=False,
            timeout=urllib3.Timeout(
                connect=request_timeout, read=request_timeout
            ),
            retries=retries,
            redirect=False,
        )

    urllib.request.urlopen = configured_urlopen
    try:
        yield
    finally:
        urllib.request.urlopen = previous


def _load_context(args):
    root = sizing.resolve_benchmark_root()
    if not root:
        raise RuntimeError(
            'Task 2 requires the pinned SGAnalog checkout; set '
            'COMPASSISTANT_BENCHMARK_DIR or SGANALOG_ROOT.'
        )
    manifest = sizing.manifest_index()
    tasks_file = manifest.get('sga_sizing_tasks') or osp.join(
        root, 'eval', 'sizing', 'tasks.jsonl'
    )
    tasks = sizing.load_sizing_tasks(tasks_file)
    work_dir = _work_dir(args)
    os.makedirs(work_dir, exist_ok=True)
    return root, manifest, tasks, work_dir


def _stage(root, manifest, tasks, work_dir):
    sizing.stage_workdir(work_dir, root, tasks, manifest)
    official = sizing.load_official(root, work_dir)
    sizing.validate_tasks(root, tasks, manifest, official)
    staged = sizing.load_sizing_tasks(
        osp.join(work_dir, 'eval', 'sizing', 'tasks.jsonl')
    )
    prompt_lengths = []
    for task in staged:
        prompt = official.build_prompt(task)
        if 'Topology (device sizes removed)' not in prompt or '```spice' not in prompt:
            raise ValueError(f"{task['task_id']}: PROMPT_S1 construction drifted")
        prompt_lengths.append(len(prompt))
    return official, prompt_lengths


def _model(args):
    return args.model or os.environ.get('REPRODUCTION_MODEL', '')


def _api_base(args):
    return _chat_base(args.api_base or os.environ.get('REPRODUCTION_API_BASE', ''))


def _api_key(args):
    return args.api_key or os.environ.get('REPRODUCTION_API_KEY', '')


def cmd_prepare(args):
    root, manifest, tasks, work_dir = _load_context(args)
    official, prompt_lengths = _stage(root, manifest, tasks, work_dir)
    payload = {
        'tasks': len(tasks),
        'work_dir': work_dir,
        'task_ids': [task['task_id'] for task in tasks],
        'prompt_lengths': prompt_lengths,
        'deck_prefix': sizing.CIRCUITS_PREFIX,
    }
    sizing.write_json(args.report or osp.join(work_dir, 'sizing_prepare.json'), payload)
    print(json.dumps(payload, indent=2))
    return official, tasks, work_dir


def cmd_run(args):
    tasks_path = osp.join(work_dir_for(args), 'eval', 'sizing', 'tasks.jsonl')
    if osp.isfile(tasks_path):
        official, tasks, work_dir = _staged_context(args)
    else:
        cmd_prepare(args)
        official, tasks, work_dir = _staged_context(args)
    model = _model(args)
    if not model:
        raise RuntimeError('Task 2 run requires REPRODUCTION_MODEL or --model')
    protocol = _protocol(args)
    provider = _provider(args, official, model, protocol)
    timeout = _timeout(args)
    outdir = osp.join(work_dir, 'eval', 'sizing', model.replace('/', '_'))
    if protocol == 'anthropic':
        import anthropic
        client_kwargs = dict(
            api_key=_api_key(args),
            timeout=timeout,
            max_retries=NATIVE_RETRY,
        )
        base_url = _anthropic_base(args.api_base or os.environ.get(
            'REPRODUCTION_API_BASE', ''
        ))
        if base_url:
            client_kwargs['base_url'] = base_url
        client = anthropic.Anthropic(**client_kwargs)

        def chat(base, key, payload_model, image, prompt, provider):
            with client.messages.stream(
                model=payload_model, max_tokens=16000,
                messages=[{'role': 'user', 'content': prompt}],
            ) as stream:
                response = stream.get_final_message()
            text = ''.join(
                block.text for block in response.content if block.type == 'text'
            )
            return text, response.stop_reason, 0, 0
        transport = contextlib.nullcontext()
    else:
        def chat(base, key, _model_name, image, prompt, provider):
            return official.vlm_eval.openai_compat_chat(
                base, key, model, image, prompt, provider
            )
        transport = _native_openai_transport(_api_base(args), timeout)
    with transport:
        payloads = sizing.run_requests(
            tasks,
            official.build_prompt,
            chat,
            _api_base(args),
            _api_key(args),
            model,
            provider,
            outdir,
            workers=sizing.DEFAULT_WORKERS,
        )
    print(json.dumps({
        'new_responses': len(payloads),
        'outdir': outdir,
        'model': model,
        'provider': provider,
    }, indent=2))
    return official, tasks, work_dir


def work_dir_for(args):
    return _work_dir(args)


def _staged_context(args):
    root, _manifest, _tasks, work_dir = _load_context(args)
    official = sizing.load_official(root, work_dir)
    tasks = sizing.load_sizing_tasks(
        osp.join(work_dir, 'eval', 'sizing', 'tasks.jsonl')
    )
    return official, tasks, work_dir


def cmd_start(args):
    _root, _manifest, _tasks, work_dir = _load_context(args)
    try:
        completed = subprocess.run(
            ['docker', 'compose', '-f', osp.join('env', 'docker-compose.yml'),
             'up', '-d', '--build'],
            cwd=work_dir,
            text=True,
            capture_output=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError('Task 2 simulation requires docker and the pinned image') from error
    if completed.returncode != 0:
        raise RuntimeError(
            'docker compose failed\nSTDOUT:\n' + completed.stdout[-3000:]
            + '\nSTDERR:\n' + completed.stderr[-3000:]
        )
    print(completed.stdout[-2000:])
    return work_dir


def _simulation_failure(deck_path, workdir, completed):
    return sizing.simulation_failure(deck_path, workdir, completed)


def _runtime_returncode(returncode):
    return sizing.runtime_returncode(returncode)


def _simulation_record_failure(record):
    return sizing.simulation_record_failure(record)


def _install_checked_simulation(official):
    def run_ngspice(deck_path, workdir):
        inner = (
            f"cd {workdir} && ulimit -f 102400 && "
            f"exec timeout 300 ngspice -b {osp.basename(deck_path)}"
        )
        try:
            completed = subprocess.run(
                official.COMPOSE + ['exec', '-T', 'bench'] + official.ENTRY
                + ['bash', '-c', inner],
                capture_output=True,
                text=True,
                timeout=420,
            )
        except FileNotFoundError as error:
            raise RuntimeError(
                'Task 2 simulation requires docker and the pinned image'
            ) from error
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f'Task 2 simulation runtime timed out for {deck_path}'
            ) from error
        failure = _simulation_failure(deck_path, workdir, completed)
        if failure:
            raise RuntimeError(
                failure + '\nSTDOUT:\n' + (completed.stdout or '')[-3000:]
                + '\nSTDERR:\n' + (completed.stderr or '')[-3000:]
            )
        return completed.returncode

    official.run_ngspice = run_ngspice


def cmd_simulate(args):
    official, _tasks, work_dir = _staged_context(args)
    model = _model(args)
    if not model:
        raise RuntimeError('Task 2 simulate requires REPRODUCTION_MODEL or --model')
    _install_checked_simulation(official)
    try:
        official.cmd_simulate(sizing.namespace(model=model))
    except FileNotFoundError as error:
        raise RuntimeError(
            'Task 2 simulation requires the pinned Docker image and ngspice'
        ) from error
    return official, work_dir


def cmd_score(args):
    official, _tasks, work_dir = _staged_context(args)
    model = _model(args)
    if not model:
        raise RuntimeError('Task 2 score requires REPRODUCTION_MODEL or --model')
    report = sizing.unscorable_simulation_report(
        work_dir, model, args.report or osp.join(work_dir, 'sizing_report.json')
    )
    if report is not None:
        print(json.dumps(report['metrics'], indent=2))
        return report
    safe_model = model.replace('/', '_')
    sim_dir = osp.join(work_dir, 'eval', 'sizing', safe_model)
    response_files = [
        path for path in glob.glob(osp.join(sim_dir, 'sz*.json'))
        if not path.endswith('.sim.json')
    ]
    simulation_files = glob.glob(osp.join(sim_dir, 'sz*.sim.json'))
    for path in simulation_files:
        failure = _simulation_record_failure(sizing.read_json(path))
        if failure:
            raise RuntimeError(
                'Task 2 simulation runtime failure before scoring: ' + failure
            )

    csv_path = osp.join(work_dir, 'data', 'sizing_eval_' + safe_model + '.csv')
    if osp.isfile(csv_path):
        os.remove(csv_path)
    official.cmd_score(sizing.namespace(model=model))
    if not osp.isfile(csv_path):
        raise RuntimeError(
            'official sizing scorer did not produce the requested model CSV: '
            + csv_path
        )
    rows = sizing.export_scored_rows(csv_path)
    if not rows:
        raise RuntimeError(
            'official sizing scorer produced no scored rows for the requested model'
        )
    metrics = sizing.aggregate_sizing(rows)
    metrics.update(sizing.sizing_klass_summary(rows))
    report = {
        'dataset_ids': ['sga_sizing_tasks'],
        'status': 'scored',
        'sample_ids': [row['task_id'] for row in rows],
        'sample_results': rows,
        'metrics': metrics,
        'evidence': {
            'sample_count': len(rows),
            'prediction_count': len(response_files),
            'simulated_count': len(simulation_files),
        },
    }
    sizing.write_json(args.report or osp.join(work_dir, 'sizing_report.json'), report)
    print(json.dumps(metrics, indent=2))
    return report


def cmd_all(args):
    cmd_prepare(args)
    cmd_run(args)
    cmd_start(args)
    cmd_simulate(args)
    return cmd_score(args)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)
    for name in ('prepare', 'run', 'start', 'simulate', 'score', 'all'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--work-dir')
        cmd.add_argument('--model')
        cmd.add_argument('--protocol')
        cmd.add_argument('--provider')
        cmd.add_argument('--api-base')
        cmd.add_argument('--api-key')
        cmd.add_argument('--timeout', type=int)
        cmd.add_argument('--report')
    args = parser.parse_args()
    if args.cmd == 'prepare':
        cmd_prepare(args)
    elif args.cmd == 'run':
        cmd_run(args)
    elif args.cmd == 'start':
        cmd_start(args)
    elif args.cmd == 'simulate':
        cmd_simulate(args)
    elif args.cmd == 'score':
        cmd_score(args)
    else:
        cmd_all(args)


if __name__ == '__main__':
    main()
