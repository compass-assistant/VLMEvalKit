"""SGAnalog Task 2: official text-only sizing harness adapter.

Task 2 is intentionally not a VLMEvalKit dataset.  The pinned benchmark defines
it as a single text prompt followed by ngspice simulation of both the human and
proposed sizings in the author's sky130A container.  This module loads the
frozen 17-task list, applies the documented ``tb_cir`` errata (the frozen paths
use the git-ignored ``out/sim_ui/netlists/`` prefix while the checked-in decks
live under ``circuits/``), stages a writable benchmark-shaped work directory,
and drives the pinned ``scripts/sizing_eval.py`` stages without editing the
read-only source checkout.
"""
import collections
import csv
import glob
import importlib.util
import json
import math
import os
import os.path as osp
import shutil
import stat
import sys
from concurrent.futures import ThreadPoolExecutor

TASK_COUNT = 17
DECK_PREFIX = 'out/sim_ui/netlists/'
CIRCUITS_PREFIX = 'circuits/'
DEFAULT_WORKERS = 128
NATIVE_RETRY = 99
RUNTIME_FAILURE_MARKERS = (
    'cannot connect to the docker daemon',
    'error during connect',
    'is the docker daemon running',
    'error response from daemon',
    'oci runtime exec failed',
    'executable file not found',
    'exec format error',
    'permission denied',
    'ngspice: command not found',
    'ngspice: not found',
    'docker: command not found',
    'docker: not found',
    'no such service',
    'is not running',
    'no such pdk',
)


def normalize_anthropic_base(value):
    """Match the native Anthropic client's endpoint normalization."""
    base = (value or '').rstrip('/')
    for suffix in ('/messages', '/responses', '/chat/completions', '/completions'):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break
    if base.endswith('/v1'):
        base = base[:-len('/v1')]
    return base


def resolve_work_dir(args, target_root):
    resolved = getattr(args, '_resolved_work_dir', None)
    if resolved:
        return resolved
    if args.work_dir:
        candidate = args.work_dir
    else:
        root = os.environ.get('COMPASSISTANT_RUN_DIR')
        if root:
            candidate = osp.join(root, 'sganalog-sizing')
        else:
            candidate = osp.join(
                os.environ.get('COMPASSISTANT_TARGET_DIR', target_root),
                'out_sganalog_sizing',
            )
    args._resolved_work_dir = osp.abspath(candidate)
    return args._resolved_work_dir


def read_json(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def write_json(path, payload):
    if not path:
        return
    parent = osp.dirname(osp.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write('\n')


def manifest_index(manifest_path=None):
    manifest_path = manifest_path or os.environ.get('COMPASSISTANT_DATASET_MANIFEST')
    if not manifest_path or not osp.isfile(manifest_path):
        return {}
    payload = read_json(manifest_path)
    items = payload.get('items', payload if isinstance(payload, list) else [])
    return {str(item['id']): str(item['path']) for item in items}


def _looks_like_root(candidate):
    return bool(candidate) and osp.isfile(
        osp.join(candidate, 'scripts', 'sizing_eval.py')
    ) and osp.isfile(osp.join(candidate, 'env', 'docker-compose.yml'))


def resolve_benchmark_root(data_root=None, manifest_path=None):
    for candidate in (
        data_root,
        os.environ.get('COMPASSISTANT_BENCHMARK_DIR'),
        os.environ.get('SGANALOG_ROOT'),
    ):
        if _looks_like_root(candidate):
            return osp.abspath(candidate)
    manifest_path = manifest_path or os.environ.get('COMPASSISTANT_DATASET_MANIFEST')
    if manifest_path and osp.isfile(manifest_path):
        payload = read_json(manifest_path)
        items = payload.get('items', payload if isinstance(payload, list) else [])
        for item in items:
            source = str(item.get('effective_source') or item.get('path') or '')
            if not source:
                continue
            parts = osp.normpath(source).split(os.sep)
            if 'circuits' in parts:
                root = osp.sep.join(parts[:parts.index('circuits')])
                if _looks_like_root(root):
                    return osp.abspath(root)
            if parts[-2:] == ['eval', 'sizing'] or parts[-1:] == ['tasks.jsonl']:
                root = osp.dirname(osp.dirname(osp.dirname(source)))
                if _looks_like_root(root):
                    return osp.abspath(root)
    return None


def remap_tb_cir(path):
    """Apply the frozen-deck erratum: out/sim_ui/netlists -> circuits."""
    value = str(path)
    if value.startswith(DECK_PREFIX):
        return CIRCUITS_PREFIX + value[len(DECK_PREFIX):]
    return value


def load_sizing_tasks(tasks_path, expected_count=TASK_COUNT):
    rows = []
    with open(tasks_path, encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    ids = [str(row['task_id']) for row in rows]
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f'expected {expected_count} sizing tasks, got {len(rows)}')
    if len(set(ids)) != len(ids):
        raise ValueError('sizing task IDs are not unique')
    return rows


def resolve_deck(task, root, manifest=None):
    relative = remap_tb_cir(task['tb_cir'])
    candidate = osp.join(root, relative) if root else None
    if candidate and osp.isfile(candidate):
        return candidate
    key = f"sga_{task['task_id']}_deck"
    manifest = manifest or {}
    if key in manifest and osp.isfile(manifest[key]):
        return manifest[key]
    raise FileNotFoundError(f"missing sizing deck for {task['task_id']}: {relative}")


def _copy_if_present(source, destination, executable=False):
    if source and osp.isfile(source):
        os.makedirs(osp.dirname(destination), exist_ok=True)
        shutil.copyfile(source, destination)
        if executable:
            mode = stat.S_IMODE(os.stat(source).st_mode)
            os.chmod(destination, mode | 0o111)
        return True
    return False


def stage_workdir(work_dir, root, tasks, manifest=None):
    """Stage a writable benchmark-shaped tree with corrected deck paths."""
    manifest = manifest or {}
    os.makedirs(osp.join(work_dir, 'eval', 'sizing'), exist_ok=True)
    os.makedirs(osp.join(work_dir, 'data'), exist_ok=True)
    os.makedirs(osp.join(work_dir, 'env'), exist_ok=True)
    os.makedirs(osp.join(work_dir, 'scripts'), exist_ok=True)
    os.makedirs(osp.join(work_dir, 'out'), exist_ok=True)

    staged = []
    for task in tasks:
        row = dict(task)
        relative = remap_tb_cir(row['tb_cir'])
        source = resolve_deck(row, root, manifest)
        destination = osp.join(work_dir, relative)
        os.makedirs(osp.dirname(destination), exist_ok=True)
        shutil.copyfile(source, destination)
        row['tb_cir'] = relative
        staged.append(row)
    tasks_path = osp.join(work_dir, 'eval', 'sizing', 'tasks.jsonl')
    with open(tasks_path, 'w', encoding='utf-8') as handle:
        for row in staged:
            handle.write(json.dumps(row) + '\n')

    data_files = {
        'sim_ui_tasks.json': manifest.get('sga_simui_tasks'),
        'commit_dates.csv': manifest.get('sga_commit_dates'),
    }
    for name, fallback in data_files.items():
        source = fallback if fallback and osp.isfile(fallback) else osp.join(root, 'data', name)
        if not _copy_if_present(source, osp.join(work_dir, 'data', name)):
            if name == 'sim_ui_tasks.json':
                raise FileNotFoundError(f'missing required {name}')

    for name in ('Dockerfile', 'docker-compose.yml'):
        source = osp.join(root, 'env', name)
        if not _copy_if_present(source, osp.join(work_dir, 'env', name)):
            raise FileNotFoundError(f'missing pinned environment file: {source}')
    script = osp.join(root, 'scripts', '_in_container.sh')
    if not _copy_if_present(
        script,
        osp.join(work_dir, 'scripts', '_in_container.sh'),
        executable=True,
    ):
        raise FileNotFoundError(f'missing pinned container wrapper: {script}')
    return tasks_path


def load_official(root, work_dir):
    """Import the pinned sizing harness and return to the staged work dir."""
    scripts = osp.join(root, 'scripts')
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    spec = importlib.util.spec_from_file_location(
        'sganalog_official_sizing_eval', osp.join(scripts, 'sizing_eval.py')
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    previous = os.getcwd()
    try:
        spec.loader.exec_module(module)
    finally:
        os.chdir(previous)
    os.chdir(work_dir)
    module.EVAL_DIR = osp.join('eval', 'sizing')
    module.TASKS = osp.join(module.EVAL_DIR, 'tasks.jsonl')
    module.SCRATCH = osp.join('out', 'sizing')
    module.COMPOSE = ['docker', 'compose', '-f', osp.join('env', 'docker-compose.yml')]
    return module


def validate_tasks(root, tasks, manifest=None, official=None):
    manifest = manifest or {}
    official = official or load_official(root, root)
    reference_mismatch = []
    for task in tasks:
        deck = resolve_deck(task, root, manifest)
        with open(deck, errors='ignore') as handle:
            parsed = official.parse_subckt(handle.read(), task['dut'])
        if parsed is None:
            raise ValueError(f"{task['task_id']}: DUT subcircuit {task['dut']} not found")
        expected = {device['name']: device['params'] for device in parsed['devices']}
        if expected != task['reference']:
            reference_mismatch.append(task['task_id'])
        if int(task['n_devices']) != len(parsed['devices']):
            raise ValueError(
                f"{task['task_id']}: n_devices={task['n_devices']} but parsed "
                f"{len(parsed['devices'])}"
            )
    if reference_mismatch:
        raise ValueError(
            'frozen reference sizes disagree with decks: ' + ', '.join(reference_mismatch)
        )
    return True


def run_requests(tasks, prompt_fn, chat, base, key, model, provider, outdir,
                 workers=DEFAULT_WORKERS):
    """Build prompts and execute one native chat call per task."""
    pending = []
    for task in tasks:
        destination = osp.join(outdir, str(task['task_id']) + '.json')
        if not osp.exists(destination):
            pending.append((task, destination))

    def one(item):
        task, destination = item
        prompt = prompt_fn(task)
        text, stop, _, _ = chat(base, key, model, None, prompt, provider)
        payload = dict(
            task_id=task['task_id'], model=model, prompt='PROMPT_S1',
            stop_reason=stop, text=text,
        )
        write_json(destination, payload)
        return payload

    os.makedirs(outdir, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, pending))


def runtime_returncode(returncode):
    return returncode < 0 or returncode in (124, 125, 126, 127) \
        or returncode >= 128


def simulation_failure(deck_path, workdir, completed):
    stem = osp.splitext(osp.basename(deck_path))[0]
    output = (completed.stdout or '') + '\n' + (completed.stderr or '')
    lowered = output.lower()
    if runtime_returncode(completed.returncode):
        return f'{stem} simulation infrastructure exited with {completed.returncode}'
    for marker in RUNTIME_FAILURE_MARKERS:
        if marker in lowered:
            return f'{stem} simulation infrastructure failed: {marker}'
    if stem == 'ref':
        host_workdir = workdir
        if str(workdir).startswith('/bench/'):
            host_workdir = str(workdir)[len('/bench/'):]
        raw_path = osp.join(host_workdir, 'ref.raw')
        if completed.returncode != 0:
            return f'reference simulation exited with {completed.returncode}'
        if not osp.isfile(raw_path):
            return 'reference simulation produced no waveform'
    return None


def simulation_record_failure(record):
    reference = record.get('ref') or {}
    if not reference.get('converged'):
        return f"{record.get('task_id', 'unknown')}: reference did not converge"
    model = record.get('model') or {}
    if runtime_returncode(int(model.get('rc', 0))):
        return (
            f"{record.get('task_id', 'unknown')}: model simulation infrastructure "
            f"exited with {model.get('rc')}"
        )
    return None


def unscorable_simulation_report(work_dir, model, report_path=None):
    """Return a no-record report for this model, or None when records exist."""
    safe_model = str(model).replace('/', '_')
    sim_dir = osp.join(work_dir, 'eval', 'sizing', safe_model)
    response_files = [
        path for path in glob.glob(osp.join(sim_dir, 'sz*.json'))
        if not path.endswith('.sim.json')
    ]
    if glob.glob(osp.join(sim_dir, 'sz*.sim.json')):
        return None
    metrics = aggregate_sizing([])
    metrics.update(sizing_klass_summary([]))
    report = {
        'dataset_ids': ['sga_sizing_tasks'],
        'status': 'unscorable',
        'reason': 'no simulation records for the requested model',
        'sample_ids': [],
        'sample_results': [],
        'metrics': metrics,
        'evidence': {
            'sample_count': 0,
            'prediction_count': len(response_files),
            'simulated_count': 0,
        },
    }
    write_json(report_path or osp.join(work_dir, 'sizing_report.json'), report)
    return report


def _to_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ('1', 'true', 'yes')


def _to_optional_float(value):
    if value is None or value == '':
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else result


def export_scored_rows(csv_path):
    rows = []
    if not osp.isfile(csv_path):
        return rows
    with open(csv_path, newline='', encoding='utf-8') as handle:
        for source in csv.DictReader(handle):
            row = {
                'task_id': str(source['task_id']),
                'klass': source.get('klass', ''),
                'repo': source.get('repo', ''),
                'sized': int(float(source['sized'])),
                'n_devices': int(float(source['n_devices'])),
                'ref_ok': _to_bool(source.get('ref_ok')),
                'model_ok': _to_bool(source.get('model_ok')),
                'out_vector': source.get('out_vector', ''),
                'swing_ratio': _to_optional_float(source.get('swing_ratio')),
                'gain_delta_db': _to_optional_float(source.get('gain_delta_db')),
                'score': float(source['score']),
            }
            rows.append(row)
    return rows


def aggregate_sizing(rows):
    if not rows:
        return {
            'sizing_score': None,
            'scored_tasks': 0,
            'converged_tasks': 0,
            'no_sizes_tasks': 0,
            'ref_not_converged_tasks': 0,
        }
    return {
        'sizing_score': round(100.0 * sum(row['score'] for row in rows) / len(rows), 4),
        'scored_tasks': len(rows),
        'converged_tasks': sum(bool(row['model_ok']) for row in rows),
        'no_sizes_tasks': sum(row['sized'] == 0 for row in rows),
        'ref_not_converged_tasks': sum(not row['ref_ok'] for row in rows),
    }


def sizing_klass_summary(rows):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[str(row['klass'])].append(row['score'])
    return {
        f'klass={klass}|sizing_score': round(100.0 * sum(values) / len(values), 4)
        for klass, values in sorted(groups.items())
    }


def namespace(**kwargs):
    from types import SimpleNamespace
    return SimpleNamespace(**kwargs)
