import json
import math
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlmeval.dataset.agentvqa import (  # noqa: E402
    REVISION,
    SUBSETS,
    AgentVQA,
    manifest_dataset_ids,
)


def _load_subset(path):
    if not path:
        return None
    value = Path(path).read_text(encoding='utf-8').strip()
    if not value:
        return None
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        payload = [line.strip() for line in value.splitlines() if line.strip()]
    if isinstance(payload, dict):
        payload = (
            payload.get('sample_ids')
            or payload.get('selected_ids')
            or payload.get('ids')
        )
    if not isinstance(payload, list) or not payload:
        raise ValueError('Alignment subset must contain a non-empty sample_ids list')
    result = [str(sample_id) for sample_id in payload]
    if len(set(result)) != len(result):
        raise ValueError('Alignment subset sample_ids must be unique')
    return result


def _alignment_subset():
    return _load_subset(
        os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST')
        or os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET')
    )


def _scope_ids(full_ids, subset):
    return list(full_ids if subset is None else subset)


def _baseline_ids():
    raw = os.environ.get('COMPASSISTANT_REPRODUCTION_BASELINES', '').strip()
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = [item for item in raw.replace(',', ' ').split() if item]
    if isinstance(value, dict):
        value = list(value)
    if not isinstance(value, list):
        raise ValueError('COMPASSISTANT_REPRODUCTION_BASELINES must be a list')
    return [str(item) for item in value]


_REQUEST_KEYS = {'temperature', 'reasoning_effort', 'thinking', 'thinking_budget', 'extra_body'}
_FORBIDDEN_EXTRA_BODY_KEYS = {
    'class',
    'model',
    'api_base',
    'key',
    'retry',
    'wait',
    'timeout',
    'verbose',
    'messages',
    'input',
    'contents',
    'stream',
    'api_key',
    'authorization',
    'headers',
    'tools',
    'system_prompt',
    'custom_prompt',
    'video_llm',
    'local_media',
    'response_charset',
    'img_size',
    'total_img_size',
    'max_file_size',
    'convert_rgb',
    'max_tokens',
    'max_completion_tokens',
    'max_output_tokens',
}


def _request_kwargs():
    raw = os.environ.get('REPRODUCTION_REQUEST_KWARGS', '').strip()
    if not raw:
        return {}
    try:
        values = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError('REPRODUCTION_REQUEST_KWARGS must be a JSON object') from error
    if not isinstance(values, dict):
        raise ValueError('REPRODUCTION_REQUEST_KWARGS must be a JSON object')
    unknown = set(values) - _REQUEST_KEYS
    if unknown:
        raise ValueError(f'Unsupported REPRODUCTION_REQUEST_KWARGS fields: {sorted(unknown)}')
    result = {}
    if values.get('temperature') is not None:
        temperature = values['temperature']
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
        ):
            raise ValueError('temperature must be a finite number or null')
        result['temperature'] = float(temperature)
    if values.get('reasoning_effort') is not None:
        reasoning_effort = values['reasoning_effort']
        if not isinstance(reasoning_effort, str) or not reasoning_effort.strip():
            raise ValueError('reasoning_effort must be a non-empty string or null')
        result['reasoning_effort'] = reasoning_effort
    if values.get('thinking') is not None:
        thinking = values['thinking']
        if thinking not in {'enabled', 'disabled', 'adaptive'}:
            raise ValueError('thinking must be enabled, disabled, adaptive, or null')
        result['thinking'] = thinking
    if values.get('thinking_budget') is not None:
        thinking_budget = values['thinking_budget']
        if isinstance(thinking_budget, bool) or not isinstance(thinking_budget, int):
            raise ValueError('thinking_budget must be an integer or null')
        result['thinking_budget'] = thinking_budget
    if values.get('extra_body') is not None:
        extra_body = values['extra_body']
        if not isinstance(extra_body, dict):
            raise ValueError('extra_body must be a JSON object or null')
        forbidden = _FORBIDDEN_EXTRA_BODY_KEYS & set(extra_body)
        if forbidden:
            raise ValueError(f'extra_body cannot override: {sorted(forbidden)}')
        result['extra_body'] = extra_body
    return result


def _model_config():
    protocol = os.environ.get('REPRODUCTION_PROTOCOL', 'openai-chat')
    if protocol != 'openai-chat':
        raise ValueError(f'AgentVQA reproduction supports the OpenAI chat protocol, got {protocol}')
    base = os.environ.get('REPRODUCTION_API_BASE', '').rstrip('/')
    if not base:
        raise ValueError('REPRODUCTION_API_BASE is required')
    if not base.endswith('/chat/completions'):
        base += '/chat/completions'
    timeout = int(float(os.environ.get('COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS', '900')))
    model = os.environ['REPRODUCTION_MODEL']
    config = {
        'class': 'AgentVQAOpenAIAPI',
        'model': model,
        'api_base': base,
        'key': os.environ.get('REPRODUCTION_API_KEY', ''),
        'temperature': None,
        'retry': 99,
        'wait': 5,
        'timeout': timeout,
        'verbose': False,
        'stream': False,
        'video_llm': False,
        'local_media': False,
    }
    if model.lower().startswith(('gpt-5', 'gpt-6', 'o1', 'o3', 'o4')):
        config['max_tokens'] = None
        config['max_completion_tokens'] = 4096
    else:
        config['max_tokens'] = 4096
    settings = _request_kwargs()
    if 'temperature' in settings:
        config['temperature'] = settings['temperature']
    if 'reasoning_effort' in settings:
        config['reasoning_effort'] = settings['reasoning_effort']
    if 'thinking' in settings:
        thinking = {'type': settings['thinking']}
        if 'thinking_budget' in settings:
            thinking['budget_tokens'] = settings['thinking_budget']
        config['thinking'] = thinking
    config.update(settings.get('extra_body') or {})
    return config


def _dataset_config(sample_ids):
    config = {
        'class': 'AgentVQA',
        'dataset': 'AgentVQA',
        'revision': REVISION,
        'request_reasoning': False,
        'coordinate_format_mode': 'unit-xy',
        'video_mode': 'frames',
        'native_supported': False,
        'num_frames': 32,
        'image_limit': 500,
        'max_side': 0,
        'jpeg_quality': 80,
        'image_grid_factor': 1,
        'qwen_max_pixels': 1003520,
        'preflight_media': True,
    }
    manifest = os.environ.get('COMPASSISTANT_DATASET_MANIFEST')
    if manifest:
        config['dataset_manifest'] = manifest
    if sample_ids is not None:
        config['sample_ids'] = sample_ids
    return config


def _catalog_ids():
    dataset = AgentVQA(
        dataset_manifest=os.environ.get('COMPASSISTANT_DATASET_MANIFEST'),
        preflight_media=False,
    )
    return dataset.sample_ids


def _atomic_json(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + f'.{uuid.uuid4().hex}.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temporary, target)


def _output_root(invocation):
    configured = os.environ.get('MMEVAL_ROOT', '').strip()
    if configured:
        root = Path(configured).expanduser()
        if not root.is_absolute():
            root = ROOT / root
    else:
        root = Path(invocation)
    return root.resolve()


def _prediction_artifacts(work_dir):
    return sorted(
        Path(work_dir).rglob('AgentVQA_Model_AgentVQA.json'),
        key=lambda path: path.stat().st_mtime,
    )


def _preflight():
    subset = _alignment_subset()
    full_ids = _catalog_ids()
    if subset is not None:
        unknown = set(subset) - set(full_ids)
        if unknown:
            raise ValueError(f'Unknown alignment sample_ids: {sorted(unknown)}')
    selected = _scope_ids(full_ids, subset)
    result_ids = _baseline_ids()
    dataset_ids = manifest_dataset_ids(os.environ.get('COMPASSISTANT_DATASET_MANIFEST'))
    if not dataset_ids:
        raise ValueError('COMPASSISTANT_DATASET_MANIFEST must contain dataset item ids')
    output = {
        'status': 'ready',
        'result_ids': result_ids,
        'evaluation_scope': {'dataset_ids': dataset_ids, 'sample_ids': selected},
        'expected_evidence': {'sample_count': len(selected), 'prediction_count': len(selected)},
    }
    _atomic_json(os.environ['COMPASSISTANT_ALIGNMENT_OUTPUT'], output)


def _smoke_selection(full_ids, mode):
    if mode != 'smoke':
        return None
    raw = os.environ.get('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT', '').strip()
    if not raw:
        return None
    limit = int(raw)
    if limit < 1:
        raise ValueError('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT must be positive')
    return full_ids[:limit]


def _read_result_bundle(prediction_file):
    stem = prediction_file.with_suffix('')
    metrics_file = Path(str(stem) + '_metrics.json')
    results_file = Path(str(stem) + '_results.json')
    metrics = json.loads(metrics_file.read_text(encoding='utf-8'))
    items = json.loads(results_file.read_text(encoding='utf-8'))
    if not isinstance(items, list):
        raise ValueError('AgentVQA per-sample results must be a list')
    return metrics, items


def _execute():
    full_ids = _catalog_ids()
    subset = _alignment_subset()
    if subset is None:
        subset = _smoke_selection(full_ids, os.environ.get('COMPASSISTANT_REPRODUCTION_MODE', 'execute'))
    expected = _scope_ids(full_ids, subset)
    if subset is not None and (set(subset) - set(full_ids)):
        raise ValueError('Alignment subset contains unknown sample_ids')

    invocation = Path(os.environ.get('COMPASSISTANT_RUN_DIR', tempfile.gettempdir()))
    output_root = _output_root(invocation)
    output_root.mkdir(parents=True, exist_ok=True)
    work_dir = output_root / f'agentvqa-framework-{uuid.uuid4().hex}'
    work_dir.mkdir(parents=True, exist_ok=False)
    config = {'model': {'AgentVQA_Model': _model_config()}, 'data': {'AgentVQA': _dataset_config(subset)}}
    config_path = work_dir / 'agentvqa_config.json'
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')

    command = [
        sys.executable,
        str(ROOT / 'run.py'),
        '--config',
        str(config_path),
        '--work-dir',
        str(work_dir),
        '--api-nproc',
        '128',
        '--judge-api-nproc',
        '128',
        '--retry',
        '99',
        '--judge-retry',
        '99',
        '--mode',
        'all',
    ]
    environment = os.environ.copy()
    environment.pop('SPLIT_THINK', None)
    environment['MMEVAL_ROOT'] = str(work_dir)
    environment['PRED_FORMAT'] = 'json'
    environment['EVAL_FORMAT'] = 'json'
    environment['VLMEVAL_MIN_IMAGE_EDGE'] = '1'
    environment['VLMEVAL_MAX_IMAGE_SIZE'] = '1000000000'
    environment['VLMEVAL_LOCAL_MEDIA'] = '0'
    environment['LMDEPLOY_API_KEY'] = os.environ.get('REPRODUCTION_API_KEY', '')
    completed = subprocess.run(command, cwd=ROOT, env=environment, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f'vlmevalkit AgentVQA run failed with status {completed.returncode}')

    candidates = _prediction_artifacts(work_dir)
    if not candidates:
        raise RuntimeError('vlmevalkit AgentVQA run produced no prediction artifact')
    metrics, native_items = _read_result_bundle(candidates[-1])
    by_id = {str(item.get('sample_id')): item for item in native_items}
    sample_results = []
    for sample_id in expected:
        item = by_id.get(sample_id)
        if item is None:
            item = {
                'sample_id': sample_id,
                'index': sample_id,
                'prediction': None,
                'score': None,
                'correct': False,
                'valid_answer': False,
                'status': 'error',
                'error': 'Native run omitted the selected sample',
            }
        sample_results.append(item)

    overall = metrics.get('overall', {})
    exported_metrics = {
        'accuracy': overall.get('accuracy'),
        'coverage': overall.get('coverage'),
        'correct': overall.get('correct'),
        'answered': overall.get('answered'),
        'excluded': overall.get('excluded'),
        'total': overall.get('total'),
        'status_counts': overall.get('status_counts', {}),
        'overall': overall,
        'domains': metrics.get('domains', {}),
        'subsets': metrics.get('subsets', {}),
        'api_attempts': metrics.get('api_attempts'),
    }
    accuracy = overall.get('accuracy')
    result_ids = _baseline_ids()
    output = {
        'sample_ids': [item['sample_id'] for item in sample_results],
        'sample_results': sample_results,
        'metrics': exported_metrics,
        'results': [
            {'result_id': result_id, 'metric_key': 'overall.accuracy', 'value': accuracy}
            for result_id in result_ids
        ],
        'evidence': {
            'sample_count': len(sample_results),
            'prediction_count': len(sample_results),
        },
    }
    _atomic_json(os.environ['COMPASSISTANT_ALIGNMENT_OUTPUT'], output)
    sample_path = os.environ.get('COMPASSISTANT_SAMPLE_RESULTS')
    if sample_path:
        _atomic_json(sample_path, {'items': sample_results})


def main():
    mode = os.environ.get('COMPASSISTANT_REPRODUCTION_MODE', 'execute')
    if mode == 'preflight':
        _preflight()
    elif mode in {'smoke', 'execute'}:
        _execute()
    else:
        raise ValueError(f'Unknown reproduction mode: {mode}')


if __name__ == '__main__':
    main()
