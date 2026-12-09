#!/usr/bin/env python3
"""Frozen Plan-Bench launch/export helper for VLMEvalKit.

This script only prepares local data roots, invokes the framework's native
run.py entrypoint with the benchmark configuration, and exports the native
prediction/scoring artifacts. It never scores predictions itself.
"""
import csv
import glob
import json
import math
import os
import os.path as osp
import subprocess
import sys
import traceback
import urllib.parse

TARGET_DIR = osp.dirname(osp.abspath(__file__))
RUN_PY = osp.join(TARGET_DIR, 'run.py')
DATASET_NAME = 'Plan-Bench'
DEFAULT_JUDGE_MODEL = 'deepseek-v4-flash'
DEFAULT_MAX_TOKENS = 16384
DEFAULT_JUDGE_MAX_TOKENS = 2048
NON_FORWARDED_REQUEST_KEYS = frozenset({
    'class', 'model', 'api_base', 'key', 'api_version', 'protocol', 'base_url',
    'retry', 'timeout', 'nproc',
    'verbose', 'system_prompt', 'fail_msg', 'use_azure', 'response_charset',
    'convert_rgb', 'img_size', 'total_img_size', 'max_file_size', 'img_detail',
    'stream', 'wait', 'messages', 'n', 'stop', 'max_tokens',
    'max_completion_tokens', 'dataset', 'use_vllm', 'use_verifier',
})


def env(name, default=None):
    value = os.environ.get(name)
    if value is None or value == '':
        return default
    return value


def run_dir():
    return env('COMPASSISTANT_RUN_DIR') or osp.join(TARGET_DIR, 'plan_bench_run')


def write_json(path, payload):
    os.makedirs(osp.dirname(osp.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fout:
        json.dump(payload, fout, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, 'r', encoding='utf-8') as fin:
        return json.load(fin)


def _filter_request_kwargs(payload, variable):
    filtered = {}
    for key, value in payload.items():
        key = str(key)
        if value is None or key in NON_FORWARDED_REQUEST_KEYS:
            continue
        if key == 'extra_body':
            if not isinstance(value, dict):
                raise ValueError(f'{variable} extra_body must contain a JSON object.')
            filtered[key] = {
                str(nested_key): nested_value
                for nested_key, nested_value in value.items()
                if nested_value is not None
                and str(nested_key) not in NON_FORWARDED_REQUEST_KEYS
            }
            continue
        filtered[key] = value
    return filtered


def load_request_kwargs(variable):
    raw = env(variable)
    if raw is None:
        return {}
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError) as err:
        raise ValueError(f'{variable} must contain a JSON object.') from err
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f'{variable} must contain a JSON object.')
    return _filter_request_kwargs(payload, variable)


def load_manifest():
    manifest_path = env('COMPASSISTANT_DATASET_MANIFEST')
    if not manifest_path:
        return None
    return load_json(manifest_path)


def _manifest_relative_path(item):
    original = str(item.get('original_source', ''))
    if original.startswith('repository:'):
        parts = original.split(':', 2)
        if len(parts) == 3 and parts[2]:
            return parts[2].replace('\\', '/')
    return osp.basename(str(item.get('path', '')))


def stage_lmu_data():
    """Create {run}/plan_bench_lmu/Plan-Bench.tsv plus the image/ tree."""
    manifest = load_manifest()
    root = env('LMUData') or osp.join(run_dir(), 'plan_bench_lmu')
    if manifest is None:
        tsv_path = osp.join(root, f'{DATASET_NAME}.tsv')
        if not osp.exists(tsv_path):
            raise FileNotFoundError(
                f'COMPASSISTANT_DATASET_MANIFEST is unset and {tsv_path} is missing.'
            )
        import pandas as pd

        from vlmeval.dataset.image_mixedqa import validate_plan_bench_metadata

        data = pd.read_csv(tsv_path, sep='\t', dtype=str, keep_default_na=False)
        validate_plan_bench_metadata(data, data_dir=root, check_images=True, require_full=True)
        return root

    os.makedirs(root, exist_ok=True)
    tsv_item = None
    image_items = []
    for item in manifest.get('items', []):
        source = str(item.get('original_source', ''))
        path = str(item.get('path', ''))
        if source.endswith('questions.tsv') or path.endswith('questions.tsv'):
            tsv_item = item
        elif source.endswith('.jpg') or source.endswith('.jpeg') or source.endswith('.png'):
            image_items.append(item)
    if tsv_item is None:
        raise RuntimeError('Dataset manifest does not contain the Plan-Bench questions.tsv artifact.')

    image_dir = osp.join(root, 'image')
    os.makedirs(image_dir, exist_ok=True)
    for item in image_items:
        relative = _manifest_relative_path(item)
        if relative.startswith('image/'):
            relative = relative[len('image/'):]
        rel_path = relative.replace('/', os.sep)
        destination = osp.abspath(osp.join(image_dir, rel_path))
        if not destination.startswith(osp.abspath(image_dir) + os.sep):
            raise RuntimeError(f'Refusing to stage an image outside image/: {relative}')
        source = osp.abspath(item['path'])
        if osp.lexists(destination):
            continue
        os.makedirs(osp.dirname(destination), exist_ok=True)
        os.symlink(source, destination)

    import pandas as pd

    data = pd.read_csv(tsv_item['path'], sep='\t', dtype=str, keep_default_na=False)
    rename = {}
    for column in list(data.columns):
        lower = str(column).strip().lower()
        if lower in {'options_a', 'option_a'}:
            rename[column] = 'A'
        elif lower in {'options_b', 'option_b'}:
            rename[column] = 'B'
        elif lower in {'options_c', 'option_c'}:
            rename[column] = 'C'
        elif lower in {'options_d', 'option_d'}:
            rename[column] = 'D'
    if rename:
        data = data.rename(columns=rename)
    if 'question_image' in data:
        data['question_image'] = [
            ','.join(part.strip().replace('\\', '/') for part in str(value).split(',') if part.strip())
            for value in data['question_image']
        ]
    prepared_tsv = osp.join(root, f'{DATASET_NAME}.tsv')
    data.to_csv(prepared_tsv, sep='\t', index=False, quoting=csv.QUOTE_ALL)

    from vlmeval.dataset.image_mixedqa import validate_plan_bench_metadata
    validate_plan_bench_metadata(data, data_dir=root, check_images=True, require_full=True)
    return root


def _with_api_version(base, version_variable, role):
    if not base:
        raise RuntimeError(f'A {role} API base URL is required for Plan-Bench execution.')
    parsed = urllib.parse.urlsplit(base.strip())
    path = parsed.path.rstrip('/')
    if not path.endswith('/chat/completions'):
        path += '/chat/completions'
    query = parsed.query
    api_version = env(version_variable)
    query_keys = {
        key.lower() for key, _ in urllib.parse.parse_qsl(query, keep_blank_values=True)
    }
    if api_version and 'api-version' not in query_keys:
        version_query = 'api-version=' + urllib.parse.quote(api_version)
        query = f'{query}&{version_query}' if query else version_query
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, query, parsed.fragment))


def _chat_completions_url(base):
    return _with_api_version(base, 'REPRODUCTION_API_VERSION', 'model')


def _judge_chat_url(base):
    return _with_api_version(base, 'JUDGE_API_VERSION', 'Judge')


def parse_result_ids():
    raw = env('COMPASSISTANT_REPRODUCTION_BASELINES', '').strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        parsed = [part.strip() for part in raw.split(',') if part.strip()]
    if isinstance(parsed, str):
        return [parsed]
    if isinstance(parsed, dict):
        for key in ('result_ids', 'baselines', 'selected_experiment'):
            value = parsed.get(key)
            if isinstance(value, list):
                return [str(x) for x in value]
        return []
    if isinstance(parsed, list):
        result_ids = []
        for item in parsed:
            if isinstance(item, dict):
                item = item.get('result_id') or item.get('id') or item.get('name')
            if item is not None:
                result_ids.append(str(item))
        return result_ids
    return []


def load_subset_ids():
    for variable in ('COMPASSISTANT_ALIGNMENT_SUBSET', 'COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST'):
        path = env(variable)
        if not path or not osp.exists(path):
            continue
        payload = load_json(path)
        candidate = payload
        if isinstance(payload, dict):
            candidate = None
            for key in ('selected_ids', 'sample_ids', 'ids', 'indices'):
                if isinstance(payload.get(key), list):
                    candidate = payload[key]
                    break
            if candidate is None and isinstance(payload.get('subset'), dict):
                for key in ('selected_ids', 'sample_ids', 'ids', 'indices'):
                    if isinstance(payload['subset'].get(key), list):
                        candidate = payload['subset'][key]
                        break
        if isinstance(candidate, list) and candidate:
            return [str(x) for x in candidate]
    return None


def build_dataset(index_subset=None):
    os.environ['LMUData'] = stage_lmu_data()
    if TARGET_DIR not in sys.path:
        sys.path.insert(0, TARGET_DIR)
    from vlmeval.dataset import build_dataset as framework_build_dataset
    kwargs = {}
    if index_subset is not None:
        kwargs['index_subset'] = list(index_subset)
    dataset = framework_build_dataset(DATASET_NAME, **kwargs)
    if dataset is None:
        raise RuntimeError('VLMEvalKit could not construct the Plan-Bench dataset.')
    return dataset


def all_dataset_ids(dataset):
    return [str(x) for x in dataset.data['index']]


def select_scope(dataset, mode):
    full_ids = all_dataset_ids(dataset)
    subset = load_subset_ids()
    if mode == 'preflight':
        return sorted(full_ids)
    if subset is not None:
        missing = [x for x in subset if x not in set(full_ids)]
        if missing:
            raise ValueError(f'Subset manifest references unknown Plan-Bench indices: {missing[:10]}')
        return subset
    if mode == 'smoke':
        limit_raw = env('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT')
        if limit_raw:
            limit = int(limit_raw)
            if limit <= 0:
                raise ValueError('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT must be positive for smoke mode')
            return full_ids[:limit]
        return full_ids
    return sorted(full_ids)


def write_preflight(dataset, output_path):
    sample_ids = sorted(all_dataset_ids(dataset))
    result_ids = parse_result_ids()
    payload = {
        'status': 'ready',
        'result_ids': result_ids,
        'evaluation_scope': {
            'dataset_ids': [DATASET_NAME],
            'sample_ids': sample_ids,
        },
        'expected_evidence': {
            'sample_count': len(sample_ids),
            'prediction_count': len(sample_ids),
        },
    }
    write_json(output_path, payload)
    return payload


def write_model_config(path, index_subset):
    api_base = _chat_completions_url(env('REPRODUCTION_API_BASE'))
    model_name = env('REPRODUCTION_MODEL')
    if not model_name:
        raise RuntimeError('REPRODUCTION_MODEL is required for Plan-Bench execution.')
    api_key = env('REPRODUCTION_API_KEY', '')
    per_sample_timeout = int(env('COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS', '900'))
    data_config = {'class': 'ImageMixedQADataset', 'dataset': DATASET_NAME}
    if index_subset is not None:
        data_config['index_subset'] = [str(x) for x in index_subset]
    model_config = {
        'class': 'PlanBenchGPT4V',
        'model': model_name,
        'api_base': api_base,
        'key': api_key,
        'retry': 99,
        'timeout': per_sample_timeout,
        'max_tokens': DEFAULT_MAX_TOKENS,
        'temperature': 0,
        'convert_rgb': True,
    }
    model_config.update(load_request_kwargs('REPRODUCTION_REQUEST_KWARGS'))
    model_config.update({
        'class': 'PlanBenchGPT4V',
        'model': model_name,
        'api_base': api_base,
        'key': api_key,
        'retry': 99,
        'timeout': per_sample_timeout,
        'max_tokens': DEFAULT_MAX_TOKENS,
        'convert_rgb': True,
    })
    config = {
        'model': {'planbench-parity': model_config},
        'data': {
            DATASET_NAME: data_config,
        },
    }
    write_json(path, config)
    return per_sample_timeout


def invoke_framework(work_dir, config_path, per_sample_timeout):
    judge_model = env('JUDGE_MODEL') or DEFAULT_JUDGE_MODEL
    judge_base = env('JUDGE_API_BASE') or env('REPRODUCTION_API_BASE')
    judge_key = env('JUDGE_API_KEY') or env('REPRODUCTION_API_KEY', '')
    command = [
        sys.executable,
        RUN_PY,
        '--config', config_path,
        '--work-dir', work_dir,
        '--mode', 'all',
        '--api-nproc', '128',
        '--retry', '99',
        '--judge', judge_model,
        '--judge-key', judge_key,
        '--judge-api-nproc', '128',
        '--judge-retry', '99',
        '--judge-timeout', str(per_sample_timeout),
    ]
    judge_args = {'retry': 99, 'max_tokens': DEFAULT_JUDGE_MAX_TOKENS}
    judge_args.update(load_request_kwargs('JUDGE_REQUEST_KWARGS'))
    judge_args['retry'] = 99
    judge_args['max_tokens'] = DEFAULT_JUDGE_MAX_TOKENS
    judge_args['api_base'] = _judge_chat_url(judge_base)
    command.extend(['--judge-args', json.dumps(judge_args)])

    child_env = os.environ.copy()
    child_env['LMUData'] = stage_lmu_data()
    child_env['PRED_FORMAT'] = 'tsv'
    child_env['EVAL_FORMAT'] = 'csv'
    child_env.pop('MMEVAL_ROOT', None)
    child_env.pop('SPLIT_THINK', None)
    subprocess.run(command, cwd=TARGET_DIR, env=child_env, check=True)
    return judge_model


def latest_run_directory(work_dir):
    candidates = glob.glob(osp.join(work_dir, 'planbench-parity', '*', 'status.json'))
    if not candidates:
        raise RuntimeError(f'VLMEvalKit did not produce status.json under {work_dir}')
    candidates.sort(key=lambda path: osp.getmtime(path))
    return osp.dirname(candidates[-1])


def read_table(path):
    import pandas as pd
    if path.endswith('.tsv'):
        return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, na_values=[''])
    if path.endswith('.csv'):
        return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[''])
    if path.endswith('.json'):
        payload = load_json(path)
        return pd.DataFrame(payload)
    if path.endswith('.xlsx'):
        return pd.read_excel(path, dtype=str, keep_default_na=False, na_values=[''])
    raise ValueError(f'Unsupported table format: {path}')


def export_results(dataset, work_dir, scope_ids, output_path):
    run_directory = latest_run_directory(work_dir)
    status = load_json(osp.join(run_directory, 'status.json'))
    dataset_status = status.get('datasets', {}).get(DATASET_NAME, {})
    if dataset_status.get('error_message'):
        raise RuntimeError(
            f'VLMEvalKit reported a Plan-Bench runtime failure: {dataset_status["error_message"]}'
        )
    prediction_file = dataset_status.get('prediction_file')
    if prediction_file:
        prediction_path = osp.join(run_directory, prediction_file)
    else:
        matches = glob.glob(osp.join(run_directory, '*_Plan-Bench.tsv'))
        if not matches:
            raise RuntimeError('Plan-Bench prediction file was not found in the run directory.')
        prediction_path = matches[0]
    predictions = read_table(prediction_path)
    if 'prediction' not in predictions.columns:
        raise RuntimeError(f'Prediction file {prediction_path} has no prediction column.')
    predictions['index'] = [str(x) for x in predictions['index']]
    if len(predictions) != len(set(predictions['index'])):
        raise RuntimeError('Plan-Bench prediction file contains duplicate indices.')
    if len(predictions) != len(scope_ids) or set(predictions['index']) != set(scope_ids):
        raise RuntimeError('Plan-Bench prediction rows do not match the explicit evaluated scope.')
    import pandas as pd
    predictions['prediction'] = [
        '' if pd.isna(value) else str(value) for value in predictions['prediction']
    ]
    from vlmeval.api.plan_bench import REQUEST_FAILURE_SENTINEL

    failed = [
        idx for idx, prediction in zip(predictions['index'], predictions['prediction'])
        if REQUEST_FAILURE_SENTINEL in str(prediction)
    ]
    if failed:
        raise RuntimeError(
            f'Plan-Bench inference exhausted its native retries for {len(failed)} indices; '
            f'refusing to export fabricated predictions: {failed[:10]}'
        )

    result_files = sorted(glob.glob(osp.join(run_directory, '*_result.tsv')))
    if not result_files:
        raise RuntimeError('Plan-Bench per-sample scoring result file was not found.')
    scored = read_table(result_files[0])
    scored['index'] = [str(x) for x in scored['index']]
    if len(scored) != len(set(scored['index'])):
        raise RuntimeError('Plan-Bench scoring result contains duplicate indices.')
    if len(scored) != len(scope_ids) or set(scored['index']) != set(scope_ids):
        raise RuntimeError('Plan-Bench scoring rows do not match the explicit evaluated scope.')
    if 'hit' not in scored.columns:
        raise RuntimeError('Plan-Bench per-sample result file has no hit column.')
    hit_map = {idx: int(hit) for idx, hit in zip(scored['index'], scored['hit'])}
    log_map = {idx: str(log) for idx, log in zip(scored['index'], scored['log'])} if 'log' in scored.columns else {}

    acc_files = sorted(glob.glob(osp.join(run_directory, '*_acc.csv')))
    if not acc_files:
        raise RuntimeError('Plan-Bench aggregate accuracy file was not found.')
    acc = read_table(acc_files[0])
    if len(acc) == 0:
        raise RuntimeError('Plan-Bench aggregate accuracy file is empty; the run is unscorable.')
    row = acc.iloc[0]
    metrics = {}
    undefined_metrics = []
    for key in ('Overall', 'observation', 'temporal', 'planning'):
        if key not in acc.columns:
            undefined_metrics.append(key)
            continue
        value = float(row[key])
        if math.isnan(value):
            undefined_metrics.append(key)
            continue
        metrics[key] = value
    if 'Overall' not in metrics:
        raise RuntimeError('Plan-Bench aggregate accuracy is undefined for Overall.')

    pred_map = {idx: str(p) for idx, p in zip(predictions['index'], predictions['prediction'])}
    meta = dataset.data
    meta_map = {str(idx): record for idx, record in zip(meta['index'], meta.to_dict('records'))}
    missing = [idx for idx in scope_ids if idx not in pred_map or idx not in hit_map]
    if missing:
        raise RuntimeError(f'Export scope is missing predictions/scores for {len(missing)} indices: {missing[:10]}')

    sample_results = []
    for index in scope_ids:
        record = meta_map.get(index, {})
        hit = int(hit_map[index])
        sample_results.append({
            'sample_id': index,
            'prediction': pred_map[index],
            'hit': hit,
            'score': hit,
            'correct': hit,
            'log': log_map.get(index, ''),
            'category': str(record.get('category', '')),
            'category_2': str(record.get('category_2', '')),
            'question_type': str(record.get('question_type', '')),
        })

    result_ids = parse_result_ids()
    payload = {
        'sample_ids': [item['sample_id'] for item in sample_results],
        'sample_results': sample_results,
        'metrics': metrics,
        'results': [
            {'result_id': result_id, 'metric_key': 'Overall', 'value': metrics['Overall']}
            for result_id in result_ids
        ],
        'undefined_metrics': undefined_metrics,
        'evidence': {
            'sample_count': len(sample_results),
            'prediction_count': len(predictions),
        },
    }
    write_json(output_path, payload)

    sample_results_path = env('COMPASSISTANT_SAMPLE_RESULTS')
    if sample_results_path:
        write_json(sample_results_path, {'items': sample_results})
    return payload


def main():
    output_path = env('COMPASSISTANT_ALIGNMENT_OUTPUT')
    if not output_path:
        raise RuntimeError('COMPASSISTANT_ALIGNMENT_OUTPUT is required.')
    mode = env('COMPASSISTANT_REPRODUCTION_MODE', 'execute').strip().lower()

    try:
        if mode == 'preflight':
            dataset = build_dataset()
            write_preflight(dataset, output_path)
            return 0

        subset = load_subset_ids()
        full_dataset = build_dataset()
        full_ids = all_dataset_ids(full_dataset)
        scope_ids = select_scope(full_dataset, mode)
        dataset = build_dataset(index_subset=scope_ids)
        if [str(x) for x in dataset.data['index']] != [str(x) for x in scope_ids]:
            raise RuntimeError('Plan-Bench subset filtering did not preserve the requested scope.')
        if mode != 'smoke' and subset is None and sorted(full_ids) != sorted(scope_ids):
            raise RuntimeError('Plan-Bench full scope does not cover every dataset index.')

        invocation_dir = env('COMPASSISTANT_RUN_DIR') or TARGET_DIR
        work_dir = osp.join(invocation_dir, 'plan_bench_work')
        config_path = osp.join(invocation_dir, 'plan_bench_config.json')
        per_sample_timeout = write_model_config(config_path, scope_ids)
        invoke_framework(work_dir, config_path, per_sample_timeout)
        export_results(dataset, work_dir, scope_ids, output_path)
        return 0
    except Exception as err:  # noqa: BLE001
        traceback.print_exc()
        print(f'Plan-Bench runner failed: {type(err).__name__}: {err}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
