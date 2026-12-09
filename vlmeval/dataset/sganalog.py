"""Frozen SGAnalog schematic-to-netlist transcription benchmark.

The loader and comparator mirror the pinned SGAnalog sources at commit
``ebd7e694b79cbe8475c42bd41cf4620c5d537a0f``.  The benchmark ships a fixed
66-row manifest rather than a resampled TSV.  The dataset class reads either
the checked-out benchmark tree (``SGANALOG_ROOT`` /
``COMPASSISTANT_BENCHMARK_DIR``) or the Core-provided dataset manifest; both
carry the same frozen task list and artifacts.
"""
import json
import math
import os
import os.path as osp
import re

import pandas as pd

from vlmeval.smp import dump, get_intermediate_file_path, load, toliststr
from vlmeval.smp.status_report import is_number, to_number

from .image_base import ImageBaseDataset
from .utils.sganalog_compare import compare, parse

PROMPT_V1 = """Transcribe this analog schematic into a SPICE netlist.

Rules:
- Output a FLAT netlist: one line per device instance, no .subckt definitions.
- Use the device model names exactly as shown in the schematic (e.g.
  sky130_fd_pr__nfet_01v8_lvt or nfet_01v8_lvt are both acceptable).
- MOSFET lines: X<name> <drain> <gate> <source> <bulk> <model> L=<val> W=<val> nf=<val>
- Include every device you can see: transistors, resistors, capacitors,
  diodes, voltage/current sources.
- Net names are your choice, but reuse the pin labels visible in the drawing
  (VDD, VSS, VIN, ...) where they exist. Use 0 for ground only if a ground
  symbol is drawn.
- Copy W, L and nf values from the annotations next to each device.
- Output ONLY the netlist inside a ```spice code fence, nothing else."""

FENCE = re.compile(r"```(?:spice|SPICE)?\s*\n(.*?)```", re.S)
DETAIL_COLUMNS = [
    'task_id', 'era', 'tier', 'n_gt_devices', 'stop_reason', 'parse_ok',
    'n_dev_gt', 'n_dev_cand', 'device_f1', 'net_sig_f1', 'isomorphic',
    'iso_timeout', 'param_acc', 'structural',
]


def _read_json(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def resolve_benchmark_root(data_root=None):
    """Return the local benchmark source root, if one is configured."""
    for candidate in (
        data_root,
        os.environ.get('SGANALOG_ROOT'),
        os.environ.get('COMPASSISTANT_BENCHMARK_DIR'),
    ):
        if candidate and osp.isfile(osp.join(candidate, 'eval', 'vlm', 'tasks.jsonl')):
            return osp.abspath(candidate)
    return None


def _manifest_index(manifest_path=None):
    manifest_path = manifest_path or os.environ.get('COMPASSISTANT_DATASET_MANIFEST')
    if not manifest_path or not osp.isfile(manifest_path):
        return None
    payload = _read_json(manifest_path)
    items = payload.get('items', payload if isinstance(payload, list) else [])
    return {str(item['id']): str(item['path']) for item in items}


def _read_task_rows(tasks_path):
    rows = []
    with open(tasks_path, encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _blind_path(image_path):
    if image_path.endswith('.png'):
        return image_path[:-4] + '.blind.png'
    return image_path + '.blind.png'


def _source_path(benchmark_root, relative_path):
    return osp.join(benchmark_root, relative_path)


def load_sganalog_tasks(
    data_root=None, index_whitelist=None, condition='default', manifest_path=None
):
    """Load the frozen Task-1 rows with absolute image and reference paths.

    A configured benchmark checkout is used first because it is the pinned
    source tree.  When no checkout is configured, the Core dataset manifest is
    used and carries the same materialized bytes for this run.
    """
    benchmark_root = resolve_benchmark_root(data_root)
    manifest = None if benchmark_root is not None else _manifest_index(manifest_path)
    if benchmark_root is not None:
        tasks_path = osp.join(benchmark_root, 'eval', 'vlm', 'tasks.jsonl')
    elif manifest is not None and 'sga_vlm_tasks' in manifest:
        tasks_path = manifest['sga_vlm_tasks']
    else:
        raise FileNotFoundError(
            'SGAnalog data is unavailable: set COMPASSISTANT_DATASET_MANIFEST or '
            'SGANALOG_ROOT to the pinned benchmark checkout.'
        )

    rows = _read_task_rows(tasks_path)
    seen = set()
    for row in rows:
        task_id = str(row['task_id'])
        if task_id in seen:
            raise ValueError(f'duplicate SGAnalog task_id: {task_id}')
        seen.add(task_id)

    if index_whitelist is not None:
        ordered_ids = [str(item) for item in index_whitelist]
        if len(set(ordered_ids)) != len(ordered_ids):
            raise ValueError('SGAnalog index_whitelist contains duplicate task IDs')
        by_id = {str(row['task_id']): row for row in rows}
        unknown = [task_id for task_id in ordered_ids if task_id not in by_id]
        if unknown:
            raise ValueError(f'SGAnalog index_whitelist has unknown task IDs: {unknown}')
        rows = [by_id[task_id] for task_id in ordered_ids]

    records = []
    for row in rows:
        task_id = str(row['task_id'])
        if manifest is not None:
            image_key = (
                f'sga_{task_id}_blind' if condition == 'blinded'
                else f'sga_{task_id}_image'
            )
            gt_key = f'sga_{task_id}_gt'
            if image_key not in manifest or gt_key not in manifest:
                raise FileNotFoundError(
                    f'SGAnalog manifest is missing {image_key} or {gt_key}'
                )
            image_path = manifest[image_key]
            gt_path = manifest[gt_key]
        else:
            image_path = _source_path(benchmark_root, str(row['image']))
            if condition == 'blinded':
                image_path = _blind_path(image_path)
            gt_path = _source_path(benchmark_root, str(row['gt_netlist']))
        if not osp.isfile(image_path):
            raise FileNotFoundError(f'missing SGAnalog image: {image_path}')
        if not osp.isfile(gt_path):
            raise FileNotFoundError(f'missing SGAnalog ground truth: {gt_path}')
        records.append({
            'index': task_id,
            'task_id': task_id,
            'question': PROMPT_V1,
            'image_path': osp.abspath(image_path),
            'gt_netlist': osp.abspath(gt_path),
            'era': row.get('era', ''),
            'tier': row.get('tier', ''),
            'n_gt_devices': int(row.get('n_gt_devices', 0)),
            'n_actives': int(row.get('n_actives', 0)),
            'repo_slug': row.get('repo_slug', ''),
            'sch_path': row.get('sch_path', ''),
            'condition': condition,
        })
    if not records:
        raise ValueError('SGAnalog task selection is empty')
    return records


def _stop_reason(row):
    extra = row.get('extra_records') if hasattr(row, 'get') else None
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except (TypeError, ValueError):
            extra = None
    if isinstance(extra, dict):
        for key in ('stop_reason', 'finish_reason'):
            if key in extra and extra[key] is not None:
                return str(extra[key])
    for key in ('stop_reason', 'finish_reason'):
        if hasattr(row, 'get') and row.get(key) is not None:
            return str(row.get(key))
    return ''


def _mean(values):
    values = [float(value) for value in values if value is not None and not pd.isna(value)]
    return sum(values) / len(values) if values else None


def _aggregate(rows, keyfn, label, metrics=None, unscorable=None):
    groups = {}
    for row in rows:
        groups.setdefault(keyfn(row), []).append(row)
    for group in sorted(groups, key=str):
        subset = groups[group]
        prefix = f'{label}={group}|'
        _add_aggregate_metrics(
            subset, metrics, prefix=prefix, unscorable=unscorable
        )


def _add_aggregate_metrics(rows, metrics, prefix='', unscorable=None):
    if not rows:
        return
    iso = 100.0 * sum(bool(row['isomorphic']) for row in rows) / len(rows)
    structural = _mean(row['structural'] for row in rows)
    wl = _mean(row['param_acc'] for row in rows)
    metrics[prefix + 'Exact Isomorphism'] = round(iso, 4)
    if structural is not None:
        metrics[prefix + 'Structural F1'] = round(structural, 4)
    wl_key = prefix + 'W/L Accuracy'
    if wl is not None:
        metrics[wl_key] = round(wl, 4)
    elif unscorable is not None:
        unscorable[wl_key] = {
            'status': 'unscorable',
            'reason': 'no non-null param_acc values',
            'denominator': 0,
        }


def _load_commit_dates(data_root=None, manifest_path=None):
    root = resolve_benchmark_root(data_root)
    manifest = None if root is not None else _manifest_index(manifest_path)
    if root is not None:
        path = osp.join(root, 'data', 'commit_dates.csv')
    elif manifest is not None and 'sga_commit_dates' in manifest:
        path = manifest['sga_commit_dates']
    else:
        path = None
    dates = {}
    if path and osp.isfile(path):
        frame = pd.read_csv(path)
        for row in frame.itertuples(index=False):
            repo = str(getattr(row, 'repo', '')).replace('/', '__')
            if repo:
                dates[repo] = str(getattr(row, 'commit_date', ''))
    return dates


class SGAnalog(ImageBaseDataset):
    """SGAnalog Task 1: rendered schematic -> flat SPICE netlist."""

    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    DATASET_URL = {'SGAnalog': '', 'SGAnalog_blinded': ''}
    force_use_dataset_prompt = True

    def __init__(
        self,
        dataset='SGAnalog',
        skip_noimg=False,
        data_root=None,
        condition=None,
        index_whitelist=None,
        strict=False,
        cutoff=None,
        **kwargs,
    ):
        if dataset not in self.DATASET_URL:
            raise ValueError(f'Unsupported SGAnalog dataset name: {dataset}')
        self.data_root = data_root
        self.condition = condition or ('blinded' if dataset.endswith('_blinded') else 'default')
        if self.condition not in ('default', 'blinded'):
            raise ValueError(f'Unsupported SGAnalog condition: {self.condition}')
        self.index_whitelist = index_whitelist
        self.strict = strict
        self.cutoff = cutoff
        super().__init__(dataset=dataset, skip_noimg=skip_noimg)

    def load_data(self, dataset):
        records = load_sganalog_tasks(
            data_root=self.data_root,
            index_whitelist=self.index_whitelist,
            condition=self.condition,
        )
        return pd.DataFrame(records)

    def post_build(self, dataset):
        if self.strict:
            for row in self.data.itertuples(index=False):
                devices = parse(open(row.gt_netlist, errors='ignore').read())
                if len(devices) != int(row.n_gt_devices):
                    raise ValueError(
                        f'{row.task_id}: n_gt_devices={row.n_gt_devices}, '
                        f'parsed {len(devices)}'
                    )

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        paths = toliststr(line['image_path'])
        if isinstance(paths, str):
            paths = [paths]
        messages = [dict(type='image', value=path) for path in paths]
        messages.append(dict(
            type='text', value=PROMPT_V1, sample_id=str(line['task_id'])
        ))
        return messages

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        if not isinstance(data, pd.DataFrame):
            data = pd.DataFrame(data)
        predictions = {}
        for _, row in data.iterrows():
            index = str(row.get('index'))
            prediction = row.get('prediction', '')
            if prediction is None or (isinstance(prediction, float) and math.isnan(prediction)):
                prediction = ''
            predictions[index] = {
                'text': str(prediction),
                'stop_reason': _stop_reason(row),
            }

        tasks = sorted(self.data.to_dict('records'), key=lambda item: str(item['task_id']))
        rows = []
        for task in tasks:
            task_id = str(task['task_id'])
            if task_id not in predictions:
                continue
            prediction = predictions[task_id]
            match = FENCE.search(prediction['text'])
            candidate = match.group(1) if match else prediction['text']
            with open(task['gt_netlist'], errors='ignore') as handle:
                ground_truth = handle.read()
            result = compare(ground_truth, candidate)
            rows.append({
                'task_id': task_id,
                'era': task['era'],
                'tier': task['tier'],
                'n_gt_devices': int(task['n_gt_devices']),
                'repo_slug': task.get('repo_slug', ''),
                'stop_reason': prediction['stop_reason'],
                **result,
            })

        if not rows:
            return None

        detail_file = get_intermediate_file_path(eval_file, '_results', 'csv')
        dump(pd.DataFrame(rows, columns=DETAIL_COLUMNS), detail_file)

        metrics = {}
        unscorable = {}
        _add_aggregate_metrics(rows, metrics, unscorable=unscorable)
        _aggregate(rows, lambda row: row['era'], 'era', metrics, unscorable)
        _aggregate(rows, lambda row: row['tier'], 'tier', metrics, unscorable)
        cutoff = judge_kwargs.get('cutoff') or self.cutoff or os.environ.get('SGANALOG_CUTOFF')
        if cutoff:
            dates = _load_commit_dates(self.data_root)
            for row in rows:
                date = dates.get(row.get('repo_slug', ''), '')
                row['commit_side'] = (
                    'unknown' if not date
                    else f"post-{cutoff}" if date > cutoff else f"pre-{cutoff}"
                )
            _aggregate(
                rows, lambda row: row['commit_side'], 'cutoff', metrics, unscorable
            )

        score_file = get_intermediate_file_path(eval_file, '_score', 'json')
        dump(metrics, score_file)
        scored_wl = any(key.endswith('W/L Accuracy') for key in metrics)
        wl_status = {
            'metric': 'W/L Accuracy',
            'status': (
                'scored' if not unscorable
                else 'unscorable' if not scored_wl
                else 'partial'
            ),
            'aggregates': unscorable,
        }
        dump(wl_status, get_intermediate_file_path(eval_file, '_wl_status', 'json'))
        return metrics

    @classmethod
    def report_primary_metric(cls, metrics):
        if not isinstance(metrics, dict):
            return {}
        value = metrics.get('Exact Isomorphism')
        if is_number(value):
            return {'Exact Isomorphism': to_number(value)}
        return {}
