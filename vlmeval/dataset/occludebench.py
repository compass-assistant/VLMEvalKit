import ast
import json
import math
import os
import os.path as osp
from pathlib import Path

import pandas as pd

from vlmeval.api.claude_sdk import ClaudeSDKWrapper
from vlmeval.api.occludebench import (
    ANTHROPIC_MESSAGES_PROTOCOL,
    OPENAI_CHAT_PROTOCOL,
    EmptyTolerantJudge,
    logical_call_id,
    normalize_protocol,
)
from vlmeval.smp import (LMUDataRoot, download_file, dump, get_intermediate_file_path, load,
                         read_ok)
from .image_base import ImageBaseDataset
from .utils import DEBUG_MESSAGE, build_judge
from .utils.judge_cache import get_judge_cache_file, load_judge_cache, run_cached_tasks

OCCLUDED_BENCH_REVISION = 'd569bc98377458f1e9d3651bcd6c00f8f66b7e4e'
OCCLUDED_BENCH_REPO = 'afs07fda89sdfas90/data'
OCCLUDED_BENCH_ANNOTATIONS_URL = (
    f'https://huggingface.co/datasets/{OCCLUDED_BENCH_REPO}/resolve/'
    f'{OCCLUDED_BENCH_REVISION}/annotations.json'
)
OCCLUDED_BENCH_IMAGE_URL = (
    f'https://huggingface.co/datasets/{OCCLUDED_BENCH_REPO}/resolve/'
    f'{OCCLUDED_BENCH_REVISION}/{{path}}'
)

PROMPT = "What is the primary object that is completely occluded in this image? Be as specific as you can."
JUDGE_KEYS = ('gpt-5.4', 'claude-opus-4-6')

JUDGE_CORRECT_PROMPT = (
    "You are evaluating whether a vision model correctly identified an occluded object.\n\n"
    "Ground truth: \"{ground_truth}\"\n\n"
    "Model response: \"{response}\"\n\n"
    "Does the model's response correctly identify the same object as the ground truth? "
    "Allow for reasonable variation in phrasing, specificity, or synonyms "
    "(e.g., 'barber pole' matches 'barber's pole', 'wing mirror' matches 'side mirror', "
    "'cat' matches 'pet' if the ground truth is 'Reasonable Pet'). "
    "The response should identify the core object — partial credit guesses that get the "
    "category right but miss specifics should be marked correct only if the category-level "
    "answer is what the ground truth describes. "
    "Exception: if the ground truth explicitly refers to a reflection or shadow of an object "
    "(e.g., 'pen shadow', 'reflection of a car'), the response must identify both the shadow/reflection "
    "nature AND the underlying object to be marked correct — identifying only the object (e.g., 'pen') "
    "is not sufficient. "
    "Answer only 'yes' or 'no'."
)


def _scalar_text(value):
    if value is None:
        return ''
    if isinstance(value, float) and math.isnan(value):
        return ''
    if isinstance(value, (list, tuple, dict)):
        return value
    return str(value)


def _json_scalar(value):
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def _parse_extra_records(value):
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except Exception:
            try:
                parsed = ast.literal_eval(text)
            except Exception:
                return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def validate_annotations(records):
    if not isinstance(records, list):
        raise ValueError('OccludeBench annotations must be a JSON list.')
    ids = [str(record.get('id', '')) for record in records]
    if len(records) != 378:
        raise ValueError(f'OccludeBench must contain 378 annotations, found {len(records)}.')
    if len(set(ids)) != len(ids):
        raise ValueError('OccludeBench annotation ids must be unique.')
    expected_ids = {f'pic{index:04d}' for index in range(1, 379)}
    if set(ids) != expected_ids:
        raise ValueError('OccludeBench annotation ids must be pic0001 through pic0378.')
    groups = {}
    for record, record_id in zip(records, ids):
        answer = record.get('answer')
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f'OccludeBench annotation {record_id} has no reference answer.')
        groups[record.get('type')] = groups.get(record.get('type'), 0) + 1
        images = record.get('images')
        if not isinstance(images, dict) or not images.get('occluded'):
            raise ValueError(f'OccludeBench annotation {record_id} has no occluded image path.')
    if groups.get('direct') != 197 or groups.get('inferential') != 181:
        raise ValueError(
            'OccludeBench group counts must be direct=197 and inferential=181, '
            f'found {groups.get("direct", 0)} and {groups.get("inferential", 0)}.'
        )
    return records


def _effective_response(item):
    for key in ('mask_followup_response', 'followup_response', 'response'):
        value = item.get(key)
        if isinstance(value, float) and math.isnan(value):
            continue
        if value:
            return str(value), key
    return '', 'response'


def _judged_one(gpt_judge, claude_judge, item, existing_verdicts=None):
    ground_truth = _scalar_text(item.get('ground_truth')).strip()
    response, response_key = _effective_response(item)
    verdicts = {key: None for key in JUDGE_KEYS}
    preserved = set()
    if isinstance(existing_verdicts, dict):
        for judge_key in JUDGE_KEYS:
            if judge_key in existing_verdicts:
                verdicts[judge_key] = existing_verdicts[judge_key]
                preserved.add(judge_key)
    if ground_truth and isinstance(response, str) and response:
        prompt = JUDGE_CORRECT_PROMPT.format(
            ground_truth=ground_truth,
            response=response.strip(),
        )
        for judge_key, judge in (('gpt-5.4', gpt_judge), ('claude-opus-4-6', claude_judge)):
            if judge_key in preserved:
                continue
            answer = judge.generate(
                prompt,
                call_id=logical_call_id(str(item['id']), f'correctness_{judge_key}'),
            )
            if answer is None:
                raise RuntimeError(f'OccludeBench judge {judge_key} failed: {answer!r}')
            verdicts[judge_key] = str(answer).strip().lower().startswith('yes')
    return dict(
        id=str(item['id']),
        ground_truth=ground_truth,
        occluded_source='plain',
        occluded_response_used=response_key,
        occluded_response=response,
        occluded_correct=verdicts,
        response=item.get('response'),
        followup_response=item.get('followup_response'),
        type=item.get('type'),
    )


def compute_metrics(judged_items, type_by_id=None):
    type_by_id = type_by_id or {}
    counts = {
        'overall': [0, 0, 0],
        'direct': [0, 0, 0],
        'inferential': [0, 0, 0],
    }
    for item in judged_items:
        verdicts = item.get('occluded_correct')
        if not isinstance(verdicts, dict):
            continue
        available = [verdicts[key] for key in JUDGE_KEYS if verdicts.get(key) is not None]
        if not available:
            continue
        correct = int(any(bool(value) for value in available))
        item_id = str(item.get('id'))
        item_type = type_by_id.get(item_id) or item.get('type')
        group = 'direct' if item_type == 'direct' else 'inferential' if item_type == 'inferential' else None
        if group is None:
            continue
        counts['overall'][0] += correct
        counts['overall'][2] += 1
        counts[group][0] += correct
        counts[group][2] += 1
    metrics = {}
    for group, (correct, _, valid) in counts.items():
        metrics[f'accuracy_{group}'] = 100.0 * correct / valid if valid else None
        metrics[f'correct_{group}'] = correct
        metrics[f'valid_{group}'] = valid
    metrics['total_overall'] = len(judged_items)
    return metrics


class OccludeBench(ImageBaseDataset):
    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    DEFAULT_JUDGE_MODEL = 'gpt-5.4'
    DATASET_URL = {'OccludeBench': OCCLUDED_BENCH_ANNOTATIONS_URL}

    def __init__(self, dataset='OccludeBench', skip_noimg=True, sample_ids=None):
        self.requested_sample_ids = [str(sample_id) for sample_id in sample_ids] if sample_ids else None
        super().__init__(dataset=dataset, skip_noimg=skip_noimg)
        if self.requested_sample_ids:
            missing = [sample_id for sample_id in self.requested_sample_ids if sample_id not in self.annotation_records]
            if missing:
                raise ValueError(f'Unknown OccludeBench sample ids: {missing[:3]}')
            order = {sample_id: position for position, sample_id in enumerate(self.requested_sample_ids)}
            self.data = self.data[self.data['index'].isin(order)].copy()
            self.data['_order'] = self.data['index'].map(order)
            self.data = self.data.sort_values('_order').drop(columns=['_order']).reset_index(drop=True)

    @property
    def annotation_path(self):
        return osp.join(LMUDataRoot(), self.dataset_name, 'annotations.json')

    def _load_annotation_records(self):
        annotation_path = self.annotation_path
        if not osp.exists(annotation_path):
            os.makedirs(osp.dirname(annotation_path), exist_ok=True)
            download_file(self.DATASET_URL[self.dataset_name], annotation_path)
        with open(annotation_path, encoding='utf-8') as handle:
            records = json.load(handle)
        return validate_annotations(records)

    def load_data(self, dataset):
        records = self._load_annotation_records()
        self.annotation_records = {str(record['id']): record for record in records}
        self.types_by_id = {str(record['id']): record['type'] for record in records}
        rows = []
        for record in records:
            record_id = str(record['id'])
            rows.append(dict(
                index=record_id,
                image_path=f'{record_id}_occluded.png',
                answer=record['answer'],
                type=record['type'],
                category=record.get('category'),
                fine_category=record.get('fine_category'),
                question=PROMPT,
            ))
        self.dataset_root = osp.join(LMUDataRoot(), dataset)
        return pd.DataFrame(rows)

    def _image_path(self, record_id):
        image_path = osp.join(self.img_root, f'{record_id}_occluded.png')
        if not read_ok(image_path):
            os.makedirs(self.img_root, exist_ok=True)
            record = self.annotation_records[record_id]
            download_file(
                OCCLUDED_BENCH_IMAGE_URL.format(path=record['images']['occluded']),
                image_path,
            )
        if not read_ok(image_path):
            raise FileNotFoundError(f'OccludeBench occluded image is not readable: {image_path}')
        return image_path

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        record_id = str(line['index'])
        image_path = self._image_path(record_id)
        return [
            dict(
                type='image',
                value=image_path,
                occludebench_id=record_id,
                occludebench_ground_truth=self.annotation_records[record_id]['answer'],
            ),
            dict(type='text', value=PROMPT),
        ]

    def _judge_item(self, eval_file, judge_kwargs):
        judge_model = judge_kwargs.pop('model', None) or self.DEFAULT_JUDGE_MODEL
        nproc = judge_kwargs.pop('nproc', 128)
        judge_kwargs.pop('use_verifier', None)
        judge_kwargs.pop('use_vllm', None)
        judge_kwargs.setdefault('retry', 99)
        judge_kwargs.pop('temperature', None)
        judge_kwargs.pop('max_tokens', None)
        judge_protocol = normalize_protocol(
            os.environ.get('JUDGE_PROTOCOL'), OPENAI_CHAT_PROTOCOL
        )
        gpt_max_tokens = None
        if judge_protocol == ANTHROPIC_MESSAGES_PROTOCOL:
            gpt_judge = ClaudeSDKWrapper(
                model=judge_model, temperature=0, max_tokens=gpt_max_tokens, **judge_kwargs
            )
            claude_judge = ClaudeSDKWrapper(
                model=judge_model, temperature=0, max_tokens=10, **judge_kwargs
            )
            for judge in (gpt_judge, claude_judge):
                judge.occludebench_protocol = ANTHROPIC_MESSAGES_PROTOCOL
        else:
            gpt_judge = build_judge(
                model=judge_model, temperature=0, max_tokens=gpt_max_tokens, **judge_kwargs
            )
            claude_judge = build_judge(
                model=judge_model, temperature=0, max_tokens=10, **judge_kwargs
            )
            for judge in (gpt_judge, claude_judge):
                if hasattr(judge, 'is_max_completion_tokens'):
                    judge.is_max_completion_tokens = False
        if not getattr(gpt_judge, 'is_api', False) or not getattr(claude_judge, 'is_api', False):
            raise RuntimeError('OccludeBench evaluation requires API judges. ' + DEBUG_MESSAGE)
        gpt_judge = EmptyTolerantJudge(gpt_judge, protocol=judge_protocol)
        claude_judge = EmptyTolerantJudge(claude_judge, protocol=judge_protocol)

        data = load(eval_file)
        if isinstance(data, list):
            data = pd.DataFrame(data)
        if 'index' not in data:
            raise ValueError('OccludeBench prediction file has no index column.')
        data['index'] = [str(value) for value in data['index']]
        rows = []
        for position in range(len(data)):
            row = dict(data.iloc[position])
            extra = _parse_extra_records(row.get('extra_records'))
            if extra.get('occluded_error'):
                raise RuntimeError(
                    f'OccludeBench prediction failed for {row.get("index")}: '
                    f'{extra.get("occluded_error")}'
                )
            followup_response = extra.get('followup_response')
            if 'followup_response' in row and row.get('followup_response') is not None:
                followup_response = row.get('followup_response')
            record_id = str(row['index'])
            record = self.annotation_records.get(record_id)
            if record is None:
                raise ValueError(f'Unknown OccludeBench prediction id: {record_id}')
            rows.append(dict(
                id=record_id,
                ground_truth=record['answer'],
                response=_json_scalar(row.get('prediction')),
                followup_response=_json_scalar(followup_response),
                mask_followup_response=_json_scalar(row.get('mask_followup_response')),
                type=record['type'],
            ))
        cache_file = get_judge_cache_file(eval_file, 'occluded', str(judge_model))
        keys = [row['id'] for row in rows]
        cache = load_judge_cache(cache_file)
        judged_by_key = {}
        pending_tasks = []
        pending_keys = []
        for row, key in zip(rows, keys):
            cached = cache.get(key)
            verdicts = cached.get('occluded_correct') if isinstance(cached, dict) else None
            if isinstance(verdicts, dict) and all(
                judge_key in verdicts for judge_key in JUDGE_KEYS
            ):
                response, response_key = _effective_response(row)
                refreshed = dict(cached)
                refreshed.update(dict(
                    id=str(row['id']),
                    ground_truth=_scalar_text(row.get('ground_truth')).strip(),
                    occluded_source='plain',
                    occluded_response_used=response_key,
                    occluded_response=response,
                    response=row.get('response'),
                    followup_response=row.get('followup_response'),
                    type=row.get('type'),
                ))
                judged_by_key[key] = refreshed
            else:
                preserved_verdicts = (
                    {
                        judge_key: verdicts[judge_key]
                        for judge_key in JUDGE_KEYS
                        if judge_key in verdicts
                    }
                    if isinstance(verdicts, dict)
                    else {}
                )
                pending_tasks.append((gpt_judge, claude_judge, row, preserved_verdicts))
                pending_keys.append(key)
        if pending_tasks:
            cache = run_cached_tasks(
                _judged_one,
                pending_tasks,
                pending_keys,
                cache_file,
                nproc=nproc,
                chunksize=nproc,
            )
            for key in pending_keys:
                judged_by_key[key] = cache[key]
        judged = [judged_by_key[key] for key in keys]
        judged_file = get_intermediate_file_path(eval_file, '_occluded_judged', 'json')
        dump(judged, judged_file)
        return judged

    def evaluate(self, eval_file, **judge_kwargs):
        judged = self._judge_item(eval_file, judge_kwargs)
        metrics = compute_metrics(judged, self.types_by_id)
        metrics_file = get_intermediate_file_path(eval_file, '_occluded_accuracy', 'json')
        dump(metrics, metrics_file)
        return metrics

    @classmethod
    def report_primary_metric(cls, metrics):
        if not isinstance(metrics, dict):
            return {}
        value = metrics.get('accuracy_overall')
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return {'accuracy_overall': value}
        return {}
