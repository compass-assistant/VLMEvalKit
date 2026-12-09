"""ReGap-Bench evaluation over the five pinned Hugging Face test parquet files.

Official benchmark sources: evaluation.py, data_loading.py, prompting.py, and
inference.py from the pinned benchmark checkout. Data revision:
regap-bench/ReGap-Bench@51b5b63ecc35017a3a737ae87d7be406e9963c88.
"""

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vlmeval.smp import LMUDataRoot, get_intermediate_file_path, load, toliststr
from .image_base import ImageBaseDataset
from .utils.regap_bench import (
    logical_call_id,
    normalize_choice_label,
    select_answer_extractor,
)


HF_REPO_ID = 'regap-bench/ReGap-Bench'
HF_REVISION = '51b5b63ecc35017a3a737ae87d7be406e9963c88'
LOCAL_CACHE_SUBDIR = 'ReGap-Bench'
SPREADSHEET_PREDICTION_SUFFIXES = frozenset({'.xlsx', '.tsv', '.csv'})

PROMPT_TEMPLATES = {
    'shape_counting': (
        '{question}\n\n'
        '**Rules**:\n'
        '- Rectangles include squares.\n'
        '- Parallelograms include rectangles.\n'
        '- Trapeziums include parallelograms.\n'
        '- Isosceles triangles include equilateral triangles.\n'
        '- Ellipses include circles.\n\n'
        '**Instructions**:\n'
        'You may think step-by-step and show your reasoning to carefully count the shapes.\n'
        'Once you have finished your reasoning, you MUST enclose your final numerical '
        'integer count within <answer> tags.\n\n'
        'Example format:\n'
        '[Your reasoning and step-by-step counting here...]\n'
        '<answer>7</answer>\n'
    ),
    'angle_ranking': (
        '{question}\n\n'
        '**Instructions**:\n'
        'You are tasked with ranking the angles indicated by the arcs based on their '
        'visual size.\n'
        'The angles are identified by numerical labels in parentheses, such as (1), (2), '
        '(3), etc.\n\n'
        'You may think step-by-step and show your reasoning to carefully compare the angles.\n'
        'Once you have finished your reasoning, you MUST enclose your final answer within '
        '<answer> tags as a standard array of integers representing the labels. Do not include '
        'the parentheses in your final array.\n\n'
        'Example format:\n'
        '[Your reasoning and step-by-step comparison here...]\n'
        '<answer>[3, 1, 2, 4]</answer>\n'
    ),
    'size_ranking': (
        '{question}\n\n'
        '**Instructions**:\n'
        'You are tasked with ranking the shapes based on their visual size.\n'
        'The shapes are identified by numerical labels in parentheses, such as (1), (2), '
        '(3), etc.\n\n'
        'You may think step-by-step and show your reasoning to carefully compare the sizes.\n'
        'Once you have finished your reasoning, you MUST enclose your final answer within '
        '<answer> tags as a standard array of integers representing the labels. Do not include '
        'the parentheses in your final array.\n\n'
        'Example format:\n'
        '[Your reasoning and step-by-step comparison here...]\n'
        '<answer>[3, 1, 2, 4]</answer>\n'
    ),
    'clock_ranking': (
        '{question}\n\n'
        '**Instructions**:\n'
        'You are tasked with ranking the clocks based on the times shown.\n'
        'The clocks are identified by numerical labels in parentheses, such as (1), (2), '
        '(3), etc.\n'
        'Use the AM/PM marker when comparing times.\n\n'
        'You may think step-by-step and show your reasoning to carefully compare the times.\n'
        'Once you have finished your reasoning, you MUST enclose your final answer within '
        '<answer> tags as a standard array of integers representing the labels. Do not include '
        'the parentheses in your final array.\n\n'
        'Example format:\n'
        '[Your reasoning and step-by-step comparison here...]\n'
        '<answer>[3, 1, 2, 4]</answer>\n'
    ),
    'transformation_prediction': (
        '{question}\n\n'
        '**Instructions**:\n'
        'You may think step-by-step and show your reasoning to carefully apply the '
        'transformations in order.\n'
        'Once you have finished your reasoning, you MUST enclose your final answer within '
        '<answer> tags as a single capital letter.\n\n'
        'Example format:\n'
        '[Your reasoning and step-by-step transformation here...]\n'
        '<answer>B</answer>\n'
    ),
}

DATASET_SPECS = (
    {
        'dataset_id': 'regap_shape_counting_test',
        'task': 'shape_counting',
        'path': 'shape_counting/test-00000-of-00001.parquet',
        'conditions': (
            ('image_plain', 'images_plain'),
            ('image_numbering', 'images_number'),
            ('image_shading', 'images_shading'),
            ('image_grid', 'images_grid'),
        ),
    },
    {
        'dataset_id': 'regap_angle_ranking_test',
        'task': 'angle_ranking',
        'path': 'angle_ranking/test-00000-of-00001.parquet',
        'conditions': (
            ('image_plain', 'images_plain'),
            ('image_shading', 'images_shading'),
            ('image_grid', 'images_grid'),
        ),
    },
    {
        'dataset_id': 'regap_size_ranking_test',
        'task': 'size_ranking',
        'path': 'size_ranking/test-00000-of-00001.parquet',
        'conditions': (
            ('image_plain', 'images_plain'),
            ('image_shading', 'images_shading'),
            ('image_grid', 'images_grid'),
        ),
    },
    {
        'dataset_id': 'regap_clock_ranking_test',
        'task': 'clock_ranking',
        'path': 'clock_ranking/test-00000-of-00001.parquet',
        'conditions': (
            ('image_plain', 'images_plain'),
            ('image_numbering', 'images_number'),
            ('image_shading', 'images_shading'),
            ('image_grid', 'images_grid'),
        ),
    },
    {
        'dataset_id': 'regap_transformation_prediction_test',
        'task': 'transformation_prediction',
        'path': 'transformation_prediction/test-00000-of-00001.parquet',
        'conditions': (
            ('image_plain', 'images_plain'),
            ('image_shading', 'images_shading'),
            ('image_grid', 'images_grid'),
        ),
    },
)

DATASET_URL = {
    spec['dataset_id']:
    f'https://huggingface.co/datasets/{HF_REPO_ID}/resolve/{HF_REVISION}/{spec["path"]}'
    for spec in DATASET_SPECS
}


def get_dataset_spec(dataset: str) -> dict:
    for spec in DATASET_SPECS:
        if spec['dataset_id'] == dataset:
            return spec
    raise ValueError(f"Unknown ReGap-Bench dataset '{dataset}'.")


def build_prompt(question: str, task: str) -> str:
    if task not in PROMPT_TEMPLATES:
        raise ValueError(f"Unknown ReGap-Bench task '{task}'.")
    if not isinstance(question, str) or not question:
        raise ValueError('Question text is empty.')
    return PROMPT_TEMPLATES[task].format(question=question)


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_to_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _restore_blank_prediction(value: Any) -> Any:
    if isinstance(value, str):
        return value
    if value is None:
        return ''
    if isinstance(value, (list, tuple, dict, set, np.ndarray)):
        return value
    try:
        is_blank = bool(pd.isna(value))
    except (TypeError, ValueError):
        return value
    return '' if is_blank else value


def _image_bytes(value: Any) -> bytes:
    if not isinstance(value, dict):
        raise TypeError(f'Expected a parquet image struct, got {type(value).__name__}.')
    data = value.get('bytes')
    if isinstance(data, memoryview):
        return data.tobytes()
    if isinstance(data, bytearray):
        return bytes(data)
    if isinstance(data, bytes):
        return data
    raise TypeError('Parquet image value does not contain encoded bytes.')


def _local_parquet_path(spec: dict) -> Path:
    return Path(LMUDataRoot()) / LOCAL_CACHE_SUBDIR / spec['path']


def _resolve_parquet(spec: dict) -> Path:
    local_path = _local_parquet_path(spec)
    if local_path.exists():
        return local_path

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=spec['path'],
        repo_type='dataset',
        revision=HF_REVISION,
    )
    return Path(downloaded)


class ReGapBenchDataset(ImageBaseDataset):
    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    DATASET_URL = DATASET_URL
    DATASET_MD5 = {}
    force_use_dataset_prompt = True
    INFER_FAIL_MARKERS = ()
    JUDGE_FAIL_MARKERS = ()

    def __init__(
        self,
        dataset='regap_shape_counting_test',
        skip_noimg=True,
        sample_ids=None,
        validate_protocol=True,
    ):
        self.sample_ids = list(sample_ids) if sample_ids is not None else None
        self.validate_protocol = bool(validate_protocol)
        self.task = None
        self.condition_order = []
        self.scene_ids = []
        super().__init__(dataset=dataset, skip_noimg=skip_noimg)

    def load_data(self, dataset):
        spec = get_dataset_spec(dataset)
        self.task = spec['task']
        self.condition_order = [setting for _, setting in spec['conditions']]
        parquet_path = _resolve_parquet(spec)
        frame = pd.read_parquet(parquet_path)

        expected_columns = [column for column, _ in spec['conditions']]
        if self.validate_protocol:
            image_columns = [column for column in frame.columns if column.startswith('image_')]
            if len(frame) != 200:
                raise ValueError(
                    f'{dataset} must contain 200 test rows, found {len(frame)}.'
                )
            if image_columns != expected_columns:
                raise ValueError(
                    f'{dataset} condition columns must be {expected_columns}, '
                    f'found {image_columns}.'
                )
            missing = {'question', 'answer', 'info'} - set(frame.columns)
            if missing:
                raise ValueError(f'{dataset} is missing columns: {sorted(missing)}.')

        rows = []
        for scene_id, (_, row) in enumerate(frame.iterrows()):
            answer = _to_jsonable(row['answer'])
            info = _to_jsonable(row['info'])
            for column, setting in spec['conditions']:
                if column not in frame.columns:
                    raise ValueError(f'{dataset} is missing condition column {column}.')
                image = _image_bytes(row[column])
                sample_id = f'{dataset}/{setting}/{scene_id}'
                rows.append({
                    'index': sample_id,
                    'dataset_id': dataset,
                    'task': spec['task'],
                    'setting': setting,
                    'scene_id': int(scene_id),
                    'question': str(row['question']),
                    'answer': json.dumps(answer, ensure_ascii=False),
                    'info': json.dumps(info, ensure_ascii=False),
                    'image': base64.b64encode(image).decode('ascii'),
                    'image_path': f'{setting}/{scene_id}.png',
                })

        data = pd.DataFrame(rows)
        if self.sample_ids is not None:
            expected = {str(sample_id) for sample_id in self.sample_ids}
            available = set(data['index'])
            missing = expected - available
            if missing:
                raise ValueError(f'Unknown sample_ids for {dataset}: {sorted(missing)}')
            data = data[data['index'].isin(expected)].reset_index(drop=True)

        self.scene_ids = [int(value) for value in data['scene_id'].drop_duplicates()]
        return data

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        if self.meta_only:
            image_paths = toliststr(line['image_path'])
        else:
            image_paths = self.dump_image(line)
        if len(image_paths) != 1:
            raise ValueError(f'Expected one image for {line["index"]}, found {len(image_paths)}.')
        prompt = build_prompt(str(line['question']), str(line['task']))
        return [
            dict(type='text', value=prompt, call_id=logical_call_id(str(line['index']))),
            dict(type='image', value=image_paths[0]),
        ]

    def dump_image(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        image_path = Path(self.img_root) / str(line['image_path'])
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(base64.b64decode(line['image'], validate=True))
        return [str(image_path)]

    def _ground_truth(self, answer_json: str, task: str) -> Any:
        value = json.loads(answer_json)
        if task == 'transformation_prediction':
            return normalize_choice_label(value)
        return value

    def evaluate(self, eval_file, **judge_kwargs):
        predictions = load(eval_file)
        if not isinstance(predictions, pd.DataFrame):
            predictions = pd.DataFrame(predictions)
        if 'index' not in predictions or 'prediction' not in predictions:
            raise ValueError('ReGap-Bench predictions require `index` and `prediction` columns.')

        spreadsheet_predictions = (
            Path(str(eval_file)).suffix.lower() in SPREADSHEET_PREDICTION_SUFFIXES
        )
        prediction_map = {}
        for _, row in predictions.iterrows():
            sample_id = str(row['index'])
            if sample_id in prediction_map:
                raise ValueError(f'Duplicate prediction for sample {sample_id}.')
            value = row['prediction']
            if spreadsheet_predictions:
                value = _restore_blank_prediction(value)
            prediction_map[sample_id] = value

        expected_ids = [str(value) for value in self.data['index']]
        missing = [sample_id for sample_id in expected_ids if sample_id not in prediction_map]
        extra = sorted(set(prediction_map) - set(expected_ids))
        if missing or extra:
            raise RuntimeError(
                f'Incomplete or mismatched ReGap-Bench predictions: '
                f'{len(missing)} missing, {len(extra)} extra.'
            )

        extractor = select_answer_extractor(self.task)
        items = []
        for _, row in self.data.iterrows():
            sample_id = str(row['index'])
            raw_value = prediction_map[sample_id]
            answer = json.loads(row['answer'])
            info = json.loads(row['info'])
            prompt = build_prompt(str(row['question']), self.task)
            ground_truth = self._ground_truth(row['answer'], self.task)
            prediction = extractor(raw_value)
            is_correct = prediction == ground_truth
            item = {
                'sample_id': sample_id,
                'index': sample_id,
                'dataset_id': row['dataset_id'],
                'task': row['task'],
                'setting': row['setting'],
                'scene_id': int(row['scene_id']),
                'raw_model_output': raw_value,
                'prediction': raw_value,
                'prompt': prompt,
                'answer': answer,
                'info': info,
                'extracted_prediction': prediction,
                'ground_truth': ground_truth,
                'is_correct': bool(is_correct),
                'correct': bool(is_correct),
                'score': 1.0 if is_correct else 0.0,
            }
            items.append(item)

        condition_metrics = []
        for setting in self.condition_order:
            setting_items = [item for item in items if item['setting'] == setting]
            if not setting_items:
                continue
            total = len(setting_items)
            correct = sum(item['is_correct'] for item in setting_items)
            condition_metrics.append({
                'task': self.task,
                'setting': setting,
                'total_evaluated': total,
                'correct_predictions': correct,
                'accuracy_percentage': correct / total * 100.0,
            })

        effect_metrics = []
        plain = next(
            (entry for entry in condition_metrics if entry['setting'] == 'images_plain'), None
        )
        if plain is not None:
            plain_scenes = {
                item['scene_id'] for item in items if item['setting'] == 'images_plain'
            }
            for entry in condition_metrics:
                if entry['setting'] == 'images_plain':
                    continue
                scenes = {
                    item['scene_id'] for item in items if item['setting'] == entry['setting']
                }
                if scenes != plain_scenes:
                    continue
                effect_metrics.append({
                    'task': self.task,
                    'setting': entry['setting'],
                    'paired_scenes': len(scenes),
                    'delta_vs_plain': entry['accuracy_percentage']
                    - plain['accuracy_percentage'],
                })

        metrics = {
            'task': self.task,
            'conditions': condition_metrics,
            'reference_effect': effect_metrics,
        }
        details_path = get_intermediate_file_path(
            str(eval_file), '_regap_details', target_format='json'
        )
        Path(details_path).parent.mkdir(parents=True, exist_ok=True)
        with open(details_path, 'w', encoding='utf-8') as fout:
            json.dump(
                {'items': items, 'metrics': metrics},
                fout,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        return metrics
