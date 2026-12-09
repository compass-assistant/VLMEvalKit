"""BrailleBench integration for the pinned kartik0806/BrailleBench benchmark revision."""

import json
import re
import unicodedata
from collections import Counter
from hashlib import sha256
from pathlib import Path, PurePosixPath

import pandas as pd
from sacrebleu.metrics import CHRF

from vlmeval.smp import LMUDataRoot, download_file, dump, get_intermediate_file_path, load
from .image_base import ImageBaseDataset


DATASET_NAME = 'BrailleBench'
DEFAULT_PROMPT = 'Identify the Braille cells and translate them into plain text.'
OFFICIAL_COMMIT = '04a075a3cea8a72d635e5ea9dbe142c0673ebb1f'
OFFICIAL_RAW_ROOT = (
    f'https://raw.githubusercontent.com/kartik0806/BrailleBench/{OFFICIAL_COMMIT}/'
    'real-braille-images/benchmark'
)
OFFICIAL_LABELS_SHA256 = 'b32f4cd78207be668cff3d075bd4613b2acfe0dc396863734b5a0a2453888ab6'
OFFICIAL_SAMPLES = 259
OFFICIAL_GRADE_COUNTS = {1: 215, 2: 44}
METRIC_KEYS = (
    'samples',
    'truth_characters',
    'predicted_characters',
    'truth_words',
    'predicted_words',
    'character_edit_distance',
    'word_edit_distance',
    'cer',
    'character_accuracy',
    'wer',
    'word_accuracy',
    'normalized_cer',
    'normalized_character_accuracy',
    'normalized_wer',
    'normalized_word_accuracy',
    'exact_match',
    'normalized_exact_match',
    'chrf',
    'normalized_edit_similarity',
    'word_precision',
    'word_recall',
    'word_f1',
)
def normalize_text(text):
    if text is None:
        return ''
    text = unicodedata.normalize('NFKC', str(text))
    text = text.lower()
    return re.sub(r'\s+', ' ', text).strip()


def levenshtein_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i in range(1, len(reference) + 1):
        current = [i] + [0] * len(hypothesis)
        for j in range(1, len(hypothesis) + 1):
            substitution_cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + substitution_cost,
            )
        previous = current
    return previous[-1]


def calculate_cer(truth, predicted):
    if len(truth) == 0:
        return 0.0 if len(predicted) == 0 else 1.0
    return levenshtein_distance(truth, predicted) / len(truth)


def calculate_wer(truth, predicted):
    truth_words = truth.split()
    predicted_words = predicted.split()
    if len(truth_words) == 0:
        return 0.0 if len(predicted_words) == 0 else 1.0
    return levenshtein_distance(truth_words, predicted_words) / len(truth_words)


def normalized_edit_similarity(truth, predicted):
    max_len = max(len(truth), len(predicted))
    if max_len == 0:
        return 1.0
    return max(0.0, 1.0 - levenshtein_distance(truth, predicted) / max_len)


def word_precision_recall_f1(truth, predicted):
    truth_words = truth.split()
    predicted_words = predicted.split()
    matching = sum((Counter(truth_words) & Counter(predicted_words)).values())
    if len(predicted_words) == 0:
        precision = 1.0 if len(truth_words) == 0 else 0.0
    else:
        precision = matching / len(predicted_words)
    if len(truth_words) == 0:
        recall = 1.0 if len(predicted_words) == 0 else 0.0
    else:
        recall = matching / len(truth_words)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def evaluate_ocr_records(records):
    chrf_metric = CHRF()
    total_char_distance = 0
    total_truth_chars = 0
    total_word_distance = 0
    total_truth_words = 0
    total_norm_char_distance = 0
    total_norm_truth_chars = 0
    total_norm_word_distance = 0
    total_norm_truth_words = 0
    exact_matches = 0
    normalized_exact_matches = 0
    total_chrf = 0.0
    total_edit_similarity = 0.0
    total_word_precision = 0.0
    total_word_recall = 0.0
    total_word_f1 = 0.0
    total_pred_chars = 0
    total_pred_words = 0
    valid_records = 0

    for index, item in enumerate(records):
        if 'truth' not in item or 'predicted' not in item:
            raise ValueError(f"Record {index} is missing 'truth' or 'predicted'.")
        truth = str(item['truth'] if item['truth'] is not None else '')
        predicted = str(item['predicted'] if item['predicted'] is not None else '')
        norm_truth = normalize_text(truth)
        norm_predicted = normalize_text(predicted)

        char_distance = levenshtein_distance(truth, predicted)
        total_char_distance += char_distance
        total_truth_chars += len(truth)
        total_pred_chars += len(predicted)

        truth_words = truth.split()
        pred_words = predicted.split()
        total_word_distance += levenshtein_distance(truth_words, pred_words)
        total_truth_words += len(truth_words)
        total_pred_words += len(pred_words)

        total_norm_char_distance += levenshtein_distance(norm_truth, norm_predicted)
        total_norm_truth_chars += len(norm_truth)
        total_norm_word_distance += levenshtein_distance(
            norm_truth.split(), norm_predicted.split())
        total_norm_truth_words += len(norm_truth.split())

        if truth == predicted:
            exact_matches += 1
        if norm_truth == norm_predicted:
            normalized_exact_matches += 1

        total_chrf += chrf_metric.sentence_score(predicted, [truth]).score
        total_edit_similarity += normalized_edit_similarity(norm_truth, norm_predicted)
        precision, recall, f1 = word_precision_recall_f1(norm_truth, norm_predicted)
        total_word_precision += precision
        total_word_recall += recall
        total_word_f1 += f1
        valid_records += 1

    if valid_records == 0:
        raise ValueError('No records found in input JSON.')

    cer = total_char_distance / total_truth_chars if total_truth_chars > 0 else 0.0
    wer = total_word_distance / total_truth_words if total_truth_words > 0 else 0.0
    normalized_cer = (
        total_norm_char_distance / total_norm_truth_chars
        if total_norm_truth_chars > 0 else 0.0
    )
    normalized_wer = (
        total_norm_word_distance / total_norm_truth_words
        if total_norm_truth_words > 0 else 0.0
    )
    return {
        'samples': valid_records,
        'truth_characters': total_truth_chars,
        'predicted_characters': total_pred_chars,
        'truth_words': total_truth_words,
        'predicted_words': total_pred_words,
        'character_edit_distance': total_char_distance,
        'word_edit_distance': total_word_distance,
        'cer': cer,
        'character_accuracy': max(0.0, 1.0 - cer),
        'wer': wer,
        'word_accuracy': max(0.0, 1.0 - wer),
        'normalized_cer': normalized_cer,
        'normalized_character_accuracy': max(0.0, 1.0 - normalized_cer),
        'normalized_wer': normalized_wer,
        'normalized_word_accuracy': max(0.0, 1.0 - normalized_wer),
        'exact_match': exact_matches / valid_records,
        'normalized_exact_match': normalized_exact_matches / valid_records,
        'chrf': total_chrf / valid_records,
        'normalized_edit_similarity': total_edit_similarity / valid_records,
        'word_precision': total_word_precision / valid_records,
        'word_recall': total_word_recall / valid_records,
        'word_f1': total_word_f1 / valid_records,
    }


def extract_prediction(text):
    text = '' if text is None else str(text)
    match = re.search(r'####\s*(.*)$', text.strip(), re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def _prediction_text(value):
    if value is None:
        return ''
    try:
        if pd.isna(value):
            return ''
    except (TypeError, ValueError):
        pass
    return str(value)


def _read_jsonl(path):
    records = []
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))
    return records


def _verify_official_labels_digest(labels_file):
    digest = sha256(Path(labels_file).read_bytes()).hexdigest()
    if digest != OFFICIAL_LABELS_SHA256:
        raise ValueError(f'BrailleBench labels SHA-256 mismatch: {digest}')


def _read_sample_ids(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(payload, dict):
        for key in ('sample_ids', 'selected_ids', 'ids'):
            if key in payload:
                payload = payload[key]
                break
    if not isinstance(payload, list) or not payload:
        raise ValueError(f'Sample ID file must contain a nonempty list: {path}')
    sample_ids = [str(value) for value in payload]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f'Sample ID file contains duplicates: {path}')
    return sample_ids


def _validate_image_path(relative_path):
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError('Every BrailleBench label needs a nonempty image_path')
    path = PurePosixPath(relative_path)
    if path.is_absolute() or '..' in path.parts or path.suffix.lower() != '.png':
        raise ValueError(f'Invalid BrailleBench image_path: {relative_path!r}')
    if len(path.parts) != 2 or path.parts[0] != 'braillebench':
        raise ValueError(f'BrailleBench image_path must be braillebench/<name>.png: {relative_path!r}')


def _validate_records(records, image_root, validate_full):
    if not records:
        raise ValueError('BrailleBench labels.jsonl is empty')
    ids = []
    image_paths = []
    grade_counts = Counter()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f'BrailleBench label {index} is not an object')
        if 'id' not in record or str(record['id']) == '':
            raise ValueError(f'BrailleBench label {index} has no id')
        if not isinstance(record.get('ground_truth'), str) or not record['ground_truth'].strip():
            raise ValueError(f'BrailleBench label {index} has an empty ground_truth')
        grade = record.get('grade')
        if isinstance(grade, bool) or not isinstance(grade, int) or grade not in OFFICIAL_GRADE_COUNTS:
            raise ValueError(f'BrailleBench label {index} has invalid grade: {grade!r}')
        _validate_image_path(record.get('image_path'))
        ids.append(str(record['id']))
        image_paths.append(record['image_path'])
        grade_counts[grade] += 1

    if len(ids) != len(set(ids)):
        raise ValueError('BrailleBench label ids are not unique')
    if len(image_paths) != len(set(image_paths)):
        raise ValueError('BrailleBench image paths are not unique')
    if validate_full:
        if len(records) != OFFICIAL_SAMPLES:
            raise ValueError(
                f'BrailleBench must contain {OFFICIAL_SAMPLES} labels, got {len(records)}')
        if dict(grade_counts) != OFFICIAL_GRADE_COUNTS:
            raise ValueError(
                f'BrailleBench grade counts must be {OFFICIAL_GRADE_COUNTS}, got {dict(grade_counts)}')

    image_root = Path(image_root)
    expected = set(image_paths)
    actual = {
        path.relative_to(image_root).as_posix()
        for path in image_root.rglob('*.png')
        if path.is_file()
    }
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise ValueError(
            f'BrailleBench image set mismatch: missing={missing[:5]}, extra={extra[:5]}')


class BrailleBench(ImageBaseDataset):
    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    DATASET_URL = {'BrailleBench': f'{OFFICIAL_RAW_ROOT}/labels.jsonl'}
    force_use_dataset_prompt = True

    def __init__(
        self,
        dataset=DATASET_NAME,
        data_root=None,
        labels_file=None,
        sample_ids_file=None,
        validate_full=True,
        **kwargs,
    ):
        if dataset != DATASET_NAME:
            raise ValueError(f'Unsupported BrailleBench dataset: {dataset}')
        self._explicit_data_root = data_root is not None
        self._explicit_labels_file = labels_file is not None
        self.braille_data_root = Path(data_root).expanduser() if data_root else Path(LMUDataRoot()) / DATASET_NAME
        self.labels_file = Path(labels_file).expanduser() if labels_file else None
        self.sample_ids_file = Path(sample_ids_file).expanduser() if sample_ids_file else None
        self.validate_full = bool(validate_full)
        super().__init__(dataset=dataset, skip_noimg=False)
        self.data['index'] = [str(value) for value in self.data['index']]

    @classmethod
    def supported_datasets(cls):
        return [DATASET_NAME]

    def _layout_candidates(self):
        if self.labels_file is not None:
            return [(self.labels_file, self.labels_file.parent)]
        return [
            (self.braille_data_root / 'real-braille-images' / 'benchmark' / 'labels.jsonl',
             self.braille_data_root / 'real-braille-images' / 'benchmark'),
            (self.braille_data_root / 'labels.jsonl', self.braille_data_root),
        ]

    def _download_official_data(self):
        target = self.braille_data_root / 'real-braille-images' / 'benchmark'
        labels_file = target / 'labels.jsonl'
        target.mkdir(parents=True, exist_ok=True)
        download_file(f'{OFFICIAL_RAW_ROOT}/labels.jsonl', str(labels_file))
        _verify_official_labels_digest(labels_file)
        for record in _read_jsonl(labels_file):
            _validate_image_path(record.get('image_path'))
            image_file = target / record['image_path']
            image_file.parent.mkdir(parents=True, exist_ok=True)
            if not image_file.is_file():
                download_file(f"{OFFICIAL_RAW_ROOT}/{record['image_path']}", str(image_file))
        return labels_file, target

    def _resolve_layout(self):
        for labels_file, image_root in self._layout_candidates():
            if labels_file.is_file():
                return labels_file, image_root
        if not self._explicit_data_root and not self._explicit_labels_file:
            return self._download_official_data()
        candidates = ', '.join(str(path) for path, _ in self._layout_candidates())
        raise FileNotFoundError(f'BrailleBench labels.jsonl not found; checked: {candidates}')

    def load_data(self, dataset):
        labels_file, image_root = self._resolve_layout()
        if self.validate_full:
            _verify_official_labels_digest(labels_file)
        records = _read_jsonl(labels_file)
        _validate_records(records, image_root, self.validate_full)
        self.data_path = str(labels_file)

        if self.sample_ids_file is not None:
            by_id = {str(record['id']): record for record in records}
            selected_ids = _read_sample_ids(self.sample_ids_file)
            unknown = [sample_id for sample_id in selected_ids if sample_id not in by_id]
            if unknown:
                raise ValueError(f'Unknown BrailleBench sample ids: {unknown[:5]}')
            records = [by_id[sample_id] for sample_id in selected_ids]

        rows = []
        for record in records:
            image_file = image_root / record['image_path']
            rows.append({
                'index': str(record['id']),
                'question': DEFAULT_PROMPT,
                'image_path': str(image_file),
                'relative_image_path': record['image_path'],
                'answer': record['ground_truth'],
                'id': record['id'],
                'grade': record['grade'],
            })
        return pd.DataFrame(rows)

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        return [
            dict(type='image', value=str(line['image_path']), sample_id=str(line['id'])),
            dict(type='text', value=DEFAULT_PROMPT),
        ]

    def _ordered_predictions(self, data):
        if isinstance(data, dict):
            data = pd.DataFrame(data)
        elif isinstance(data, list):
            data = pd.DataFrame(data)
        if not isinstance(data, pd.DataFrame) or 'prediction' not in data:
            raise ValueError('BrailleBench prediction file must contain a prediction column')
        if len(data) != len(self.data):
            raise ValueError(
                f'BrailleBench requires one prediction per label: expected {len(self.data)}, got {len(data)}')
        if 'index' in data:
            actual_indices = [str(value) for value in data['index']]
            if len(actual_indices) != len(set(actual_indices)):
                raise ValueError('BrailleBench prediction indices are not unique')
            expected_indices = [str(value) for value in self.data['index']]
            if set(actual_indices) != set(expected_indices):
                raise ValueError('BrailleBench prediction indices do not match the labels')
            data = data.iloc[[actual_indices.index(index) for index in expected_indices]]
        return data.reset_index(drop=True)

    def evaluate(self, eval_file, **judge_kwargs):
        data = self._ordered_predictions(load(eval_file))
        truths = []
        predictions = []
        raw_predictions = []
        detail = data.copy()
        chrf_metric = CHRF()

        for position, row in data.iterrows():
            raw_prediction = _prediction_text(row['prediction'])
            truth = str(self.data.iloc[position]['answer'])
            prediction = extract_prediction(raw_prediction)
            norm_truth = normalize_text(truth)
            norm_prediction = normalize_text(prediction)
            matched = norm_truth == norm_prediction
            truths.append(truth)
            predictions.append(prediction)
            raw_predictions.append(raw_prediction)
            detail.at[position, 'eval_gt'] = truth
            detail.at[position, 'eval_pred'] = prediction
            detail.at[position, 'eval_match'] = matched
            detail.at[position, 'eval_score'] = float(matched)
            detail.at[position, 'score'] = float(matched)
            detail.at[position, 'character_edit_distance'] = levenshtein_distance(truth, prediction)
            detail.at[position, 'word_edit_distance'] = levenshtein_distance(
                truth.split(), prediction.split())
            detail.at[position, 'normalized_edit_similarity'] = normalized_edit_similarity(
                norm_truth, norm_prediction)
            detail.at[position, 'chrf'] = chrf_metric.sentence_score(prediction, [truth]).score

        records = [
            {'truth': truth, 'predicted': prediction}
            for truth, prediction in zip(truths, predictions)
        ]
        metrics = evaluate_ocr_records(records)
        for grade, label in ((1, 'Grade 1'), (2, 'Grade 2')):
            partition = [
                record for record, row in zip(records, self.data.itertuples(index=False))
                if int(row.grade) == grade
            ]
            if partition:
                metrics[label] = evaluate_ocr_records(partition)

        detail['raw_prediction'] = raw_predictions
        result_file = get_intermediate_file_path(eval_file, '_results')
        score_file = get_intermediate_file_path(eval_file, '_score', 'json')
        dump(detail, result_file)
        dump(metrics, score_file)
        return metrics

    @classmethod
    def report_primary_metric(cls, metrics):
        if not isinstance(metrics, dict) or 'character_accuracy' not in metrics:
            return super().report_primary_metric(metrics)
        return {'character_accuracy': float(metrics['character_accuracy'])}
