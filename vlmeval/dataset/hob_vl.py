"""Hob-VL: visually grounded Boolean reasoning and object identification.

The release is pinned at ``75acd8b2d0c07bfa010cda7c54fbd3dc308efdc5``.
Four independent aliases expose the symbolic and structured natural-language
presentations of the 6,000 Boolean and 1,000 identification questions.  Only
the released prompt text and referenced image are model inputs; answers,
candidate truth values, scene records, and audit material are used locally.
"""

from __future__ import annotations

import ast
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path, PureWindowsPath

import pandas as pd

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from .image_base import ImageBaseDataset
from .utils.hob_vl import (
    ANSWER_FORMATS,
    DEFAULT_MAX_IMAGE_EDGE,
    DEFAULT_PROMPT_POLICY,
    PROMPT_POLICIES,
    image_hashes,
    logical_call_id,
    paired_metrics,
    parse_prediction,
    prepare_prompt,
    sha256_bytes,
    summarize_hob_vl,
)

PINNED_REVISION = '75acd8b2d0c07bfa010cda7c54fbd3dc308efdc5'
RAW_ROOT = f'https://raw.githubusercontent.com/Yuzhou-Wang99/Hob-VL/{PINNED_REVISION}/'
RELEASE_MANIFEST = 'release_manifest.json'
DATA_DIR = 'dataset/hob_vl_v1'

FORMATS = {
    'HobVL_Boolean_Symbolic': {
        'slug': 'boolean-symbolic',
        'inputs': f'{DATA_DIR}/model_inputs.jsonl',
        'answers': f'{DATA_DIR}/dataset.jsonl',
        'task': 'yes-no',
        'count': 6000,
    },
    'HobVL_Boolean_NaturalLanguage': {
        'slug': 'boolean-natural-language',
        'inputs': f'{DATA_DIR}/model_inputs_natural_language.jsonl',
        'answers': f'{DATA_DIR}/dataset.jsonl',
        'task': 'yes-no',
        'count': 6000,
    },
    'HobVL_Identification_Symbolic': {
        'slug': 'identification-symbolic',
        'inputs': f'{DATA_DIR}/model_inputs_photo_identification_1000_symbolic.jsonl',
        'answers': f'{DATA_DIR}/photo_identification_1000.json',
        'task': 'identification',
        'count': 1000,
    },
    'HobVL_Identification_NaturalLanguage': {
        'slug': 'identification-natural-language',
        'inputs': f'{DATA_DIR}/model_inputs_photo_identification_1000.jsonl',
        'answers': f'{DATA_DIR}/photo_identification_1000.json',
        'task': 'identification',
        'count': 1000,
    },
}
ALIASES = tuple(FORMATS)
SLUG_TO_ALIAS = {spec['slug']: alias for alias, spec in FORMATS.items()}
REQUIRED_TEXT_FILES = tuple(sorted({
    relative
    for spec in FORMATS.values()
    for relative in (spec['inputs'], spec['answers'])
}))
PAIRED_FORMAT_GROUPS = (
    ('boolean', 'HobVL_Boolean_Symbolic', 'HobVL_Boolean_NaturalLanguage'),
    ('identification', 'HobVL_Identification_Symbolic', 'HobVL_Identification_NaturalLanguage'),
)
FORMAT_PAIRS = tuple((left, right) for _, left, right in PAIRED_FORMAT_GROUPS)
EXPECTED_IMAGES = 1046
EXPECTED_PHOTOS = 46
EXPECTED_QUESTION_IDS = 7000
EXPECTED_PROMPT_ROWS = 14000
FROZEN_RELEASE_MANIFEST_SHA256 = (
    '4c88f40de73e6f288ef491805f24840487c6156f4bb14db76ed820868baf453c'
)
METADATA_FIELDS = (
    'track', 'variant', 'cohort', 'scene_family', 'scene_id',
    'formula_family_id', 'semantic_function_id',
    'scene_target_family_id', 'image_index', 'split',
)


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path):
    with path.open(encoding='utf-8-sig') as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{number}: invalid JSON: {exc.msg}') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{number}: expected a JSON object')
            if not isinstance(row.get('id'), str) or not row['id'].strip():
                raise ValueError(f'{path}:{number}: id must be a nonempty string')
            yield row


def _read_answers(path: Path):
    with path.open(encoding='utf-8-sig') as handle:
        first = ''
        while True:
            char = handle.read(1)
            if not char or not char.isspace():
                first = char
                break
    if first != '[':
        yield from _read_jsonl(path)
        return
    try:
        rows = json.loads(path.read_text(encoding='utf-8-sig'))
    except json.JSONDecodeError as exc:
        raise ValueError(f'{path}: invalid JSON: {exc.msg}') from exc
    if not isinstance(rows, list):
        raise ValueError(f'{path}: expected a JSON list of answer objects')
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f'{path}:{number}: expected a JSON object')
        if not isinstance(row.get('id'), str) or not row['id'].strip():
            raise ValueError(f'{path}:{number}: id must be a nonempty string')
        yield row


def _check_candidates(value, where: str) -> tuple:
    if (not isinstance(value, list) or not value
            or any(not isinstance(label, str) or not label.strip() for label in value)
            or len({label.upper() for label in value}) != len(value)):
        raise ValueError(f'{where} must be a list of unique nonempty strings')
    return tuple(value)


@lru_cache(maxsize=8)
def _load_answer_map_cached(path_str: str, size: int, mtime_ns: int) -> dict:
    del size, mtime_ns
    path = Path(path_str)
    gold = {}
    for row in _read_answers(path):
        identifier = row['id']
        if identifier in gold:
            raise ValueError(f'Duplicate answer id: {identifier}')
        if not isinstance(row.get('input'), dict) or not isinstance(row.get('audit', {}), dict):
            raise ValueError(f'{identifier}: input and audit must be JSON objects')
        expected_image = row['input'].get('image_path')
        if not isinstance(expected_image, str) or not expected_image:
            raise ValueError(f'{identifier}: answer record needs input.image_path')
        task = row.get('task')
        if task == 'single_object_identification':
            candidates = _check_candidates(
                row['input'].get('candidate_labels'),
                f'{identifier}: input.candidate_labels',
            )
            if row.get('target') not in candidates:
                raise ValueError(f'{identifier}: target must be one of its candidate_labels')
            gold_task = 'identification'
        elif task is None:
            if row.get('target') not in ('Yes', 'No'):
                raise ValueError(f'{identifier}: target must be Yes or No')
            candidates = None
            gold_task = 'yes-no'
        else:
            raise ValueError(f'{identifier}: unknown answer task: {task}')
        metadata = {key: row.get(key) for key in (
            'track', 'variant', 'scene_id', 'scene_family', 'formula_family_id',
            'semantic_function_id', 'split', 'image_index', 'scene_target_family_id',
        )}
        if metadata['track'] is None and gold_task == 'identification':
            metadata['track'] = 'photo'
        metadata['cohort'] = row.get('audit', {}).get('cohort')
        gold[identifier] = {
            'target': row['target'],
            'image_path': expected_image,
            'metadata': metadata,
            'task': gold_task,
            'candidates': candidates,
        }
    return gold


def _load_answer_map(path: Path) -> dict:
    stat = path.stat()
    return _load_answer_map_cached(str(path), stat.st_size, stat.st_mtime_ns)


def _resolve_data_root(data_root) -> Path:
    if data_root:
        return Path(data_root).expanduser().resolve()
    env_root = os.environ.get('HOB_VL_ROOT')
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(LMUDataRoot()) / 'Hob-VL'


def _read_release_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise ValueError(f'{path}: invalid JSON: {exc.msg}') from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get('files'), dict):
        raise ValueError(f'{path}: release manifest must contain a files object')
    for relative, expected in manifest['files'].items():
        if (not isinstance(relative, str) or not relative
                or not isinstance(expected, str) or len(expected) != 64
                or any(character not in '0123456789abcdef' for character in expected.lower())):
            raise ValueError(f'{path}: invalid checksum entry for {relative!r}')
    return manifest


def _verify_release_manifest(path: Path, expected_sha256: str | None) -> None:
    if expected_sha256 is None:
        return
    actual = _sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(
            f'Hob-VL release manifest hash mismatch for {path}: '
            f'{actual} != {expected_sha256}'
        )


@lru_cache(maxsize=8)
def _release_manifest_cached(root_str: str, size: int, mtime_ns: int) -> dict:
    del size, mtime_ns
    return _read_release_manifest(Path(root_str) / RELEASE_MANIFEST)


def _download_file(url: str, destination: Path, expected_sha256: str | None = None) -> None:
    import urllib.request

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.part')
    try:
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as handle:
            shutil.copyfileobj(response, handle)
        if expected_sha256:
            actual = _sha256_file(temporary)
            if actual != expected_sha256:
                raise ValueError(
                    f'Downloaded file hash mismatch for {destination.name}: '
                    f'{actual} != {expected_sha256}'
                )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _ensure_release_file(root: Path, relative: str, manifest: dict | None) -> Path:
    if not isinstance(manifest, dict) or not isinstance(manifest.get('files'), dict):
        raise FileNotFoundError('Hob-VL integrity manifest is required before file access')
    relative = relative.replace('\\', '/')
    expected = manifest['files'].get(relative)
    if not isinstance(expected, str):
        raise ValueError(f'Hob-VL release manifest has no checksum for {relative}')
    path = root / relative
    if path.is_file() and path.stat().st_size:
        _verify_release_hash(path, expected)
        return path
    if os.environ.get('HOB_VL_NO_DOWNLOAD') == '1':
        raise FileNotFoundError(f'Hob-VL file is missing and downloads are disabled: {path}')
    _download_file(RAW_ROOT + relative, path, expected)
    _verify_release_hash(path, expected)
    return path


def _ensure_release_manifest(root: Path, expected_sha256: str | None) -> dict:
    path = root / RELEASE_MANIFEST
    if path.is_file():
        _verify_release_manifest(path, expected_sha256)
        stat = path.stat()
        return _release_manifest_cached(str(root), stat.st_size, stat.st_mtime_ns)
    if os.environ.get('HOB_VL_NO_DOWNLOAD') == '1':
        raise FileNotFoundError(f'Hob-VL release manifest is missing: {path}')
    _download_file(RAW_ROOT + RELEASE_MANIFEST, path, expected_sha256)
    _verify_release_manifest(path, expected_sha256)
    stat = path.stat()
    return _release_manifest_cached(str(root), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=8192)
def _verify_release_hash_cached(path_str: str, size: int, mtime_ns: int, expected: str) -> bool:
    del size, mtime_ns
    actual = _sha256_file(Path(path_str))
    if actual != expected:
        raise ValueError(
            f'Hob-VL release hash mismatch for {path_str}: {actual} != {expected}'
        )
    return True


def _verify_release_hash(path: Path, expected: str) -> None:
    stat = path.stat()
    _verify_release_hash_cached(str(path.resolve()), stat.st_size, stat.st_mtime_ns, expected)


def _safe_image_path(root: Path, relative: str) -> Path:
    normalized = relative.replace('\\', '/')
    if Path(normalized).is_absolute() or PureWindowsPath(normalized).drive:
        raise ValueError(f'Image path must be relative to the release root: {relative}')
    path = (root / normalized).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Image path escapes the release root: {relative}')
    return path


def _release_format_rows(root: Path, spec: dict, manifest: dict) -> list[dict]:
    inputs_path = _ensure_release_file(root, spec['inputs'], manifest)
    answers_path = _ensure_release_file(root, spec['answers'], manifest)
    answers = _load_answer_map(answers_path)
    if len(answers) != spec['count']:
        raise ValueError(
            f"{spec['slug']}: expected {spec['count']} answers, found {len(answers)}"
        )
    rows = []
    seen = set()
    for row in _read_jsonl(inputs_path):
        identifier = row['id']
        if not identifier.startswith('hob_vl_'):
            raise ValueError(f'{spec["slug"]}: unexpected question id {identifier!r}')
        if identifier in seen:
            raise ValueError(f'{spec["slug"]}: duplicate input id {identifier}')
        seen.add(identifier)
        if identifier not in answers:
            raise ValueError(f'{spec["slug"]}: missing answer for {identifier}')
        if any(key in row for key in ('target', 'answer', 'audit')):
            raise ValueError(f'{identifier}: model inputs contain answer or audit fields')
        prompt = row.get('prompt')
        image_path = row.get('image_path')
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f'{identifier}: prompt must be a nonempty string')
        if not isinstance(image_path, str) or not image_path:
            raise ValueError(f'{identifier}: image_path must be a nonempty string')
        candidates = (_check_candidates(row['candidate_labels'], f'{identifier}: candidate_labels')
                      if 'candidate_labels' in row else None)
        answer = answers[identifier]
        input_task = 'identification' if candidates is not None else 'yes-no'
        if input_task != answer['task'] or input_task != spec['task']:
            raise ValueError(f'{identifier}: input task does not match the released answer')
        if candidates != answer['candidates']:
            raise ValueError(f'{identifier}: candidate labels do not match the answer record')
        if candidates is not None and answer['target'] not in candidates:
            raise ValueError(f'{identifier}: target is not among input candidate_labels')
        if image_path.replace('\\', '/') != answer['image_path'].replace('\\', '/'):
            raise ValueError(f'{identifier}: image path does not match the answer record')
        _safe_image_path(root, image_path)
        rows.append({
            'id': identifier,
            'image_path': image_path.replace('\\', '/'),
            'target': answer['target'],
            'candidates': candidates,
            'task': input_task,
            'metadata': dict(answer['metadata']),
        })
    if len(rows) != spec['count']:
        raise ValueError(f"{spec['slug']}: expected {spec['count']} prompts, found {len(rows)}")
    return rows


def _validate_full_release_uncached(root: Path, manifest: dict) -> bool:
    formats = {
        alias: _release_format_rows(root, spec, manifest)
        for alias, spec in FORMATS.items()
    }

    for left, right in FORMAT_PAIRS:
        left_rows = formats[left]
        right_rows = formats[right]
        if [row['id'] for row in left_rows] != [row['id'] for row in right_rows]:
            raise ValueError(f'Hob-VL ID/order mismatch: {left}, {right}')
        for first, second in zip(left_rows, right_rows):
            if (first['image_path'], first['target'], first['candidates']) != (
                    second['image_path'], second['target'], second['candidates']):
                raise ValueError(f'{first["id"]}: paired format evidence or target mismatch')

    boolean = formats['HobVL_Boolean_Symbolic']
    if Counter(row['target'] for row in boolean) != Counter({'Yes': 3000, 'No': 3000}):
        raise ValueError('Hob-VL Boolean targets are not exactly 3,000 Yes and 3,000 No')
    if Counter(row['metadata'].get('track') for row in boolean) != Counter(
            {'synthetic': 4000, 'photo': 2000}):
        raise ValueError('Hob-VL Boolean track counts are not 4,000 synthetic and 2,000 photo')
    families = defaultdict(list)
    for row in boolean:
        key = (row['metadata'].get('scene_id'), row['metadata'].get('formula_family_id'))
        families[key].append(row)
    if len(families) != 3000:
        raise ValueError(f'Hob-VL expected 3,000 equivalent families, found {len(families)}')
    for members in families.values():
        if (len(members) != 2
                or {row['metadata'].get('variant') for row in members} != {'base', 'de_morgan'}):
            raise ValueError('Hob-VL equivalent family is not one base/de_morgan pair')
        if len({(row['image_path'], row['target']) for row in members}) != 1:
            raise ValueError('Hob-VL equivalent pair has mismatched image or target')

    all_rows = [row for rows in formats.values() for row in rows]
    question_ids = {row['id'] for row in all_rows}
    if len(question_ids) != EXPECTED_QUESTION_IDS or len(all_rows) != EXPECTED_PROMPT_ROWS:
        raise ValueError(
            f'Hob-VL expected {EXPECTED_QUESTION_IDS} IDs and {EXPECTED_PROMPT_ROWS} prompts, '
            f'found {len(question_ids)} IDs and {len(all_rows)} prompts'
        )
    image_paths = {row['image_path'] for row in all_rows}
    photos = {path for path in image_paths if path.startswith('images/photos/')}
    if len(image_paths) != EXPECTED_IMAGES or len(photos) != EXPECTED_PHOTOS:
        raise ValueError(
            f'Hob-VL expected {EXPECTED_IMAGES} images and {EXPECTED_PHOTOS} photos, '
            f'found {len(image_paths)} images and {len(photos)} photos'
        )

    from PIL import Image

    for relative in sorted(image_paths):
        path = _ensure_release_file(root, relative, manifest)
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:
            raise ValueError(f'Cannot decode Hob-VL image {relative}: {exc}') from exc
    return True


@lru_cache(maxsize=8)
def _validate_full_release_cached(root_str: str, size: int, mtime_ns: int) -> bool:
    manifest = _release_manifest_cached(root_str, size, mtime_ns)
    return _validate_full_release_uncached(Path(root_str), manifest)


def _validate_full_release(root: Path, manifest: dict) -> None:
    if not isinstance(manifest, dict):
        raise ValueError('Hob-VL full-release validation requires the release manifest')
    stat = (root / RELEASE_MANIFEST).stat()
    _validate_full_release_cached(str(root), stat.st_size, stat.st_mtime_ns)


def _normalize_sample_ids(value) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, (str, os.PathLike)):
        text = Path(value).expanduser()
        if text.is_file():
            parsed = json.loads(text.read_text(encoding='utf-8'))
            if isinstance(parsed, dict):
                parsed = parsed.get('sample_ids') or parsed.get('selected_ids')
            value = parsed
        else:
            raise ValueError(f'sample_ids file not found: {value}')
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError('sample_ids must be a nonempty list of strings')
    if any(not isinstance(item, str) or not item for item in value):
        raise ValueError('sample_ids must contain nonempty strings')
    if len(set(value)) != len(value):
        raise ValueError('sample_ids must not contain duplicates')
    return list(value)


def _validate_positive_int(value, name: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return value


def _normalize_aggregate_pairs(value) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise ValueError('aggregate_pairs must be a list of pair names')
    allowed = {name for name, _, _ in PAIRED_FORMAT_GROUPS}
    names = tuple(str(name) for name in value)
    if any(name not in allowed for name in names) or len(set(names)) != len(names):
        raise ValueError(f'aggregate_pairs must be unique values from {sorted(allowed)}')
    return names


def _normalize_aggregate_sample_ids(value) -> dict[str, list[str]]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(
            'aggregate_sample_ids must map dataset aliases to sample-id selections'
        )
    selections = {}
    for key, sample_ids in value.items():
        alias = SLUG_TO_ALIAS.get(str(key), str(key))
        if alias not in FORMATS:
            raise ValueError(f'Unsupported aggregate_sample_ids alias: {key}')
        if alias in selections:
            raise ValueError(f'Duplicate aggregate_sample_ids alias: {alias}')
        selections[alias] = _normalize_sample_ids(sample_ids)
    return selections


class HobVL(ImageBaseDataset):
    """Four independent Hob-VL task/format evaluation aliases."""

    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    DEFAULT_JUDGE_MODEL = None
    DEFAULT_N_RUNS = 1
    force_use_dataset_prompt = True

    @classmethod
    def supported_datasets(cls):
        return list(ALIASES)

    def __init__(
        self,
        dataset='HobVL_Boolean_Symbolic',
        skip_noimg=True,
        data_root=None,
        sample_ids=None,
        limit=None,
        prompt_policy=DEFAULT_PROMPT_POLICY,
        answer_format='plain',
        allow_partial=False,
        validate_files=True,
        max_image_edge=DEFAULT_MAX_IMAGE_EDGE,
        aggregate_pairs=None,
        aggregate_sample_ids=None,
    ):
        if dataset not in FORMATS:
            raise ValueError(f'Unsupported Hob-VL dataset: {dataset}')
        if prompt_policy not in PROMPT_POLICIES:
            raise ValueError(f'Unsupported prompt policy: {prompt_policy}')
        if answer_format not in ANSWER_FORMATS:
            raise ValueError('answer_format must be plain or plain-or-bold')
        self._root = _resolve_data_root(data_root)
        self._sample_ids = _normalize_sample_ids(sample_ids)
        self._limit = _validate_positive_int(limit, 'limit')
        self._prompt_policy = prompt_policy
        self._answer_format = answer_format
        self._allow_partial = bool(allow_partial)
        self._validate_files = bool(validate_files)
        if not self._allow_partial and not self._validate_files:
            raise ValueError(
                'validate_files=False is only supported with allow_partial=True'
            )
        self._max_image_edge = _validate_positive_int(max_image_edge, 'max_image_edge')
        self._aggregate_pairs = _normalize_aggregate_pairs(aggregate_pairs)
        self._aggregate_sample_ids = _normalize_aggregate_sample_ids(aggregate_sample_ids)
        super().__init__(dataset=dataset, skip_noimg=skip_noimg)

    def load_data(self, dataset):
        spec = FORMATS[dataset]
        self._format_spec = spec
        manifest = (
            _ensure_release_manifest(
                self._root,
                None if self._allow_partial else FROZEN_RELEASE_MANIFEST_SHA256,
            )
            if self._validate_files
            else None
        )
        if self._validate_files:
            if not self._allow_partial:
                _validate_full_release(self._root, manifest)
            inputs_path = _ensure_release_file(self._root, spec['inputs'], manifest)
            answers_path = _ensure_release_file(self._root, spec['answers'], manifest)
        else:
            inputs_path = self._root / spec['inputs']
            answers_path = self._root / spec['answers']
            if not inputs_path.is_file():
                raise FileNotFoundError(f'Hob-VL inputs are missing: {inputs_path}')
            if not answers_path.is_file():
                raise FileNotFoundError(f'Hob-VL answers are missing: {answers_path}')

        gold = _load_answer_map(answers_path)
        seen = set()
        rows = []
        for row in _read_jsonl(inputs_path):
            identifier = row['id']
            if identifier in seen:
                raise ValueError(f'Duplicate input id: {identifier}')
            seen.add(identifier)
            if identifier not in gold:
                raise ValueError(f'Missing answer for input id: {identifier}')
            if any(key in row for key in ('target', 'answer', 'audit')):
                raise ValueError(f'{identifier}: use model inputs without answers or audit fields')
            prompt = row.get('prompt')
            image_path = row.get('image_path')
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f'{identifier}: prompt must be a nonempty string')
            if not isinstance(image_path, str) or not image_path:
                raise ValueError(f'{identifier}: image_path must be a nonempty string')
            candidates = (_check_candidates(row['candidate_labels'], f'{identifier}: candidate_labels')
                          if 'candidate_labels' in row else None)
            answer = gold[identifier]
            input_task = 'identification' if candidates is not None else 'yes-no'
            if input_task != answer['task']:
                raise ValueError(
                    f'{identifier}: input task ({input_task}) does not match answer task '
                    f"({answer['task']})"
                )
            if input_task != spec['task']:
                raise ValueError(f'{dataset}: expected {spec["task"]} inputs, found {input_task}')
            target = answer['target']
            if candidates is not None and target not in candidates:
                raise ValueError(f'{identifier}: target is not among input candidate_labels')
            if image_path.replace('\\', '/') != answer['image_path'].replace('\\', '/'):
                raise ValueError(f'{identifier}: image_path does not match the answer record')
            image_full_path = _safe_image_path(self._root, image_path)
            if self._validate_files:
                _ensure_release_file(self._root, image_path.replace('\\', '/'), manifest)
            hashes = image_hashes(image_full_path, max_image_edge=self._max_image_edge)

            final_prompt = prepare_prompt(prompt, input_task, self._prompt_policy)
            metadata = dict(answer['metadata'])
            output = {
                'index': identifier,
                'prompt': final_prompt,
                'image_path': image_path.replace('\\', '/'),
                'target': target,
                'task': input_task,
                'format': spec['slug'],
                'candidates': json.dumps(list(candidates), ensure_ascii=False) if candidates else '',
                'prompt_sha256': sha256_bytes(final_prompt.encode('utf-8')),
                'original_image_sha256': hashes['original_sha256'],
                'prepared_image_sha256': hashes['prepared_sha256'],
                **metadata,
            }
            rows.append(output)

        if not self._allow_partial and len(rows) != spec['count']:
            raise ValueError(
                f'{dataset}: expected {spec["count"]} released rows, found {len(rows)}'
            )
        if not rows:
            raise ValueError('No input rows selected')

        if self._sample_ids is not None:
            by_id = {row['index']: row for row in rows}
            missing = [identifier for identifier in self._sample_ids if identifier not in by_id]
            if missing:
                raise ValueError(f'Unknown sample ids: {missing[:5]}')
            rows = [by_id[identifier] for identifier in self._sample_ids]
        if self._limit is not None:
            rows = rows[:self._limit]
        if not rows:
            raise ValueError('No input rows selected')
        return pd.DataFrame(rows)

    def dump_image(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        path = _safe_image_path(self._root, str(line['image_path']))
        if not path.is_file():
            raise FileNotFoundError(f'Hob-VL image is missing: {path}')
        return [str(path)]

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        identifier = str(line['index'])
        call_id = logical_call_id(self._format_spec['slug'], identifier)
        return [
            {'type': 'text', 'value': str(line['prompt']), 'call_id': call_id},
            {'type': 'image', 'value': self.dump_image(line)[0]},
        ]

    def get_default_judge_model(self, judge_kwargs=None):
        return None

    @staticmethod
    def _metadata_from_detail(detail: dict) -> dict:
        return {
            key: detail.get(key)
            for key in (
                'track', 'variant', 'cohort', 'target', 'scene_family',
                'scene_id', 'formula_family_id', 'semantic_function_id',
                'scene_target_family_id', 'image_index', 'split',
            )
        }

    @staticmethod
    def _decode_saved_mapping(value):
        if isinstance(value, dict):
            return value, True
        if not isinstance(value, str):
            return None, False
        text = value.strip()
        if not text.startswith('{'):
            return None, False
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError, ValueError):
            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, TypeError, ValueError, MemoryError, RecursionError):
                return None, False
        return parsed, True

    @staticmethod
    def _looks_like_saved_prediction_record(value: str) -> bool:
        opening = value.lstrip()[1:].lstrip()
        has_prediction = (
            opening.startswith("'prediction'") or opening.startswith('"prediction"')
        )
        has_extra_records = "'extra_records'" in value or '"extra_records"' in value
        return has_prediction and has_extra_records

    @staticmethod
    def _saved_evidence_is_null(value) -> bool:
        if value is None:
            return True
        if isinstance(value, str):
            return False
        try:
            return bool(pd.isna(value))
        except (TypeError, ValueError):
            return False

    @classmethod
    def _normalized_saved_evidence(cls, value):
        if cls._saved_evidence_is_null(value):
            return None
        item = getattr(value, 'item', None)
        if callable(item) and not isinstance(value, str):
            value = item()
        if isinstance(value, bool):
            return value
        if isinstance(value, float):
            if math.isnan(value):
                return None
            if value.is_integer():
                return int(value)
            return value
        if isinstance(value, int):
            return value
        return str(value)

    @classmethod
    def _saved_prediction_record(cls, value):
        if isinstance(value, dict):
            if 'prediction' not in value or 'extra_records' not in value:
                raise ValueError('saved structured prediction record is incomplete')
            return value
        if not isinstance(value, str):
            return None
        parsed, decoded = cls._decode_saved_mapping(value)
        if not decoded:
            if cls._looks_like_saved_prediction_record(value):
                raise ValueError('saved structured prediction record is malformed or truncated')
            return None
        if (isinstance(parsed, dict) and 'prediction' in parsed
                and 'extra_records' in parsed):
            return parsed
        if isinstance(parsed, dict) and 'extra_records' in parsed:
            raise ValueError('saved structured prediction record lacks prediction')
        return None

    @classmethod
    def _extra_records(cls, value) -> dict:
        if isinstance(value, dict):
            return value
        if cls._saved_evidence_is_null(value):
            return {}
        if isinstance(value, str) and not value.strip():
            return {}
        parsed, decoded = cls._decode_saved_mapping(value)
        if not decoded or not isinstance(parsed, dict):
            raise ValueError('saved prediction extra_records are malformed or truncated')
        return parsed

    def _score_prediction_frame(self, frame):
        if frame is None:
            frame = pd.DataFrame()
        elif not isinstance(frame, pd.DataFrame):
            frame = pd.DataFrame(frame)
        if 'index' in frame:
            frame = frame.copy()
            frame['index'] = [str(value) for value in frame['index']]
            duplicates = frame['index'][frame['index'].duplicated()].tolist()
            if duplicates:
                raise ValueError(f'Duplicate prediction indices: {duplicates[:5]}')
            prediction_rows = {row['index']: row for _, row in frame.iterrows()}
        else:
            prediction_rows = {}

        planned_ids = {str(value) for value in self.data['index']}
        unexpected_ids = sorted(set(prediction_rows) - planned_ids)
        if unexpected_ids:
            raise ValueError(f'Unexpected prediction indices: {unexpected_ids[:5]}')

        planned = []
        details = []
        for _, expected in self.data.iterrows():
            identifier = str(expected['index'])
            metadata = {}
            for key in (
                'track', 'variant', 'cohort', 'target', 'scene_family',
                'scene_id', 'formula_family_id', 'semantic_function_id',
                'scene_target_family_id', 'image_index', 'split',
            ):
                value = expected.get(key)
                metadata[key] = None if pd.isna(value) else value
            candidate_text = expected.get('candidates')
            candidates = (
                json.loads(candidate_text)
                if isinstance(candidate_text, str) and candidate_text.strip()
                else None
            )
            image_path = self.dump_image(expected)[0]
            hashes = image_hashes(image_path, max_image_edge=self._max_image_edge)
            prompt_sha256 = str(expected['prompt_sha256'])
            original_image_sha256 = str(expected['original_image_sha256'])
            prepared_image_sha256 = str(expected['prepared_image_sha256'])
            target = str(expected['target'])
            planned.append({
                'id': identifier,
                'target': target,
                'metadata': metadata,
                'status': 'error',
                'prediction': None,
                'correct': False,
            })
            row = prediction_rows.get(identifier)
            response = ''
            extra = {}
            error = None
            complete = False
            finish_reason = None
            saved_prompt_sha256 = None
            saved_original_image_sha256 = None
            saved_prepared_image_sha256 = None
            if row is not None:
                if ('target' not in row
                        or self._saved_evidence_is_null(row.get('target'))):
                    raise ValueError(f'{identifier}: prediction lacks saved target')
                if (self._normalized_saved_evidence(row.get('target'))
                        != self._normalized_saved_evidence(target)):
                    raise ValueError(
                        f'{identifier}: prediction target does not match loaded data'
                    )
                for field in METADATA_FIELDS:
                    if field not in row:
                        raise ValueError(
                            f'{identifier}: prediction lacks metadata field {field}'
                        )
                    if (self._normalized_saved_evidence(row.get(field))
                            != self._normalized_saved_evidence(metadata.get(field))):
                        raise ValueError(
                            f'{identifier}: prediction {field} does not match loaded data'
                        )
                for field, expected_value in (
                    ('prompt', str(expected['prompt'])),
                    ('prompt_sha256', prompt_sha256),
                    ('image_path', str(expected['image_path'])),
                ):
                    if field in row and not pd.isna(row[field]) and str(row[field]) != expected_value:
                        raise ValueError(f'{identifier}: prediction {field} does not match loaded data')
                raw = row.get('prediction')
                row_extra = row.get('extra_records')
                has_row_extra = (
                    'extra_records' in row
                    and not self._saved_evidence_is_null(row_extra)
                    and not (isinstance(row_extra, str) and not row_extra.strip())
                )
                try:
                    embedded = (
                        self._saved_prediction_record(raw)
                        if isinstance(raw, dict) or not has_row_extra else None
                    )
                except ValueError as exc:
                    raise ValueError(f'{identifier}: {exc}') from exc
                if embedded is not None:
                    try:
                        extra = self._extra_records(embedded.get('extra_records'))
                    except ValueError as exc:
                        raise ValueError(f'{identifier}: {exc}') from exc
                    raw = embedded.get('prediction')
                else:
                    try:
                        extra = self._extra_records(row_extra)
                    except ValueError as exc:
                        raise ValueError(f'{identifier}: {exc}') from exc
                evidence = (
                    ('prompt_sha256', extra.get('prompt_sha256'),
                     prompt_sha256, 'loaded prompt'),
                    ('original_image_sha256', extra.get('original_image_sha256'),
                     original_image_sha256, 'loaded original image'),
                    ('prepared_image_sha256', extra.get('prepared_image_sha256'),
                     prepared_image_sha256, 'loaded prepared image'),
                )
                for field, saved_value, loaded_value, label in evidence:
                    if not isinstance(saved_value, str) or len(saved_value) != 64:
                        raise ValueError(
                            f'{identifier}: prediction lacks inference-time {field}'
                        )
                    if saved_value != loaded_value:
                        raise ValueError(
                            f'{identifier}: prediction {field} does not match the {label}'
                        )
                if extra['original_image_sha256'] != hashes['original_sha256']:
                    raise ValueError(f'{identifier}: original image changed since inference')
                if extra['prepared_image_sha256'] != hashes['prepared_sha256']:
                    raise ValueError(f'{identifier}: prepared image changed since inference')
                saved_prompt_sha256 = extra['prompt_sha256']
                saved_original_image_sha256 = extra['original_image_sha256']
                saved_prepared_image_sha256 = extra['prepared_image_sha256']
                if raw is None or (not isinstance(raw, (list, dict)) and pd.isna(raw)):
                    raw = ''
                response = raw if isinstance(raw, str) else str(raw)
                error = extra.get('error')
                finish_reason = extra.get('finish_reason')
                truncated = finish_reason == 'length'
                failed = extra.get('status') == 'error' or bool(error) or truncated
                complete_value = extra.get('complete')
                if failed:
                    status = 'error'
                    error = error or ('truncated_output' if truncated else
                                      response or 'request_failed')
                    parsed = None
                    complete = False
                elif not isinstance(complete_value, bool):
                    status = 'error'
                    error = 'missing_completion_evidence'
                    parsed = None
                    complete = False
                elif complete_value is False:
                    status = 'invalid'
                    parsed = None
                    complete = False
                else:
                    complete = True
                    parsed = parse_prediction(
                        response, candidates, answer_format=self._answer_format
                    )
                    status = 'ok' if parsed is not None else 'invalid'
            else:
                status = 'error'
                error = 'missing_prediction'
                parsed = None
            correct = parsed is not None and parsed == target
            planned[-1].update({
                'status': status,
                'prediction': parsed,
                'correct': correct,
            })
            details.append({
                'index': identifier,
                'sample_id': f'{self._format_spec["slug"]}:{identifier}',
                'format': self._format_spec['slug'],
                'prediction': parsed,
                'response': response,
                'target': target,
                'correct': bool(correct),
                'score': 1.0 if correct else 0.0,
                'status': status,
                'complete': bool(complete),
                'finish_reason': finish_reason,
                'error': error,
                'call_id': extra.get('call_id'),
                'http_status': extra.get('http_status'),
                'error_type': extra.get('error_type'),
                'attempt_count': extra.get('attempt_count'),
                'attempt_history': extra.get('attempt_history') or [],
                'prompt_sha256': saved_prompt_sha256,
                'image_path': str(expected['image_path']),
                'original_image_sha256': saved_original_image_sha256,
                'prepared_image_sha256': saved_prepared_image_sha256,
                **metadata,
            })

        return planned, details, frame

    def _sibling_for_prediction(self, alias: str, prediction_path: Path):
        frame = load(str(prediction_path))
        if frame is None:
            frame = pd.DataFrame()
        elif not isinstance(frame, pd.DataFrame):
            frame = pd.DataFrame(frame)
        if 'index' not in frame or frame.empty:
            raise RuntimeError(f'Paired prediction artifact has no rows: {prediction_path}')
        saved_ids = [str(value) for value in frame['index']]
        if len(set(saved_ids)) != len(saved_ids):
            raise ValueError(f'Duplicate prediction indices in {prediction_path}')
        dataset = type(self)(
            dataset=alias,
            data_root=self._root,
            sample_ids=self._aggregate_sample_ids.get(alias),
            prompt_policy=self._prompt_policy,
            answer_format=self._answer_format,
            allow_partial=self._allow_partial,
            validate_files=self._validate_files,
            max_image_edge=self._max_image_edge,
        )
        return dataset, frame

    def _paired_summaries(self, eval_file: str, planned: list[dict]) -> dict:
        eval_path = Path(eval_file)
        suffix = eval_path.suffix
        current_suffix = f'_{self.dataset_name}{suffix}'
        if not eval_path.name.endswith(current_suffix):
            raise RuntimeError(
                f'Cannot derive sibling prediction path from native eval file {eval_path.name}'
            )
        prefix = eval_path.name[:-len(current_suffix)]
        summaries = {}
        for name, left_alias, right_alias in PAIRED_FORMAT_GROUPS:
            if name not in self._aggregate_pairs:
                continue
            rows = {}
            for alias in (left_alias, right_alias):
                if alias == self.dataset_name:
                    rows[alias] = planned
                    continue
                prediction_path = eval_path.with_name(f'{prefix}_{alias}{suffix}')
                if not prediction_path.is_file():
                    raise RuntimeError(
                        f'Paired prediction artifact is missing for {alias}: {prediction_path}'
                    )
                sibling, frame = self._sibling_for_prediction(alias, prediction_path)
                sibling_planned, _, _ = sibling._score_prediction_frame(frame)
                rows[alias] = sibling_planned
            pending = {
                alias: [str(row['id']) for row in condition_rows
                        if row.get('status') not in ('ok', 'invalid')]
                for alias, condition_rows in rows.items()
            }
            pending = {alias: ids for alias, ids in pending.items() if ids}
            if pending:
                detail = '; '.join(
                    f"{alias}: {len(ids)} pending ({', '.join(ids[:3])})"
                    for alias, ids in sorted(pending.items())
                )
                raise RuntimeError(
                    f'Paired aggregation requires settled rows in every condition: {detail}'
                )
            summaries[name] = paired_metrics(rows[left_alias], rows[right_alias])
        missing = set(self._aggregate_pairs) - set(summaries)
        if missing:
            raise RuntimeError(f'Native paired aggregation did not run for {sorted(missing)}')
        return summaries

    def evaluate(self, eval_file, **judge_kwargs):
        del judge_kwargs
        eval_file = str(eval_file)
        frame = load(eval_file)
        planned, details, frame = self._score_prediction_frame(frame)

        detail_frame = pd.DataFrame(details)
        detail_file = get_intermediate_file_path(eval_file, '_results')
        dump(detail_frame, detail_file)

        summary = summarize_hob_vl(planned, self._format_spec['task'],
                                   answer_format=self._answer_format)
        summary['format'] = self._format_spec['slug']
        summary['planned_rows'] = len(planned)
        planned_ids = {row['id'] for row in planned}
        summary['saved_rows'] = sum(
            1 for identifier in (str(value) for value in frame.get('index', []))
            if identifier in planned_ids
        )
        summary['settled_rows'] = sum(row['status'] in ('ok', 'invalid') for row in planned)
        summary['pending_rows'] = sum(row['status'] == 'error' for row in planned)
        summary['remaining_rows'] = summary['planned_rows'] - summary['saved_rows']
        summary['complete'] = bool(
            summary['settled_rows'] == summary['planned_rows']
            and summary['pending_rows'] == 0
            and summary['remaining_rows'] == 0
            and summary['overall']['errors'] == 0
        )
        summary['note'] = (
            'Latest state per planned ID; invalid responses remain in the denominator and '
            'count as incorrect. Equivalent pairs are descriptive, not independent trials.'
        )
        paired_error = None
        if self._aggregate_pairs:
            try:
                summary['paired'] = self._paired_summaries(eval_file, planned)
            except RuntimeError as exc:
                paired_error = str(exc)
                summary['complete'] = False
                summary['paired_status'] = 'withheld'
                summary['paired_error'] = paired_error
        summary['status'] = 'complete' if summary['complete'] else 'incomplete'
        metrics_file = get_intermediate_file_path(eval_file, '_metrics', target_format='json')
        dump(summary, metrics_file)
        if not summary['complete']:
            paired_detail = f', paired={paired_error}' if paired_error else ''
            raise RuntimeError(
                f"{self._format_spec['slug']} evaluation is incomplete: "
                f"planned={summary['planned_rows']}, saved={summary['saved_rows']}, "
                f"settled={summary['settled_rows']}, pending={summary['pending_rows']}, "
                f"remaining={summary['remaining_rows']}, "
                f"errors={summary['overall']['errors']}{paired_detail}"
            )
        return summary

    @classmethod
    def report_primary_metric(cls, metrics):
        if not isinstance(metrics, dict):
            return {}
        overall = metrics.get('overall')
        if isinstance(overall, dict):
            total = overall.get('total')
            errors = overall.get('errors')
        else:
            total = metrics.get('overall|total', metrics.get('overall.total'))
            errors = metrics.get('overall|errors', metrics.get('overall.errors'))
        planned = metrics.get('planned_rows')
        settled = metrics.get('settled_rows')
        pending = metrics.get('pending_rows')
        remaining = metrics.get('remaining_rows')
        if (
            type(planned) is not int or planned <= 0
            or type(total) is not int or total != planned
            or type(errors) is not int or errors != 0
            or type(settled) is not int or settled != planned
            or type(pending) is not int or pending != 0
            or type(remaining) is not int or remaining != 0
            or metrics.get('complete') is False
        ):
            return {}
        if isinstance(overall, dict):
            value = overall.get('accuracy')
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return {'Accuracy': value}
        for key in ('overall|accuracy', 'overall.accuracy', 'accuracy'):
            value = metrics.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return {'Accuracy': value}
        return {}
