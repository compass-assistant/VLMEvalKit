"""Hob-VL prompt, image-preparation, and strict scoring helpers.

The executable benchmark sources pin whole-response parsing: a prediction is
only valid when the complete model response is one canonical answer, possibly
with surrounding whitespace and at most one terminal period or exclamation
mark.  Invalid and failed rows remain in the denominator and count as
incorrect.
"""

from __future__ import annotations

import hashlib
import io
import re
import warnings
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

BOOLEAN_OUTPUT_INSTRUCTION = (
    'Respond with exactly one word: Yes or No. '
    'Do not include explanations, Markdown, punctuation, or any other text.'
)
IDENTIFICATION_OUTPUT_INSTRUCTION = (
    'Respond with exactly one candidate label. '
    'Do not include explanations, Markdown, punctuation, or any other text.'
)
DEFAULT_PROMPT_POLICY = 'boolean-one-word-v1'
ANSWER_ONLY_PROMPT_POLICY = 'answer-only-v1'
ORIGINAL_PROMPT_POLICY = 'original'
PROMPT_POLICIES = (DEFAULT_PROMPT_POLICY, ANSWER_ONLY_PROMPT_POLICY, ORIGINAL_PROMPT_POLICY)

PARSER_VERSION = 'yes-no-full-response-v1'
LABEL_PARSER_VERSION = 'candidate-label-full-response-v1'
BOLD_PARSER_FOR_TASK = {
    'yes-no': 'yes-no-full-response-bold-v1',
    'identification': 'candidate-label-full-response-bold-v1',
}
ANSWER_FORMATS = ('plain', 'plain-or-bold')
MAX_IMAGE_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_IMAGE_EDGE = 2048


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def logical_call_id(
    format_slug: str,
    sample_id: str,
    evaluation_round: int = 0,
    subcall: int = 0,
) -> str:
    """Stable identity for one logical prediction request and all its retries."""
    return f'hob-vl:{format_slug}:{sample_id}:{evaluation_round}:{subcall}'


def prompt_suffix(task: str, policy: str = DEFAULT_PROMPT_POLICY) -> str | None:
    """Return the exact released suffix for a task and prompt policy."""
    if policy not in PROMPT_POLICIES:
        raise ValueError(f'Unsupported prompt policy: {policy}')
    if policy == ORIGINAL_PROMPT_POLICY:
        return None
    if task == 'yes-no':
        return '\n\n' + BOOLEAN_OUTPUT_INSTRUCTION
    if task == 'identification' and policy == ANSWER_ONLY_PROMPT_POLICY:
        return '\n\n' + IDENTIFICATION_OUTPUT_INSTRUCTION
    return None


def prepare_prompt(prompt: str, task: str, policy: str = DEFAULT_PROMPT_POLICY) -> str:
    suffix = prompt_suffix(task, policy)
    return prompt if suffix is None else prompt + suffix


def parser_for_task(task: str, answer_format: str = 'plain') -> str:
    if answer_format not in ANSWER_FORMATS:
        raise ValueError('answer_format must be plain or plain-or-bold')
    if task == 'yes-no':
        return PARSER_VERSION if answer_format == 'plain' else BOLD_PARSER_FOR_TASK[task]
    if task == 'identification':
        return LABEL_PARSER_VERSION if answer_format == 'plain' else BOLD_PARSER_FOR_TASK[task]
    raise ValueError(f'Unsupported task: {task}')


def _parse_token(text, alternatives: str, answer_format: str) -> str | None:
    if answer_format not in ANSWER_FORMATS:
        raise ValueError('answer_format must be plain or plain-or-bold')
    if not isinstance(text, str):
        return None
    match = re.fullmatch(rf'\s*({alternatives})[.!]?\s*', text, re.IGNORECASE)
    if match:
        return match[1]
    if answer_format == 'plain-or-bold':
        match = re.fullmatch(
            rf'\s*(?P<wrap>\*\*|__)(?P<answer>{alternatives})(?P<inside>[.!]?)'
            rf'(?P=wrap)(?P<outside>[.!]?)\s*',
            text,
            re.IGNORECASE,
        )
        if match and not (match['inside'] and match['outside']):
            return match['answer']
    return None


def parse_answer(text: str, *, answer_format: str = 'plain') -> str | None:
    """Accept only Yes/No; never search prose for a label."""
    answer = _parse_token(text, 'yes|no', answer_format)
    return answer.capitalize() if answer else None


def parse_label(text: str, candidates, *, answer_format: str = 'plain') -> str | None:
    """Accept exactly one complete candidate label, matching longest first."""
    if not isinstance(text, str) or not candidates:
        return None
    lookup = {str(label).upper(): str(label) for label in candidates}
    alternatives = '|'.join(sorted(map(re.escape, lookup), key=len, reverse=True))
    answer = _parse_token(text, alternatives, answer_format)
    return lookup[answer.upper()] if answer else None


def parse_prediction(text: str, candidates=None, *, answer_format: str = 'plain') -> str | None:
    if candidates:
        return parse_label(text, candidates, answer_format=answer_format)
    return parse_answer(text, answer_format=answer_format)


def prepare_hob_vl_image(path: str | Path, *, max_image_edge: int = DEFAULT_MAX_IMAGE_EDGE):
    """Reproduce the released image-preparation contract byte for byte.

    Original bytes are transmitted when the longest edge is at most
    ``max_image_edge``, the file is at most 4 MiB, and no EXIF orientation
    change is needed.  Otherwise the image is EXIF-transposed, transparency is
    flattened on white, fitted with LANCZOS, and encoded as lossless RGB PNG,
    shrinking by 0.8 until the 4 MiB inline cap is met.
    """
    from PIL import Image, ImageOps, UnidentifiedImageError

    if type(max_image_edge) is not int or max_image_edge < 1:
        raise ValueError('max_image_edge must be a positive integer')
    path = Path(path)
    original = path.read_bytes()
    mime_types = {'PNG': 'image/png', 'JPEG': 'image/jpeg', 'WEBP': 'image/webp'}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(original)) as check:
                check.verify()
            with Image.open(io.BytesIO(original)) as opened:
                source_format = opened.format
                if source_format not in mime_types:
                    raise ValueError(f'Unsupported image type: {source_format}')
                if getattr(opened, 'n_frames', 1) != 1:
                    raise ValueError('Animated/multi-frame images are not supported')
                opened.load()
                im = ImageOps.exif_transpose(opened)
                needs_orientation = im.size != opened.size or opened.getexif().get(274, 1) != 1
                prepared = original
                mime_type = mime_types[source_format]
                if (max(im.size) > max_image_edge
                        or len(original) > MAX_IMAGE_BYTES
                        or needs_orientation):
                    rgba = im.convert('RGBA')
                    im = Image.new('RGB', rgba.size, 'white')
                    im.paste(rgba, mask=rgba.getchannel('A'))
                    im.thumbnail((max_image_edge, max_image_edge), Image.Resampling.LANCZOS)
                    while True:
                        buffer = io.BytesIO()
                        im.save(buffer, format='PNG')
                        prepared = buffer.getvalue()
                        if len(prepared) <= MAX_IMAGE_BYTES:
                            break
                        im = im.resize(
                            (max(1, int(im.width * .8)), max(1, int(im.height * .8))),
                            Image.Resampling.LANCZOS,
                        )
                    mime_type = 'image/png'
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError(f'Cannot decode image {path}: {exc}') from exc
    return prepared, mime_type


@lru_cache(maxsize=2048)
def _cached_prepared_image(path: str, size: int, mtime_ns: int, max_image_edge: int):
    del size, mtime_ns
    return prepare_hob_vl_image(path, max_image_edge=max_image_edge)


def cached_prepared_image(path: str | Path, *, max_image_edge: int = DEFAULT_MAX_IMAGE_EDGE):
    path = Path(path)
    stat = path.stat()
    return _cached_prepared_image(str(path.resolve()), stat.st_size, stat.st_mtime_ns, max_image_edge)


@lru_cache(maxsize=4096)
def _cached_image_hashes(path: str, size: int, mtime_ns: int, max_image_edge: int) -> dict:
    del size, mtime_ns
    original = Path(path).read_bytes()
    prepared, mime_type = cached_prepared_image(path, max_image_edge=max_image_edge)
    return {
        'original_sha256': sha256_bytes(original),
        'prepared_sha256': sha256_bytes(prepared),
        'original_bytes': len(original),
        'prepared_bytes': len(prepared),
        'mime_type': mime_type,
        'transformed': prepared != original,
    }


def image_hashes(path: str | Path, *, max_image_edge: int = DEFAULT_MAX_IMAGE_EDGE) -> dict:
    """Return original and prepared SHA-256 digests plus transport metadata."""
    path = Path(path)
    stat = path.stat()
    return dict(_cached_image_hashes(
        str(path.resolve()), stat.st_size, stat.st_mtime_ns, max_image_edge
    ))


def metrics(rows: list[dict]) -> dict:
    total = len(rows)
    correct = sum(row['correct'] is True for row in rows)
    invalid = sum(row['status'] == 'invalid' for row in rows)
    errors = sum(row['status'] == 'error' for row in rows)
    return {
        'total': total,
        'correct': correct,
        'accuracy': correct / total if total else None,
        'invalid': invalid,
        'errors': errors,
        'valid': total - invalid - errors,
    }


def _pair_metrics(families: dict) -> dict:
    pairs = [
        group for group in families.values()
        if len(group) == 2
        and {row['metadata'].get('variant') for row in group} == {'base', 'de_morgan'}
    ]
    both_valid = sum(all(row['status'] == 'ok' for row in pair) for pair in pairs)
    agreement = sum(
        all(row['status'] == 'ok' for row in pair)
        and pair[0]['prediction'] == pair[1]['prediction']
        for pair in pairs
    )
    both_correct = sum(all(row['correct'] for row in pair) for pair in pairs)
    complete = len(pairs)
    conflicts = both_valid - agreement
    return {
        'complete_pairs': complete,
        'both_valid': both_valid,
        'agree': agreement,
        'agreement': agreement / complete if complete else None,
        'both_correct': both_correct,
        'both_correct_accuracy': both_correct / complete if complete else None,
        'excluded_incomplete_or_nonpair_families': len(families) - complete,
        'denominator': 'complete base/de_morgan pairs; invalid/error answers never agree',
        'valid_pair_coverage': both_valid / complete if complete else None,
        'valid_pair_conflicts': conflicts,
        'valid_pair_conflict_rate': conflicts / both_valid if both_valid else None,
    }


def summarize_hob_vl(rows: list[dict], task: str, *, answer_format: str = 'plain') -> dict:
    """Mirror the released summary keys and add the guarded conflict rate."""
    result = {'overall': metrics(rows)}
    for field in ('track', 'variant', 'cohort', 'target', 'scene_family'):
        groups = defaultdict(list)
        for row in rows:
            metadata = row.get('metadata') or {}
            value = row['target'] if field == 'target' else metadata.get(field)
            groups[str(value) if value is not None else 'unknown'].append(row)
        result[f'by_{field}'] = {name: metrics(group) for name, group in sorted(groups.items())}
    families = defaultdict(list)
    for row in rows:
        metadata = row.get('metadata') or {}
        family = metadata.get('formula_family_id')
        if family:
            families[family].append(row)
    result['equivalent_pairs'] = _pair_metrics(families)
    result['parser'] = parser_for_task(task, answer_format)
    return result


def paired_metrics(symbolic: list[dict], natural_language: list[dict]) -> dict:
    """Matched-ID summary used for the two symbolic/NL format pairs."""
    symbolic_map = {row['id']: row for row in symbolic}
    natural_map = {row['id']: row for row in natural_language}
    common = sorted(symbolic_map.keys() & natural_map.keys())
    counts = {key: 0 for key in ('both_correct', 'symbolic_only',
                                 'natural_language_only', 'neither')}
    discordant = {'symbolic_only': [], 'natural_language_only': []}
    for identifier in common:
        s = symbolic_map[identifier]['correct'] is True
        n = natural_map[identifier]['correct'] is True
        key = ('both_correct' if s and n else 'symbolic_only' if s
               else 'natural_language_only' if n else 'neither')
        counts[key] += 1
        if key in discordant:
            discordant[key].append(identifier)
    total = len(common)
    result = {
        'paired_rows': total,
        'counts': counts,
        'rates': {key: value / total if total else None for key, value in counts.items()},
        'paired_accuracy': {
            'symbolic': ((counts['both_correct'] + counts['symbolic_only']) / total
                         if total else None),
            'natural_language': ((counts['both_correct'] + counts['natural_language_only']) / total
                                 if total else None),
        },
        'unpaired': {
            'symbolic_only_ids': len(symbolic_map.keys() - natural_map.keys()),
            'natural_language_only_ids': len(natural_map.keys() - symbolic_map.keys()),
        },
        'discordant_ids': discordant,
    }
    result.update(counts)
    return result
