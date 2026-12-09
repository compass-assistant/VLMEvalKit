"""Answer extraction copied from the pinned ReGap-Bench evaluation.py.

The counting extractor applies the documented source erratum: the last numeric
<answer> tag wins, matching the list and choice extractors.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Callable


MODEL_OUTPUT_KEYS = (
    'raw_model_output',
    'model_output',
    'output',
    'model_answer',
    'answer',
    'response',
)
MULTIPLE_CHOICE_TASKS = ('transformation_prediction', )
INTEGER_COUNT_TASKS = ('shape_counting', )
VALID_TASKS = (
    'shape_counting',
    'angle_ranking',
    'size_ranking',
    'clock_ranking',
    'transformation_prediction',
)


def logical_call_id(sample_id: str) -> str:
    return f'{sample_id}/evaluation-round-0/subcall-prediction-0'


def coerce_output_text(output: Any) -> str | None:
    if isinstance(output, dict):
        for key in MODEL_OUTPUT_KEYS:
            if isinstance(output.get(key), str):
                return output[key]
        return None
    if not isinstance(output, str):
        return None
    try:
        data = json.loads(output)
    except Exception:
        return output
    if isinstance(data, dict):
        return coerce_output_text(data) or output
    return output


def answer_tag_contents(text: str) -> list[str]:
    return re.findall(r'<answer>\s*([^<>]*?)\s*</answer>', text, re.DOTALL | re.IGNORECASE)


def clean_candidate(candidate: str) -> str:
    candidate = re.sub(r'\x60{3}(?:json|python)?\s*|\s*\x60{3}', '', candidate)
    return candidate.strip()


def extract_list_from_output(output: Any) -> list[int] | None:
    text = coerce_output_text(output)
    if not text:
        return None

    candidates = list(reversed(answer_tag_contents(text)))
    candidates.extend(reversed(re.findall(r'\[\s*[^\]]*?\s*\]', text, re.DOTALL)))

    for candidate in candidates:
        candidate = clean_candidate(candidate)
        for parser in (ast.literal_eval, json.loads):
            try:
                to_parse = candidate
                if not to_parse.startswith('[') and (',' in to_parse or to_parse.isdigit()):
                    to_parse = f'[{to_parse}]'
                parsed = parser(to_parse)
            except Exception:
                continue
            if isinstance(parsed, list):
                try:
                    return [int(item) for item in parsed]
                except (TypeError, ValueError):
                    return None

        numbers = re.findall(r'-?\d+', candidate)
        if numbers:
            return [int(number) for number in numbers]

    return None


def extract_count_from_output(output: Any) -> int:
    text = coerce_output_text(output)
    if not text:
        return -1

    matches = re.findall(r'<answer>\s*(\d+)\s*</answer>', text, re.IGNORECASE)
    if matches:
        return int(matches[-1])
    return -1


def normalize_choice_label(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip().upper()
    match = re.fullmatch(r'\(?\s*([A-D])\s*\)?\.?', text)
    if match:
        return match.group(1)
    return None


def _choice_from_candidate(candidate: str, *, allow_bare_letter: bool) -> str | None:
    candidate = clean_candidate(candidate).strip().upper()
    if allow_bare_letter:
        normalized = normalize_choice_label(candidate)
        if normalized:
            return normalized

    patterns = (
        r'\b(?:FINAL\s+ANSWER|ANSWER|OPTION|CHOICE)\s*(?:IS|:|=|-)?\s*\(?([A-D])\)?\b',
        r'\b(?:I\s+CHOOSE|I\s+SELECT|SELECTED|SELECT)\s*\(?([A-D])\)?\b',
    )
    matches = []
    for pattern in patterns:
        matches.extend(re.findall(pattern, candidate, re.IGNORECASE))
    if matches:
        return matches[-1].upper()
    return None


def extract_choice_from_output(output: Any) -> str | None:
    text = coerce_output_text(output)
    if not text:
        return None

    for candidate in reversed(answer_tag_contents(text)):
        choice = _choice_from_candidate(candidate, allow_bare_letter=True)
        if choice:
            return choice
    return _choice_from_candidate(text, allow_bare_letter=False)


def select_answer_extractor(task: str) -> Callable[[Any], Any]:
    if task not in VALID_TASKS:
        raise ValueError(f"Unknown task '{task}'. Expected one of: {', '.join(VALID_TASKS)}")
    if task in INTEGER_COUNT_TASKS:
        return extract_count_from_output
    if task in MULTIPLE_CHOICE_TASKS:
        return extract_choice_from_output
    return extract_list_from_output
