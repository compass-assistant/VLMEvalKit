"""Pinned SpaceCast-Bench protocol and deterministic scorer.

The prompt, image preprocessing, response parsing, category mapping and report
shape are adapted from the official SpaceCast-Bench evaluator at commit
c617894f94d0aac0612428cdb17e40cf42a8d4df.  This module is judge-free.
"""

import hashlib
import io
import json
import re
from collections import Counter, defaultdict


PROTOCOL = "spacecast-v1"
MODES = ("cot", "direct")

SYSTEM_PROMPT = (
    "You are a careful vision-language assistant solving multiple-choice "
    "spatial reasoning questions about an image."
)

PROMPT_SUFFIX = (
    "Work through your reasoning briefly, then give your final choice as the LAST line.\n"
    "Keep your reasoning as short as possible (a few sentences at most) so the final Answer line is not truncated.\n"
    "Return this format:\n"
    "Reasoning: <brief reasoning>\n"
    "Answer: <single letter>"
)

MULTI_SELECT_PROMPT_SUFFIX = (
    "Work through your reasoning briefly, then give your final choice as the LAST line.\n"
    "If more than one option is correct, list all letters comma-separated.\n"
    "Keep your reasoning as short as possible (a few sentences at most) so the final Answer line is not truncated.\n"
    "Return this format:\n"
    "Reasoning: <brief reasoning>\n"
    "Answer: <letter(s)>"
)

DIRECT_PROMPT_SUFFIX = "Answer with a single letter only (A, B, C, or D). Do not explain."

DIRECT_MULTI_SELECT_PROMPT_SUFFIX = (
    "Answer with the correct letter(s) only, comma-separated if more than one. Do not explain."
)

MODE_RULES = {
    "cot": {
        "suffix": PROMPT_SUFFIX,
        "multi_select_suffix": MULTI_SELECT_PROMPT_SUFFIX,
        "include_reasoning": True,
        "retry_unparsed": False,
        "qwen35_enable_thinking": True,
    },
    "direct": {
        "suffix": DIRECT_PROMPT_SUFFIX,
        "multi_select_suffix": DIRECT_MULTI_SELECT_PROMPT_SUFFIX,
        "include_reasoning": False,
        "retry_unparsed": True,
        "qwen35_enable_thinking": False,
    },
}

IMAGE_MAX_PX = 1280
IMAGE_JPEG_QUALITY = 90

LEVELS = {
    "direction_agent": "L1",
    "direction_object_centric": "L1",
    "direction_allocentric": "L1",
    "distance": "L1",
    "occlusion": "L1",
    "attachment_chain": "L1",
    "object_move_agent": "L2",
    "object_move_object_centric": "L2",
    "object_move_allocentric": "L2",
    "object_move_distance": "L2",
    "object_move_occlusion": "L2",
    "object_remove": "L2",
    "object_rotate_object_centric": "L2",
    "coordinate_rotation_agent": "L3",
    "coordinate_rotation_allocentric": "L3",
    "coordinate_rotation_object_centric": "L3",
}

TYPE_NAMES = {
    "direction_agent": "Camera Direction",
    "direction_object_centric": "Object Direction",
    "direction_allocentric": "World Direction",
    "distance": "Distance",
    "occlusion": "Occlusion",
    "attachment_chain": "Attachment",
    "object_move_agent": "Move Camera Direction",
    "object_move_object_centric": "Move Object Direction",
    "object_rotate_object_centric": "Rotate Object Direction",
    "object_move_allocentric": "Move World Direction",
    "object_move_distance": "Move Distance",
    "object_move_occlusion": "Move Occlusion",
    "object_remove": "Remove Occlusion",
    "coordinate_rotation_agent": "Rotate Camera Direction",
    "coordinate_rotation_object_centric": "Rotate Object Direction",
    "coordinate_rotation_allocentric": "Rotate World Direction",
}

RELEASE_QUESTIONS = 3862
RELEASE_SCENES = 182
RELEASE_CATEGORY_COUNTS = {
    "L1 / Attachment": 97,
    "L1 / Camera Direction": 264,
    "L1 / Distance": 272,
    "L1 / Object Direction": 251,
    "L1 / Occlusion": 221,
    "L1 / World Direction": 263,
    "L2 / Move Camera Direction": 293,
    "L2 / Move Distance": 285,
    "L2 / Move Object Direction": 256,
    "L2 / Move Occlusion": 139,
    "L2 / Move World Direction": 264,
    "L2 / Remove Occlusion": 216,
    "L2 / Rotate Object Direction": 256,
    "L3 / Rotate Camera Direction": 263,
    "L3 / Rotate Object Direction": 256,
    "L3 / Rotate World Direction": 266,
}


def check_mode(mode):
    if mode not in MODE_RULES:
        raise ValueError(f"Unknown evaluation mode {mode!r}; expected one of {', '.join(MODES)}")
    return mode


def build_prompt(row, mode):
    rules = MODE_RULES[check_mode(mode)]
    parts = [str(row.get("question") or "").strip(), ""]
    for idx, option in enumerate(row.get("options") or []):
        parts.append(f"{chr(65 + idx)}) {option}")
    parts.extend(["", rules["multi_select_suffix"] if row.get("multi_select") else rules["suffix"]])
    return "\n".join(parts)


def prepare_image(blob):
    from PIL import Image

    with Image.open(io.BytesIO(blob)) as image:
        if image.format not in {"JPEG", "PNG"}:
            raise ValueError(f"Unsupported image format: {image.format!r}")
        image = image.convert("RGB")
        image.thumbnail((IMAGE_MAX_PX, IMAGE_MAX_PX))
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=IMAGE_JPEG_QUALITY)
    return out.getvalue()


def prepare_images(blobs):
    return [prepare_image(blob) for blob in blobs]


def parse_prediction(value, allowed, multi):
    if isinstance(value, str):
        value = value.strip().upper()
        if not re.fullmatch(r"[A-Z](?:\s*[,;]\s*[A-Z])*", value):
            return None
        letters = re.split(r"\s*[,;]\s*", value)
    elif isinstance(value, list) and all(isinstance(v, str) for v in value):
        letters = [v.strip().upper() for v in value]
    else:
        return None
    if (
        not letters
        or len(set(letters)) != len(letters)
        or not set(letters) <= set(allowed)
        or (not multi and len(letters) != 1)
    ):
        return None
    return frozenset(letters)


def allowed_letters(row):
    n_options = len(row.get("options") or [])
    if n_options <= 0:
        return "ABCD"
    return "".join(chr(65 + idx) for idx in range(min(n_options, 26)))


def _ordered_unique_letters(values, letters):
    seen = {value.upper() for value in values if value and value.upper() in letters.upper()}
    return [letter for letter in letters.upper() if letter in seen]


def _parse_multi_candidate(candidate, letters):
    allowed = re.escape(letters.upper())
    tokens = re.findall(rf"(?<![A-Z0-9])([{allowed}])(?![A-Z0-9])", candidate)
    if tokens:
        return _ordered_unique_letters(tokens, letters)
    compact = re.sub(r"[\s,;/&+|\-]+", "", candidate)
    if compact and re.fullmatch(rf"[{allowed}]+", compact):
        return _ordered_unique_letters(list(compact), letters)
    return []


def parse_answers(raw, letters):
    if not raw:
        return []
    allowed = re.escape(letters.upper())
    upper = raw.strip().upper()

    parsed = _parse_multi_candidate(upper, letters)
    if parsed and re.fullmatch(rf"[\s{allowed},;/&+|\-]+", upper):
        return parsed

    tail = re.search(
        rf"(?:^|[\r\n.!?])\s*([\(\[]?[{allowed}]"
        rf"(?:\s*(?:[,;/&+|\-]|\bAND\b)\s*[{allowed}])*\s*[\)\]]?)\s*$",
        upper,
    )
    if tail:
        parsed = _parse_multi_candidate(tail.group(1), letters)
        if parsed:
            return parsed

    patterns = [
        r"(?:FINAL\s+)?ANSWER(?:S)?(?:\s+IS|\s+ARE)?\s*[:：-]?\s*([^\r\n]+)",
        r"(?:CHOICES?|OPTIONS?)(?:\s+IS|\s+ARE)?\s*[:：-]?\s*([^\r\n]+)",
    ]
    for pattern in patterns:
        matches = list(re.finditer(pattern, upper))
        if matches:
            parsed = _parse_multi_candidate(matches[-1].group(1), letters)
            if parsed:
                return parsed
    return []


def _normalized_option_text(value):
    return re.sub(r"[\W_]+", " ", str(value or "").casefold()).strip()


def _parse_explicit_option_text(raw, options):
    if not options:
        return None
    option_keys = defaultdict(list)
    for index, option in enumerate(options):
        key = _normalized_option_text(option)
        if key:
            option_keys[key].append(chr(65 + index))

    stripped = raw.strip()
    last_line = next((line.strip() for line in reversed(stripped.splitlines()) if line.strip()), "")
    candidates = [stripped] if "\n" not in stripped and "\r" not in stripped else []
    patterns = [
        r"^(?:[-*]\s*)?\**(?:final\s+)?(?:answer|choice|option)\**"
        r"(?:\s+(?:is|would\s+be|should\s+be))?\s*[:：-]?\s*(.+?)\s*$",
        r"^(?:[-*]\s*)?\**(?:the|my)\s+(?:final\s+)?(?:answer|choice|option)\**"
        r"\s+is\s*[:：-]?\s*(.+?)\s*$",
        r"^(?:[-*]\s*)?(?:i(?:'ll|\s+will|\s+would)?\s+)?"
        r"(?:choose|select|go\s+with)\s*[:：-]?\s*(.+?)\s*$",
        r"^(?:[-*]\s*)?(?:so|therefore|thus|hence|in\s+conclusion)"
        r"\s*[:,]?\s*(.+?)\s*$",
        r"^(?:[-*]\s*)?(.+?)\s+is\s+(?:the|my)\s+(?:final\s+)?answer\s*[.!]?\s*$",
    ]
    for pattern in patterns:
        match = re.fullmatch(pattern, last_line, flags=re.IGNORECASE)
        if match:
            candidates.append(match.group(1))

    matched_letters = set()
    for candidate in candidates:
        letters_for_key = option_keys.get(_normalized_option_text(candidate), [])
        if len(letters_for_key) == 1:
            matched_letters.add(letters_for_key[0])
    return next(iter(matched_letters)) if len(matched_letters) == 1 else None


def parse_answer(raw, letters, options=None):
    if not raw:
        return None
    allowed = re.escape(letters.upper())
    upper = raw.strip().upper()
    if re.fullmatch(rf"[{allowed}]", upper):
        return upper

    tail = re.search(rf"(?:^|[\r\n.!?])\s*[\(\[]?([{allowed}])[\)\].!?]?\s*$", upper)
    if tail:
        return tail.group(1)

    patterns = [
        rf"(?:FINAL\s+)?ANSWER(?:\s+IS)?\s*[:：-]?\s*[\(\[]?\s*([{allowed}])\s*[\)\]]?",
        rf"(?:CHOICE|OPTION)(?:\s+IS)?\s*[:：-]?\s*[\(\[]?\s*([{allowed}])\s*[\)\]]?",
        rf"^[\(\[]?\s*([{allowed}])\s*[\)\].:：-]",
    ]
    for pattern in patterns:
        matches = list(re.finditer(pattern, upper))
        if matches:
            return matches[-1].group(1)
    return _parse_explicit_option_text(raw, options)


def parse_response(text, row):
    if not isinstance(text, str):
        return None
    letters = allowed_letters(row)
    if row.get("multi_select"):
        predictions = parse_answers(text, letters)
        return sorted(predictions) if predictions else None
    prediction = parse_answer(text, letters, row.get("options"))
    return [prediction] if prediction else None


def api_content(prompt, blobs):
    encoded = []
    from PIL import Image

    for blob in blobs:
        with Image.open(io.BytesIO(blob)) as image:
            mime = {"JPEG": "image/jpeg", "PNG": "image/png"}.get(image.format)
            if not mime:
                raise ValueError("Unsupported image format")
        encoded.append((__import__("base64").b64encode(blob).decode("ascii"), mime))
    return [
        {"type": "text", "text": prompt},
        *(
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}
            for data, mime in encoded
        ),
    ]


def api_messages(prompt, blobs):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": api_content(prompt, blobs)},
    ]


def anthropic_messages(prompt, blobs):
    import base64
    from PIL import Image

    content = []
    for blob in blobs:
        with Image.open(io.BytesIO(blob)) as image:
            mime = {"JPEG": "image/jpeg", "PNG": "image/png"}.get(image.format)
            if not mime:
                raise ValueError("Unsupported image format")
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": mime,
                    "data": base64.b64encode(blob).decode("ascii"),
                },
            }
        )
    return [{"role": "user", "content": [*content, {"type": "text", "text": prompt}]}]


_PROBE_ROWS = [
    {"question": "Which option?", "options": ["first", "second", "third"], "multi_select": False},
    {"question": "Which options?", "options": ["first", "second", "third", "fourth"], "multi_select": True},
]
_PROBE_RESPONSES = [
    "B", "b", " A , C ", "A;C", "Answer: B", "answer: c,a", "Reasoning: x.\nAnswer: B",
    "Answer: B.", "**Answer: B**", "Answer: (B)", "Answer: A and C", "The answer is B",
    "Answer: A\nMaybe B", "Answer: B,B", "Answer: E", "", "A or B", "...sense.B",
    "Answer: second", "So third", "Reasoning only.",
]


def protocol_hash():
    from PIL import Image

    def encoded(fmt, size=(2, 2)):
        out = io.BytesIO()
        Image.new("RGB", size).save(out, format=fmt)
        return out.getvalue()

    def structure(content):
        if isinstance(content, str):
            return content
        return [
            item["text"]
            if item["type"] == "text"
            else item["image_url"]["url"].split(",", 1)[0]
            if item["type"] == "image_url"
            else item["source"]["media_type"]
            for item in content
        ]

    def messages(items):
        return [{**message, "content": structure(message["content"])} for message in items]

    with Image.open(io.BytesIO(prepare_image(encoded("PNG", (2000, 1500))))) as prepared:
        preprocessing = [prepared.format, prepared.size]
    blobs = prepare_images([encoded("JPEG"), encoded("PNG"), encoded("JPEG")])
    payload = {
        "protocol": PROTOCOL,
        "mode_rules": MODE_RULES,
        "prompts": {mode: [build_prompt(row, mode) for row in _PROBE_ROWS] for mode in MODES},
        "image_preprocessing": preprocessing,
        "api_messages": [messages(api_messages("PROMPT", blobs[:n])) for n in range(1, 4)],
        "anthropic_messages": [messages(anthropic_messages("PROMPT", blobs[:n])) for n in range(1, 4)],
        "parsing": [[parse_response(text, row) for text in _PROBE_RESPONSES] for row in _PROBE_ROWS],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def source_type(row):
    label = row["type"]
    code = row.get("source_type")
    if code is None:
        if label in LEVELS:
            code = label
        else:
            matches = [
                key for key, name in TYPE_NAMES.items()
                if name == label and LEVELS[key] == row["level"]
            ]
            if len(matches) != 1:
                raise ValueError(f"Unknown or ambiguous type/level: {row.get('question_uid')}")
            code = matches[0]
    if (
        code not in LEVELS
        or LEVELS[code] != row["level"]
        or label not in {code, TYPE_NAMES[code]}
        or (row.get("question_type") is not None and row["question_type"] != label)
    ):
        raise ValueError(f"Inconsistent type/level/source_type: {row.get('question_uid')}")
    return code


def category(row):
    return f"{row['level']} / {TYPE_NAMES[source_type(row)]}"


def release_check(gold):
    counts = Counter(category(row) for row in gold)
    scenes = {(row.get("dataset"), row.get("scene_id")) for row in gold}
    return {
        "questions": len(gold),
        "scenes": len(scenes),
        "categories": len(counts),
        "matches_release": (
            len(gold) == RELEASE_QUESTIONS
            and len(scenes) == RELEASE_SCENES
            and dict(counts) == RELEASE_CATEGORY_COUNTS
        ),
    }


def score_predictions(gold, predictions):
    by_id = {}
    for row in gold:
        uid = row["question_uid"]
        if uid in by_id:
            raise ValueError(f"Duplicate gold UID: {uid}")
        by_id[uid] = row
    if not by_id:
        raise ValueError("Empty gold set")
    pred_by_id = {}
    for row in predictions:
        uid = row["question_uid"]
        if uid in pred_by_id or uid not in by_id:
            raise ValueError(f"Duplicate or unknown prediction UID: {uid}")
        if "prediction" not in row and "raw_response" not in row:
            raise ValueError(f"Missing prediction/raw_response: {uid}")
        pred_by_id[uid] = row

    details = []
    error_types = Counter()
    for uid, row in by_id.items():
        code = source_type(row)
        allowed = [chr(65 + i) for i in range(len(row["options"]))]
        multi = bool(row.get("multi_select", False))
        target = parse_prediction(row["answer"], allowed, multi)
        if target is None:
            raise ValueError(f"Invalid gold answer: {uid}")
        pred = pred_by_id.get(uid)
        parsed = None
        if pred is None:
            status = "missing"
        elif pred.get("status") == "error":
            status = "error"
            kind = pred.get("error_type") or "unknown"
            error_types[
                f"{kind} ({pred['error_status']})" if pred.get("error_status") else kind
            ] += 1
        else:
            value = pred.get("prediction")
            if value is None and pred.get("raw_response") is not None:
                value = parse_response(pred["raw_response"], row)
            parsed = parse_prediction(value, allowed, multi)
            status = "valid" if parsed is not None else "invalid"
        details.append(
            {
                "question_uid": uid,
                "correct": parsed == target,
                "status": status,
                "prediction": sorted(parsed) if parsed is not None else None,
                "answer": sorted(target),
                "level": row["level"],
                "type": TYPE_NAMES[code],
                "source_type": code,
                "dataset": row.get("dataset", "unknown"),
            }
        )

    def summarize(items):
        count = len(items)
        correct = sum(r["correct"] for r in items)
        return {
            "count": count,
            "correct": correct,
            "accuracy": correct / count,
            **{s: sum(r["status"] == s for r in items) for s in ("missing", "invalid", "error")},
        }

    report = {
        "protocol": PROTOCOL,
        "protocol_sha256": protocol_hash(),
        "overall": summarize(details),
        "prediction_coverage": len(pred_by_id) / len(by_id),
        "error_types": dict(sorted(error_types.items())),
    }
    for key in ("level", "dataset"):
        groups = defaultdict(list)
        for item in details:
            groups[item[key]].append(item)
        report[f"by_{key}"] = {k: summarize(v) for k, v in sorted(groups.items())}
    types = defaultdict(list)
    for item in details:
        types[(item["level"], item["type"])].append(item)
    report["by_type"] = {
        f"{level} / {label}": summarize(v)
        for (level, label), v in sorted(types.items())
    }
    report["by_level_type"] = {}
    for (level, label), items in sorted(types.items()):
        report["by_level_type"].setdefault(level, {})[label] = summarize(items)
    report["macro_type_accuracy"] = (
        sum(v["accuracy"] for v in report["by_type"].values()) / len(report["by_type"])
    )
    return report, details

