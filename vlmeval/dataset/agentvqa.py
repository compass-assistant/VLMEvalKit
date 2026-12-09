import bisect
import hashlib
import io
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from .image_base import ImageBaseDataset

REPOSITORY = 'AgentVQA/AgentVQA'
REVISION = '29224a4605b0020fb5fca35a8ec93b6300699c85'
MEDIA_COLUMNS = ('Image', 'Images', 'Video')
PUBLIC_FIELDS = (
    'Question', 'Options', 'Episode Goal', 'Action History', 'Image', 'Images', 'Video'
)
DOMAINS = {
    'Web Agents': ('AitW', 'MONDAY', 'Screenspot', 'Screenspot-Pro'),
    'Games': ('Atari', 'GameQA', 'MarioQA', 'VideoGameBunny'),
    'Egocentric Videos': (
        'EgoPlan-Bench', 'OpenEQA', 'Perception-Test', 'VidEgoThink', 'VSI-Bench'
    ),
    'Robotics': ('ERQA', 'ManipBench', 'Robo2VLM', 'Roborefit', 'Share-Robot'),
    'Spatial Understanding': (
        '3DSRBench', 'EmbSpatial-Bench', 'OmniSpatial', 'SpaCE-10', 'Spatial-MM'
    ),
}
SUBSETS = {subset: domain for domain, names in DOMAINS.items() for subset in names}
COUNTS = {
    **{subset: 50 for subset in ('AitW', 'MONDAY', 'Screenspot', 'Screenspot-Pro')},
    **{subset: 50 for subset in ('Atari', 'GameQA', 'MarioQA', 'VideoGameBunny')},
    **{
        subset: 40
        for subset in (
            'EgoPlan-Bench', 'OpenEQA', 'Perception-Test', 'VidEgoThink', 'VSI-Bench',
            'ERQA', 'ManipBench', 'Robo2VLM', 'Roborefit', 'Share-Robot',
            '3DSRBench', 'EmbSpatial-Bench', 'OmniSpatial', 'SpaCE-10', 'Spatial-MM',
        )
    },
}
POINT_SUBSETS = {'AitW', 'MONDAY', 'Screenspot', 'Screenspot-Pro', 'ERQA', 'Roborefit'}
POINT = re.compile(r'\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]')
FORMATS = ('pixel-xy', 'unit-xy', '1000-xy', '1000-yx', '999-xy', '999-yx')


def label(index):
    result = ''
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        result = chr(65 + remainder) + result
    return result


def clean_choice(text, original_index):
    return re.sub(
        rf'^\s*(?:\({label(original_index)}\)|{label(original_index)}[.)])\s+',
        '',
        str(text).strip(),
        count=1,
    ).strip()


def choices(doc):
    values = doc.get('Options')
    if not isinstance(values, (list, tuple)):
        raise ValueError('Options must be a sequence')
    result = [
        (index, clean_choice(value, index))
        for index, value in enumerate(values)
        if value is not None and str(value).strip()
    ]
    if len(result) < 2:
        raise ValueError('At least two nonempty options are required')
    return result


def target(doc):
    options = choices(doc)
    answer = doc['Answer']
    if isinstance(answer, int) and not isinstance(answer, bool):
        original = answer
    else:
        answer = str(answer).strip()
        original_labels = {label(index): index for index in range(len(doc['Options']))}
        raw_options = doc['Options']
        if answer.upper() in original_labels:
            original = original_labels[answer.upper()]
        else:
            matches = [
                index
                for index, text in options
                if answer.casefold() in (
                    text.casefold(), str(raw_options[index]).strip().casefold()
                )
            ]
            if len(matches) != 1:
                raise ValueError(f'Answer does not identify one option: {answer!r}')
            original = matches[0]
    for displayed, (index, _) in enumerate(options):
        if index == original:
            return label(displayed)
    raise ValueError('Answer points to an absent option')


def split_thinking(text):
    reasoning = []
    for tag in ('think', 'thinking', 'analysis'):
        pattern = rf'<{tag}>(.*?)</{tag}>'
        reasoning.extend(re.findall(pattern, text, re.S | re.I))
        text = re.sub(pattern, '', text, flags=re.S | re.I)
        match = re.search(rf'<{tag}>', text, re.I)
        if match:
            reasoning.append(text[match.end():])
            text = text[:match.start()]
    return text.strip(), '\n'.join(reasoning).strip()


@dataclass(frozen=True)
class ParsedAnswer:
    answer: str | None
    rationale: str | None = None


def parse_answer(text, option_texts):
    allowed = {label(index) for index in range(len(option_texts))}
    text, _ = split_thinking(text or '')
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip(), flags=re.I)

    def normalize(value):
        if not isinstance(value, str):
            return None
        value = value.strip().strip('`* ')
        direct = re.fullmatch(r'\(?([A-Za-z]+)\)?[.!]?', value)
        if direct and direct[1].upper() in allowed:
            return direct[1].upper()
        matches = [
            label(index)
            for index, option in enumerate(option_texts)
            if value.casefold() == option.strip().casefold()
        ]
        return matches[0] if len(matches) == 1 else None

    objects = []
    decoder = json.JSONDecoder()
    for match in re.finditer(r'\{', text):
        try:
            obj, _ = decoder.raw_decode(text[match.start():])
            if isinstance(obj, dict) and 'answer' in obj:
                objects.append(obj)
        except ValueError:
            pass
    if objects:
        answers = {normalize(obj['answer']) for obj in objects}
        answer = next(iter(answers)) if len(answers) == 1 else None
        rationale = objects[-1].get('reasoning', objects[-1].get('rationale'))
        return ParsedAnswer(answer, rationale if isinstance(rationale, str) else None)
    patterns = (
        r'\\boxed\{\s*([A-Za-z]+)\s*\}',
        r'<\|begin_of_box\|>\s*([A-Za-z]+)\s*<\|end_of_box\|>',
        r'<answer>\s*([A-Za-z]+)\s*</answer>',
        r'\b(?:final\s+answer|answer|correct\s+option)\s*(?:is\s+|[:=]\s*)(?:option\s+)?[(*`]*([A-Za-z]+)\b',
        r'\bI\s+(?:choose|select)\s+(?:option\s+)?([A-Za-z]+)\b',
    )
    found = [value.upper() for pattern in patterns for value in re.findall(pattern, text, re.I)]
    if found:
        unique = set(found)
        return ParsedAnswer(next(iter(unique)) if len(unique) == 1 and unique <= allowed else None)
    direct = normalize(text)
    if direct:
        return ParsedAnswer(direct)
    named = re.fullmatch(r'(?:option|choice)\s+([A-Za-z]+)[.!]?', text, re.I)
    if named:
        return ParsedAnswer(named[1].upper() if named[1].upper() in allowed else None)
    marked = re.fullmatch(r'([A-Za-z]+)[.)]\s+(.+)', text, re.S)
    if marked and marked[1].upper() in allowed:
        index = next(index for index in range(len(option_texts)) if label(index) == marked[1].upper())
        if marked[2].strip().casefold() == option_texts[index].strip().casefold():
            return ParsedAnswer(marked[1].upper())
    return ParsedAnswer(None)


def coordinate_format(requested='unit-xy'):
    if requested not in FORMATS:
        raise ValueError(f'Unknown coordinate format: {requested}')
    return requested


def convert_points(text, original_size, sent_size, mode):
    width, height = original_size
    sent_width, sent_height = sent_size
    warnings = []

    def replace(match):
        x, y = map(float, match.groups())
        if not (0 <= x < width and 0 <= y < height):
            warnings.append(
                f'Out-of-image source point [{x:g}, {y:g}] in {width}x{height}; not clipped'
            )
        if mode == 'pixel-xy':
            values = (round(x * sent_width / width), round(y * sent_height / height))
        elif mode == 'unit-xy':
            return f'[{x / width:.3f}, {y / height:.3f}]'
        else:
            scale = int(mode.split('-')[0])
            values = (round(x / width * scale), round(y / height * scale))
            if mode.endswith('yx'):
                values = values[::-1]
        return f'[{values[0]}, {values[1]}]'

    return POINT.sub(replace, text), warnings


def build_prompt(
    doc, subset, mode, original_sizes, sent_sizes, request_reasoning=False, media_note=''
):
    option_texts = [value for _, value in choices(doc)]
    warnings = []
    note = ''
    if subset in POINT_SUBSETS and any(POINT.search(value) for value in option_texts):
        if len(original_sizes) != 1 or len(sent_sizes) != 1:
            raise ValueError('Image-point choices require one unambiguous source image')
        transformed = []
        for option in option_texts:
            value, issues = convert_points(option, original_sizes[0], sent_sizes[0], mode)
            transformed.append(value)
            warnings.extend(issues)
        option_texts = transformed
        order = 'y, x' if mode.endswith('yx') else 'x, y'
        units = (
            'absolute pixels of the supplied image'
            if mode == 'pixel-xy'
            else ('normalized to 0–1' if mode == 'unit-xy' else f'normalized to 0–{mode.split("-")[0]}')
        )
        note = f'Image-point coordinates in the Options section are [{order}], {units}, with origin at the top-left.'
        if mode == 'pixel-xy':
            note += f' The supplied image is {sent_sizes[0][0]} pixels wide and {sent_sizes[0][1]} pixels high.'
        if warnings:
            note += ' An out-of-image option remains outside the image and is not clipped.'
    sections = [f'Answer this AgentVQA multiple-choice question in the {SUBSETS[subset]} domain.']
    for key in ('Episode Goal', 'Action History'):
        value = doc.get(key)
        if value:
            sections.append(f'{key}:\n{value}')
    sections.append(f"Question:\n{doc['Question']}")
    if note:
        sections.append(note)
    if media_note:
        sections.append(media_note)
    sections.append(
        'Options (use this list as authoritative):\n'
        + '\n'.join(f'{label(index)}. {value}' for index, value in enumerate(option_texts))
    )
    labels = ', '.join(label(index) for index in range(len(option_texts)))
    if request_reasoning:
        sections.append(
            f'Return JSON with "reasoning" (a brief explanation, at most 30 words) and "answer" (one option label from {labels}).'
        )
    else:
        sections.append(f'Return only the correct option label from {labels}.')
    return '\n\n'.join(sections), option_texts, sorted(set(warnings))


def digest_file(path):
    result = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def decode_image(value):
    if isinstance(value, Image.Image):
        return value.convert('RGB')
    if not isinstance(value, dict) or not value.get('bytes'):
        raise ValueError('Images must be embedded in the Hugging Face dataset')
    with Image.open(io.BytesIO(value['bytes'])) as image:
        return image.convert('RGB')


def sample_frames(path, count):
    if count < 1:
        raise ValueError('Frame count must be positive')
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError('Cannot open video')
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if total < 1 or not np.isfinite(fps) or fps <= 0:
            raise ValueError('Invalid video frame count or frame rate')
        indices = np.linspace(0, total - 1, min(total, count), dtype=int).tolist()
        frames = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            success, frame = capture.read()
            if not success:
                raise ValueError(f'Cannot decode requested video frame {index}')
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        return frames, {
            'indices': indices,
            'timestamps': [index / fps for index in indices],
            'fps': fps,
            'total_frames': total,
        }
    finally:
        capture.release()


def stitch(images):
    merged, groups = [], []
    for start in range(0, len(images), 4):
        group = images[start:start + 4]
        width = max(image.width for image in group)
        height = max(image.height for image in group)
        columns = min(2, len(group))
        rows = (len(group) + 1) // 2
        canvas = Image.new('RGB', (columns * width, rows * height), 'white')
        panels = []
        for index, image in enumerate(group):
            x, y = (index % 2) * width, (index // 2) * height
            canvas.paste(image, (x, y))
            panels.append({'source_index': start + index, 'offset': [x, y], 'size': image.size})
        merged.append(canvas)
        groups.append(panels)
    return merged, groups


def smart_size(size, factor, max_pixels):
    width, height = size
    if max(size) / min(size) > 200:
        raise ValueError('Qwen image aspect ratio exceeds 200:1')
    minimum = 4 * factor * factor
    rounded = [max(factor, round(value / factor) * factor) for value in size]
    if math.prod(rounded) > max_pixels:
        scale = math.sqrt(width * height / max_pixels)
        rounded = [max(factor, math.floor(value / scale / factor) * factor) for value in size]
    elif math.prod(rounded) < minimum:
        scale = math.sqrt(minimum / (width * height))
        rounded = [math.ceil(value * scale / factor) * factor for value in size]
    if not minimum <= math.prod(rounded) <= max_pixels:
        raise ValueError('Image cannot satisfy the configured Qwen pixel budget')
    return tuple(rounded)


def encode_image(image, max_side, quality, grid_factor=1, max_pixels=None):
    image = image.convert('RGB')
    if max_side and max(image.size) > max_side:
        scale = max_side / max(image.size)
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
    if grid_factor > 1:
        size = smart_size(image.size, grid_factor, max_pixels)
        if image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS)
    output = io.BytesIO()
    image.save(output, format='JPEG', quality=quality)
    return output.getvalue(), image.size


@dataclass
class Media:
    images: list[Image.Image] = field(default_factory=list)
    video: Path | None = None
    mode: str = 'images'
    audit: dict = field(default_factory=dict)

    def encoded(self, max_side, quality, grid_factor=1, max_pixels=None):
        values = [
            encode_image(image, max_side, quality, grid_factor, max_pixels)
            for image in self.images
        ]
        return [value[0] for value in values], [value[1] for value in values]

    def note(self):
        layout = (
            ' Consecutive images are packed in groups of at most four, in a 2×2 grid read left-to-right, then top-to-bottom. Any unused area is blank padding.'
            if self.audit.get('panels')
            else ''
        )
        if self.mode == 'frames':
            times = ', '.join(f'{value:.2f}s' for value in self.audit['frames']['timestamps'])
            return f'The images are video frames in chronological order, sampled at: {times}.' + layout
        if self.mode == 'native':
            return 'The supplied media is the complete video.'
        return 'Images are supplied in dataset order.' + layout

    def pack(self, image_limit, always):
        if len(self.images) > 1 and (always or len(self.images) > image_limit):
            self.images, self.audit['panels'] = stitch(self.images)
        if len(self.images) > image_limit:
            raise ValueError(
                f'Four-per-image packing still exceeds the {image_limit}-image cap; '
                'raise image_limit or reduce num_frames explicitly'
            )


def _slug(value):
    return re.sub(r'[^a-z0-9]+', '-', value.lower()).strip('-')


def _manifest_entries(dataset_manifest):
    parquet = {}
    media = {}
    if not dataset_manifest:
        return parquet, media
    payload = json.loads(Path(dataset_manifest).read_text(encoding='utf-8'))
    for item in payload.get('items', []):
        source = item.get('original_source') or item.get('effective_source') or ''
        parquet_match = re.search(
            rf'/AgentVQA/resolve/[0-9a-f]+/([^/]+)/train-[^/]+\.parquet$', source
        )
        if parquet_match and item.get('path'):
            parquet[parquet_match.group(1)] = item['path']
        media_match = re.search(
            r'/AgentVQA/resolve/[0-9a-f]+/media/([^/]+)/([a-f0-9]{64})\.mp4$', source
        )
        if media_match and item.get('path'):
            media[(media_match.group(1), media_match.group(2))] = item['path']
    return parquet, media


def manifest_dataset_ids(dataset_manifest):
    if not dataset_manifest:
        return []
    payload = json.loads(Path(dataset_manifest).read_text(encoding='utf-8'))
    return [str(item['id']) for item in payload.get('items', []) if item.get('id')]


def resolve_parquet_path(subset, data_root, dataset_manifest, revision):
    parquet, _ = _manifest_entries(dataset_manifest)
    if subset in parquet and Path(parquet[subset]).exists():
        return Path(parquet[subset])
    if data_root:
        root = Path(data_root)
        candidates = (
            root / subset / 'train-00000-of-00001.parquet',
            root / f'agentvqa-parquet-{_slug(subset)}-train.parquet',
        )
        for candidate in candidates:
            if candidate.exists():
                return candidate
    return Path(
        hf_hub_download(
            REPOSITORY,
            f'{subset}/train-00000-of-00001.parquet',
            repo_type='dataset',
            revision=revision,
        )
    )


def resolve_video(value, subset, data_root, dataset_manifest, revision):
    path = value.get('path') if isinstance(value, dict) else value
    pattern = rf'hf://datasets/{re.escape(REPOSITORY)}@([a-f0-9]{{40}})/(media/.+\.mp4)'
    match = re.fullmatch(pattern, path or '')
    if not match:
        raise ValueError('Video must be a revision-pinned media URI in the public AgentVQA repository')
    _, filename = match.groups()
    parts = Path(filename).parts
    if '..' in parts:
        raise ValueError('Invalid Hub media path')
    sha = Path(filename).stem
    _, media = _manifest_entries(dataset_manifest)
    local = media.get((subset, sha))
    if local and Path(local).exists():
        found = Path(local)
    elif data_root:
        root = Path(data_root)
        candidates = (
            root / filename,
            root / f'agentvqa-video-{_slug(subset)}-{sha}.mp4',
        )
        found = next((candidate for candidate in candidates if candidate.exists()), None)
        if found is None:
            found = Path(
                hf_hub_download(
                    REPOSITORY, filename, repo_type='dataset', revision=revision
                )
            )
    else:
        found = Path(
            hf_hub_download(REPOSITORY, filename, repo_type='dataset', revision=revision)
        )
    actual = digest_file(found)
    if re.fullmatch(r'[a-f0-9]{64}', sha) and actual != sha:
        raise ValueError('Video SHA256 differs from its content-addressed filename')
    return found, {'uri': path, 'sha256': actual, 'bytes': found.stat().st_size}


def summarize(rows):
    total = len(rows)
    valid_rows = [row for row in rows if row['valid_answer']]
    correct = sum(row['correct'] for row in valid_rows)
    answered = len(valid_rows)
    status = dict(Counter(row['status'] for row in rows))
    return {
        'total': total,
        'correct': correct,
        'answered': answered,
        'excluded': total - answered,
        'accuracy': correct / answered if answered else None,
        'accuracy_percent': 100 * correct / answered if answered else None,
        'coverage': answered / total if total else None,
        'status_counts': status,
    }


class AgentVQA(ImageBaseDataset):
    TYPE = 'MCQ'
    MODALITY = 'IMAGE'
    DATASET_URL = {'AgentVQA': ''}
    DATASET_MD5 = {}
    force_use_dataset_prompt = True

    def __init__(
        self,
        dataset='AgentVQA',
        data_root=None,
        dataset_manifest=None,
        revision=REVISION,
        sample_ids=None,
        subset_manifest=None,
        model=None,
        provider='openai-chat',
        request_reasoning=False,
        coordinate_format_mode='unit-xy',
        video_mode='frames',
        native_supported=False,
        num_frames=32,
        image_limit=500,
        native_max_mb=8.0,
        max_side=0,
        jpeg_quality=80,
        image_grid_factor=1,
        qwen_max_pixels=1003520,
        media_root=None,
        preflight_media=True,
        **kwargs,
    ):
        self.dataset_name = dataset
        self.revision = revision
        self.data_root = data_root
        self.dataset_manifest = dataset_manifest
        self.model = model
        self.provider = provider
        self.request_reasoning = bool(request_reasoning)
        self.coordinate_mode = coordinate_format(coordinate_format_mode)
        self.video_mode = video_mode
        self.native_supported = bool(native_supported)
        self.num_frames = int(num_frames)
        self.image_limit = int(image_limit)
        self.native_max_mb = float(native_max_mb)
        self.max_side = int(max_side)
        self.jpeg_quality = int(jpeg_quality)
        self.image_grid_factor = int(image_grid_factor)
        self.qwen_max_pixels = int(qwen_max_pixels)
        self.preflight_media = bool(preflight_media)
        self.media_root = Path(media_root or Path(LMUDataRoot()) / 'images' / 'AgentVQA')

        self._parquet_paths = {}
        self._parquet_files = {}
        self._row_groups = {}
        self._row_group_cache = {}
        self._records = []
        self._by_id = {}
        self._prompt_cache = {}
        self.excluded = {}
        self.validation = {'subsets': {}, 'option_counts': {}, 'errors': []}

        requested = self._requested_ids(sample_ids, subset_manifest)
        self._load_catalog(requested)
        self.sample_ids = [record['sample_id'] for record in self._selected_records]
        self._prepare_selected()
        successful = [sample_id for sample_id in self.sample_ids if sample_id not in self.excluded]
        self.data = pd.DataFrame(
            [
                {
                    'index': sample_id,
                    'subset': self._by_id[sample_id]['subset'],
                    'row_index': self._by_id[sample_id]['row_index'],
                    'domain': self._by_id[sample_id]['domain'],
                }
                for sample_id in successful
            ],
            columns=['index', 'subset', 'row_index', 'domain'],
        )

    @classmethod
    def supported_datasets(cls):
        return ['AgentVQA']

    def _requested_ids(self, sample_ids, subset_manifest):
        if sample_ids is None and subset_manifest:
            payload = json.loads(Path(subset_manifest).read_text(encoding='utf-8'))
            sample_ids = payload.get('sample_ids') if isinstance(payload, dict) else payload
        if sample_ids is None:
            return None
        if not isinstance(sample_ids, (list, tuple)) or not sample_ids:
            raise ValueError('sample_ids must be a non-empty list')
        values = [str(value) for value in sample_ids]
        if len(set(values)) != len(values):
            raise ValueError('sample_ids must be unique')
        return values

    def _load_catalog(self, requested):
        selected = set(requested) if requested is not None else None
        for subset in SUBSETS:
            path = resolve_parquet_path(subset, self.data_root, self.dataset_manifest, self.revision)
            parquet = pq.ParquetFile(path)
            self._parquet_paths[subset] = str(path)
            self._parquet_files[subset] = parquet
            counts, total = [], 0
            for group_index in range(parquet.num_row_groups):
                total += parquet.metadata.row_group(group_index).num_rows
                counts.append(total)
            self._row_groups[subset] = counts
            columns = [column for column in parquet.schema_arrow.names if column not in MEDIA_COLUMNS]
            metadata = parquet.read(columns=columns).to_pylist()
            if len(metadata) != COUNTS[subset]:
                raise ValueError(f'{subset}: expected {COUNTS[subset]} rows, got {len(metadata)}')
            distribution = Counter()
            errors = []
            for row_index, row in enumerate(metadata):
                sample_id = f'{subset}:{row_index}'
                try:
                    count = len(choices(row))
                    distribution[str(count)] += 1
                    target(row)
                    if not isinstance(row.get('Question'), str) or not row['Question'].strip():
                        raise ValueError('Missing question')
                except (ValueError, KeyError, TypeError) as error:
                    errors.append({'sample_id': sample_id, 'error': str(error)})
                if selected is not None and sample_id not in selected:
                    continue
                record = {
                    'sample_id': sample_id,
                    'subset': subset,
                    'domain': SUBSETS[subset],
                    'row_index': row_index,
                    **row,
                }
                self._records.append(record)
                self._by_id[sample_id] = record
            if errors:
                raise ValueError(f'{subset}: invalid dataset records: {errors}')
            self.validation['subsets'][subset] = {
                'rows': len(metadata),
                'option_counts': dict(distribution),
                'fingerprint': digest_file(path),
                'errors': errors,
                'source': str(path),
            }
        if selected is not None:
            missing = selected - self._by_id.keys()
            if missing:
                raise ValueError(f'Unknown sample_ids: {sorted(missing)}')
            order = {sample_id: index for index, sample_id in enumerate(requested)}
            self._selected_records = sorted(self._records, key=lambda row: order[row['sample_id']])
        else:
            self._selected_records = self._records

    def _read_row(self, subset, row_index):
        parquet = self._parquet_files[subset]
        counts = self._row_groups[subset]
        if row_index < 0 or row_index >= counts[-1]:
            raise IndexError(row_index)
        group = bisect.bisect_right(counts, row_index)
        start = counts[group - 1] if group else 0
        key = (subset, group)
        table = self._row_group_cache.get(key)
        if table is None:
            table = parquet.read_row_group(group)
            if len(self._row_group_cache) >= 2:
                self._row_group_cache.pop(next(iter(self._row_group_cache)))
            self._row_group_cache[key] = table
        return table.slice(row_index - start, 1).to_pylist()[0]

    def _prepare_media(self, doc, subset):
        if doc.get('Video') is not None:
            path, audit = resolve_video(
                doc['Video'], subset, self.data_root, self.dataset_manifest, self.revision
            )
            result = Media(video=path, audit={'source': audit})
            size_ok = path.stat().st_size <= self.native_max_mb * 1_000_000
            if self.video_mode == 'native':
                if not self.native_supported:
                    raise ValueError('Native video is not configured for this route; use frames')
                if not size_ok:
                    raise ValueError('Native video exceeds native_max_mb; use frames')
                result.mode = 'native'
            elif self.video_mode == 'auto' and self.native_supported and size_ok:
                result.mode = 'native'
            else:
                result.images, result.audit['frames'] = sample_frames(path, self.num_frames)
                result.mode = 'frames'
                result.audit['original_sizes'] = [image.size for image in result.images]
                result.pack(self.image_limit, always=False)
            return result
        raw = [doc['Image']] if doc.get('Image') is not None else doc.get('Images', [])
        images = [decode_image(value) for value in raw]
        if not images:
            raise ValueError('Sample has no visual input')
        audit = {'original_sizes': [image.size for image in images]}
        result = Media(images=images, audit=audit)
        result.pack(self.image_limit, always=True)
        return result

    def _write_image(self, sample_id, image_index, data, size):
        subset, row_index = sample_id.rsplit(':', 1)
        directory = self.media_root / _slug(subset)
        directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(data).hexdigest()[:16]
        path = directory / f'{row_index}-{image_index}-{digest}-{size[0]}x{size[1]}.jpg'
        if not path.exists():
            temporary = path.with_suffix('.tmp')
            temporary.write_bytes(data)
            os.replace(temporary, path)
        return str(path)

    def _messages_for_sample(self, sample_id):
        record = self._by_id[sample_id]
        doc = self._read_row(record['subset'], record['row_index'])
        public = {key: doc[key] for key in PUBLIC_FIELDS if key in doc}
        media = self._prepare_media(public, record['subset'])
        grid_factor = self.image_grid_factor
        encoded, sizes = media.encoded(
            self.max_side, self.jpeg_quality, grid_factor, self.qwen_max_pixels
        )
        image_paths = [
            self._write_image(sample_id, index, image, sizes[index])
            for index, image in enumerate(encoded)
        ]
        original_sizes = media.audit.get('original_sizes', [image.size for image in media.images])
        prompt, options, warnings = build_prompt(
            public,
            record['subset'],
            self.coordinate_mode,
            original_sizes,
            sizes,
            self.request_reasoning,
            media.note(),
        )
        messages = [{'type': 'image', 'value': path} for path in image_paths]
        if media.mode == 'native':
            messages = [{'type': 'video', 'value': str(media.video)}]
        messages.append({'type': 'text', 'value': prompt})
        call_id = f'agentvqa:{sample_id}:1:1'
        for message in messages:
            message['agentvqa_call_id'] = call_id
        return {
            'messages': messages,
            'prompt': prompt,
            'options': options,
            'warnings': warnings,
            'media_mode': media.mode,
            'media': media.audit,
            'sent_sizes': sizes,
            'image_paths': image_paths,
        }

    def _prepare_selected(self):
        if not self._selected_records:
            return
        if not self.preflight_media:
            return
        for record in self._selected_records:
            sample_id = record['sample_id']
            try:
                self._prompt_cache[sample_id] = self._messages_for_sample(sample_id)
            except Exception as error:
                self.excluded[sample_id] = {
                    'sample_id': sample_id,
                    'subset': record['subset'],
                    'row_index': record['row_index'],
                    'status': 'preprocessing_error',
                    'error': str(error),
                    'prediction': None,
                }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = dict(self.data.iloc[index])
        row['sample_id'] = row['index']
        return row

    def _sample_id(self, line):
        if isinstance(line, int):
            return str(self.data.iloc[line]['index'])
        if isinstance(line, pd.Series):
            line = line.to_dict()
        if isinstance(line, dict):
            value = line.get('index') or line.get('sample_id')
            if value is not None:
                return str(value)
        raise ValueError('AgentVQA requires an index or sample_id')

    def _cache(self, sample_id):
        if sample_id in self.excluded:
            raise ValueError(self.excluded[sample_id]['error'])
        if sample_id not in self._prompt_cache:
            self._prompt_cache[sample_id] = self._messages_for_sample(sample_id)
        return self._prompt_cache[sample_id]

    def build_prompt(self, line, video_llm=False):
        return [dict(item) for item in self._cache(self._sample_id(line))['messages']]

    def dump_image(self, line):
        return self._cache(self._sample_id(line))['image_paths']

    def _prediction_map(self, eval_file):
        data = load(str(eval_file))
        if isinstance(data, pd.DataFrame):
            result = {}
            extra_records = data['extra_records'] if 'extra_records' in data else None
            for position, (index, prediction) in enumerate(zip(data['index'], data['prediction'])):
                if extra_records is None:
                    result[str(index)] = prediction
                    continue
                extra = extra_records.iloc[position]
                if isinstance(extra, str):
                    try:
                        extra = json.loads(extra)
                    except json.JSONDecodeError:
                        pass
                result[str(index)] = {'prediction': prediction, 'extra_records': extra}
            return result
        if isinstance(data, dict):
            return {str(index): value for index, value in data.items()}
        if isinstance(data, list):
            return {
                str(row['index']): row
                for row in data
                if isinstance(row, dict) and 'index' in row and 'prediction' in row
            }
        raise ValueError('Unsupported prediction artifact')

    @classmethod
    def report_primary_metric(cls, metrics):
        if not isinstance(metrics, dict):
            return {}
        value = metrics.get('overall|accuracy')
        return {'Overall Accuracy': value} if isinstance(value, (int, float)) else {}

    def evaluate(self, eval_file, **judge_kwargs):
        predictions = self._prediction_map(eval_file)
        rows = []
        for sample_id in self.sample_ids:
            record = self._by_id[sample_id]
            expected = target(record)
            raw = None
            error = None
            extra_records = None
            attempts = []
            if sample_id in self.excluded:
                status = 'preprocessing_error'
                error = self.excluded[sample_id]['error']
            elif sample_id not in predictions:
                status = 'unattempted'
            else:
                raw = predictions[sample_id]
                if isinstance(raw, dict) and 'prediction' in raw:
                    extra_records = raw.get('extra_records')
                    raw = raw['prediction']
                if isinstance(extra_records, dict):
                    attempts = extra_records.get('attempts') or []
                if isinstance(extra_records, dict) and extra_records.get('status') == 'api_error':
                    status = 'api_error'
                    error = extra_records.get('error') or 'API request failed'
                    raw = None
                elif raw is None or (isinstance(raw, float) and math.isnan(raw)):
                    raw = None
                    status = 'invalid_answer'
                else:
                    raw = str(raw)
                    status = 'pending'
            parsed = ParsedAnswer(None)
            if status == 'pending':
                option_texts = self._cache(sample_id)['options'] if sample_id in self._prompt_cache else [
                    value for _, value in choices(record)
                ]
                visible, _ = split_thinking(raw)
                parsed = parse_answer(visible, option_texts)
                status = 'ok' if parsed.answer else 'invalid_answer'
            valid = isinstance(parsed.answer, str) and parsed.answer in {
                label(index) for index in range(len(choices(record)))
            }
            correct = bool(valid and parsed.answer == expected)
            rows.append(
                {
                    'sample_id': sample_id,
                    'index': sample_id,
                    'row_index': record['row_index'],
                    'subset': record['subset'],
                    'domain': record['domain'],
                    'prediction': parsed.answer if valid else None,
                    'raw_response': raw,
                    'target': expected,
                    'valid_answer': valid,
                    'correct': correct,
                    'score': float(correct) if valid else None,
                    'status': status,
                    'error': error,
                    'attempts': attempts,
                    'attempt_count': len(attempts),
                    'retry_count': max(0, len(attempts) - 1),
                    'call_id': extra_records.get('call_id') if isinstance(extra_records, dict) else None,
                }
            )
        subsets = {
            subset: summarize([row for row in rows if row['subset'] == subset])
            for subset in SUBSETS
            if any(row['subset'] == subset for row in rows)
        }
        domains = {
            domain: summarize([row for row in rows if row['domain'] == domain])
            for domain in DOMAINS
            if any(row['domain'] == domain for row in rows)
        }
        summary = {
            'accuracy_denominator': 'valid_answers',
            'complete': not any(
                row['status'] in {'unattempted', 'budget_exhausted'} for row in rows
            ),
            'dry_run': False,
            'overall': summarize(rows),
            'domains': domains,
            'subsets': subsets,
            'api_attempts': sum(len(row['attempts']) for row in rows),
        }
        metrics_file = get_intermediate_file_path(eval_file, '_metrics', 'json')
        results_file = get_intermediate_file_path(eval_file, '_results', 'json')
        csv_file = get_intermediate_file_path(eval_file, '_acc', 'csv')
        validation_file = get_intermediate_file_path(eval_file, '_validation', 'json')
        dump(summary, metrics_file)
        dump(rows, results_file)
        dump(
            {
                'repository': REPOSITORY,
                'revision': self.revision,
                'dataset_manifest': self.dataset_manifest,
                'selected_ids': self.sample_ids,
                'subsets': self.validation['subsets'],
                'excluded': self.excluded,
            },
            validation_file,
        )
        csv_rows = [{'level': 'overall', 'name': 'AgentVQA', **summary['overall']}]
        csv_rows.extend({'level': 'domain', 'name': name, **value} for name, value in domains.items())
        csv_rows.extend({'level': 'subset', 'name': name, **value} for name, value in subsets.items())
        dump(pd.DataFrame(csv_rows), csv_file)
        flat = {}
        for prefix, values in (
            ('overall', {'AgentVQA': summary['overall']}),
            ('domain', domains),
            ('subset', subsets),
        ):
            for name, value in values.items():
                key = prefix if prefix == 'overall' else f'{prefix}|{name}'
                flat[f'{key}|accuracy'] = value['accuracy']
                flat[f'{key}|coverage'] = value['coverage']
        return {**summary, **flat}
