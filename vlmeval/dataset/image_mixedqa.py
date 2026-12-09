import os
import os.path as osp
import re
import string
import urllib.parse
import warnings

import pandas as pd

from .image_base import ImageBaseDataset
from .utils import DEBUG_MESSAGE
from ..smp import *  # noqa: F401,F403
from ..api.plan_bench import PlanBenchOpenAIWrapper
from ..utils import track_progress_rich


PLAN_BENCH_DATASET = 'Plan-Bench'
PLAN_BENCH_TOTAL = 699
PLAN_BENCH_SINGLE = 183
PLAN_BENCH_OPEN = 516
PLAN_BENCH_SUBTASKS = 16
PLAN_BENCH_HINTS = 486
PLAN_BENCH_IMAGES = 3007
PLAN_BENCH_CATEGORY_COUNTS = {'observation': 259, 'temporal': 210, 'planning': 230}
PLAN_BENCH_INDEXES = {str(index) for index in range(1, PLAN_BENCH_TOTAL + 1)}
PLAN_BENCH_REVISION = '4e1f0c8bdbc28179ea11aaaec1b71512bd0313da'
PLAN_BENCH_RAW_ROOT = (
    f'https://raw.githubusercontent.com/MinneFeng/Plan-Bench/{PLAN_BENCH_REVISION}'
)
PLAN_BENCH_METADATA_URL = f'{PLAN_BENCH_RAW_ROOT}/questions.tsv'


class PlanBenchMessages(list):
    """Prompt messages carrying the stable logical call ID for the request."""

    def __init__(self, messages, call_id):
        super().__init__(messages)
        self.plan_bench_call_id = call_id


def plan_bench_call_id(sample_id, stage, subcall, evaluation_round=0):
    return f'plan-bench:{sample_id}:{stage}:{evaluation_round}:{subcall}'


def plan_bench_can_infer_option(answer, choices):
    """Pinned Plan-Bench option parser, without the target revision's verbose regex."""
    verbose = os.environ.get('VERBOSE', 0)
    if 'Failed to obtain answer via API' in answer:
        return False

    reject_to_answer = [
        "Sorry, I can't help with images of people yet.",
        "I can't process this file.",
        "I'm sorry, but without the image provided",
        'Cannot determine the answer',
    ]
    for err in reject_to_answer:
        if err in answer:
            return 'Z'

    def count_choice(splits, choices, prefix='', suffix=''):
        return sum(1 for choice in choices if prefix + choice + suffix in splits)

    answer_mod = str(answer)
    for char in '.()[],:;!*#{}':
        answer_mod = answer_mod.replace(char, ' ')

    splits = [part.strip() for part in answer_mod.split()]
    count = count_choice(splits, choices)
    if count == 1:
        for choice in choices:
            if 'A' in splits and len(splits) > 3 and verbose:
                return False
            if choice in splits and splits.index(choice) > (len(splits) - 5):
                return choice
    elif count == 0 and count_choice(splits, {'Z', ''}) == 1:
        return 'Z'
    return False


def plan_bench_can_infer_text(answer, choices):
    answer = str(answer).lower()
    if len(answer) > 2 * sum(len(str(value)) for value in choices.values()):
        return False
    assert isinstance(choices, dict)
    for key in choices:
        assert key in string.ascii_uppercase
        choices[key] = str(choices[key]).lower()
    candidates = []
    for key in choices:
        if choices[key] in answer:
            candidates.append(key)
    if len(candidates) == 1:
        return candidates[0]
    return False


def plan_bench_can_infer(answer, choices):
    answer = str(answer)
    option = plan_bench_can_infer_option(answer, choices)
    return option if option else plan_bench_can_infer_text(answer, choices)


def split_mixedqa_paths(value):
    paths = toliststr(value)
    if len(paths) == 1 and isinstance(paths[0], str):
        text = paths[0].strip()
        if ',' in text and not text.startswith('['):
            paths = [x.strip() for x in text.split(',') if x.strip()]
    return paths


def is_mixedqa_path_metadata(value):
    """Whether a legacy `image` value is a path string rather than base64 data."""
    if not isinstance(value, str):
        return False
    text = value.strip().lower()
    if not text or text.startswith('data:image'):
        return False
    has_image_suffix = any(suffix in text for suffix in ('.png', '.jpg', '.jpeg', '.webp', '.bmp'))
    return has_image_suffix and ('/' in text or '\\' in text)


def normalize_mixedqa_open_answer(answer):
    answer = str(answer).strip().lower()
    answer = re.sub(r'\s+', ' ', answer)
    answer = re.sub(r'\s*;\s*', '; ', answer)
    answer = re.sub(r'\s*\|\s*', ' | ', answer)
    return answer.rstrip('.')


def normalize_mixedqa_choice_answer(answer, choices):
    valid = set(choices)
    compact = re.sub(r'[^A-Z]', '', str(answer).upper())
    if not compact or not set(compact).issubset(valid) or len(set(compact)) != len(compact):
        return False
    return ''.join(sorted(compact))


def build_mixedqa_choices(item):
    choices = {}
    for cand in string.ascii_uppercase:
        if cand not in item:
            continue
        value = item[cand]
        try:
            missing = pd.isna(value)
        except (TypeError, ValueError):
            missing = False
        if not missing and not (isinstance(value, str) and not value.strip()):
            choices[cand] = value
    return choices


def build_mixedqa_option_str(choices):
    return '\n'.join([f'{k}. {v}' for k, v in choices.items()])


def is_mixedqa_option_image(path):
    """Whether an image filename explicitly identifies it as a candidate image."""
    filename = osp.basename(str(path).replace('\\', '/'))
    return re.search(r'(?i)(?:^|[_-])(?:option|candidate)[_-][A-Z](?:[_\-.]|$)', filename) is not None


def split_mixedqa_text_list(value):
    """Parse optional TSV metadata containing a JSON list of short text descriptions."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(x).strip() for x in value if str(x).strip()]
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass

    text = str(value).strip()
    if not text:
        return []

    try:
        parsed = json_loads_safe(text)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except (TypeError, ValueError):
        pass

    if '||' in text:
        return [x.strip() for x in text.split('||') if x.strip()]
    return [text]


def json_loads_safe(text):
    import json
    return json.loads(text)


def infer_mixedqa_view_name(path):
    """Infer an orthographic view label from a canonical GameBench filename."""
    filename = osp.basename(str(path).replace('\\', '/')).lower()
    match = re.search(r'_(top|front|right|left|bottom|back)_(?:base|question)\.(?:png|jpg|jpeg|webp|bmp)$', filename)
    if not match:
        match = re.search(r'_(top|front|right|left|bottom|back)_base\.(?:png|jpg|jpeg|webp|bmp)$', filename)
    return match.group(1).title() if match else None


def infer_mixedqa_question_image_roles(line, question_paths):
    """Return one description per question/reference image when metadata supplies it."""
    explicit = split_mixedqa_text_list(line.get('question_image_roles', '')) if line is not None else []
    if len(explicit) == len(question_paths):
        return explicit

    subfield = str(line.get('subfield', '')).strip().lower() if line is not None else ''

    if subfield == 'rolling_cube' and len(question_paths) == 2:
        return [
            'Board and ordered roll path from the Start cell S to the End cell E.',
            "Cube's initial 3x3 sticker layouts on the six world-facing sides before the first roll.",
        ]

    if subfield == 'cylinder_coloring' and len(question_paths) >= 2:
        roles = []
        for path in question_paths:
            view_name = infer_mixedqa_view_name(path)
            if not view_name:
                return []
            roles.append(f'{view_name} view of the same cylinder model.')
        return roles

    if subfield == 'hidden_object' and len(question_paths) == 2:
        return [
            'Annotated question image showing the labeled query region(s).',
            'Clean view of the same underlying scene without the region overlay.',
        ]

    return []


def infer_mixedqa_question_image_note(line, question_paths):
    """Return an optional relation/instruction spanning the question images."""
    if line is not None:
        value = line.get('question_image_note', '')
        try:
            missing = pd.isna(value)
        except (TypeError, ValueError):
            missing = False
        if not missing and str(value).strip():
            return str(value).strip()

    subfield = str(line.get('subfield', '')).strip().lower() if line is not None else ''

    if subfield == 'rolling_cube' and len(question_paths) == 2:
        return 'Use Image 2 as the initial cube state and execute the numbered roll sequence shown in Image 1.'

    if subfield == 'cylinder_coloring' and len(question_paths) >= 2:
        return 'Use the given orthographic views together to infer the requested missing view.'

    if subfield == 'hidden_object' and len(question_paths) == 2:
        return (
            'The two images depict the same scene; use the annotated image for region boundaries '
            'and do not count the same animal twice.'
        )

    return ''


def build_mixedqa_extractor_prompt(question, options, prediction, question_type):
    if question_type in ['multiple_choice', 'single_or_multiple_choice']:
        tmpl = (
            'You are an answer extractor for a visual benchmark.\n'
            'The question may have one or more correct options.\n'
            'Given the question, options, and a model response, extract the final selected option letters.\n'
            'Use the final answer when it appears in forms like boxed{{}}, <answer>, "final answer", or "answer is".\n'
            'Ignore earlier reasoning that mentions other options.\n'
            'If the response gives option content instead of letters, map it to matching option letters.\n'
            'Output only the uppercase option letters with no spaces, commas, or explanation, such as A, AC, or BCD.\n'
            'If no unique valid option set can be extracted, output Z.\n\n'
            'Question:\n{}\n\nOptions:\n{}\n\nModel response:\n{}\n\nOutput:'
        )
    else:
        tmpl = (
            'You are an answer extractor for a visual benchmark.\n'
            'The question has exactly one correct option.\n'
            'Given the question, options, and a model response, extract the final selected option letter.\n'
            'Use the final answer when it appears in forms like boxed{{}}, <answer>, "final answer", or "answer is".\n'
            'Ignore earlier reasoning that mentions other options.\n'
            'If the response gives option content instead of a letter, map it to the matching option letter.\n'
            'Output only one uppercase option letter, such as A, B, C, or D.\n'
            'If no unique valid option can be extracted, output Z.\n\n'
            'Question:\n{}\n\nOptions:\n{}\n\nModel response:\n{}\n\nOutput:'
        )
    return tmpl.format(question, options, prediction)


def is_effective_answer_hint(value):
    """True only for the 486 annotated, non-placeholder answer hints."""
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return bool(text) and text.lower() != 'none'


def build_mixedqa_open_judge_prompt(question, reference, prediction, answer_hint=None):
    tmpl = (
        'You are a strict judge for a visual benchmark.\n'
        'First extract the model response final answer; ignore reasoning, failed attempts, and explanations.\n'
        'Then decide whether the final answer is equivalent to the reference answer.\n'
        'Be tolerant of harmless formatting differences such as JSON vs text, whitespace, punctuation, and capitalization.\n'
        'Be strict about required content: numbers, colors, coordinates, order, paths, moves, board states, and fields must match.\n'
        'Do not solve the task yourself. Do not give partial credit.\n'
        'If the final answer misses, adds, reorders, or changes any required item, it is incorrect.\n'
        'If an answer hint is provided, alternatives or equivalence conditions explicitly named in the answer hint are acceptable.\n'
        'Output only Correct or Incorrect.\n\n'
        'Question:\n{}\n\nReference answer:\n{}\n'
    )
    if is_effective_answer_hint(answer_hint):
        tmpl += '\nAnswer hint:\n{}\n'
    tmpl += '\nModel response:\n{}\n\nJudgement:'
    if is_effective_answer_hint(answer_hint):
        return tmpl.format(question, reference, str(answer_hint).strip(), prediction)
    return tmpl.format(question, reference, prediction)


def _sanitize_result_token(value):
    token = re.sub(r'[^A-Za-z0-9_.-]+', '-', str(value)).strip('-')
    return token or 'judge'


def load_plan_bench_prediction_table(path):
    suffix = str(path).rsplit('.', 1)[-1].lower()
    if suffix == 'tsv':
        return pd.read_csv(path, sep='\t')
    if suffix == 'csv':
        return pd.read_csv(path)
    if suffix == 'xlsx':
        return pd.read_excel(path)
    return load(path)


class ImageMixedQADataset(ImageBaseDataset):
    TYPE = 'MixQA'
    DATASET_URL = {
        PLAN_BENCH_DATASET: PLAN_BENCH_METADATA_URL,
    }
    DATASET_MD5 = {
        PLAN_BENCH_DATASET: None,
    }
    DEFAULT_JUDGE_MODEL = 'deepseek-v4-flash'
    force_use_dataset_prompt = True

    def __init__(self, dataset=PLAN_BENCH_DATASET, skip_noimg=True, index_subset=None):
        self.index_subset = None
        super().__init__(dataset=dataset, skip_noimg=skip_noimg)
        if index_subset is not None:
            self.index_subset = [str(x) for x in index_subset]
            if not self.index_subset:
                raise ValueError('index_subset must not be empty when provided')
            available = {str(x) for x in self.data['index']}
            missing = [x for x in self.index_subset if x not in available]
            if missing:
                raise ValueError(f'Requested Plan-Bench indices are absent from the dataset: {missing[:10]}')
            order = {value: position for position, value in enumerate(self.index_subset)}
            selected = self.data[self.data['index'].astype(str).isin(order)].copy()
            selected['__plan_bench_order'] = selected['index'].astype(str).map(order)
            selected = selected.sort_values('__plan_bench_order').drop(columns='__plan_bench_order')
            self.data = selected.reset_index(drop=True)

    def load_data(self, dataset):
        dataset_url = self.DATASET_URL.get(dataset)
        if not dataset_url:
            raise RuntimeError(f'Plan-Bench metadata source is not configured for {dataset}.')
        data = self.prepare_tsv(dataset_url, self.DATASET_MD5.get(dataset))
        self.data_dir = osp.dirname(self.data_path)

        # Some legacy TSVs retain an `image` column containing path metadata while
        # `image_path` already carries canonical paths. ImageBaseDataset treats
        # `image` as base64, so drop it only when every non-null value is path-like.
        if 'image' in data and 'image_path' in data:
            image_values = data['image'].dropna()
            if len(image_values) and all(is_mixedqa_path_metadata(value) for value in image_values):
                data = data.drop(columns=['image'])
        data = self.normalize_data_paths(data, self.data_dir)
        self.download_missing_images(data, self.data_dir)
        validate_plan_bench_metadata(
            data,
            data_dir=self.data_dir,
            check_images=True,
            require_full=True,
        )
        return data

    @staticmethod
    def download_missing_images(data, data_dir):
        """Download each referenced Plan-Bench JPEG from the pinned revision."""
        root = osp.abspath(data_dir)
        for value in data['question_image']:
            for reference in split_mixedqa_paths(value):
                relative = str(reference).replace('\\', '/').strip()
                if not re.match(r'^image/\d+(?:_\d+)?\.jpg$', relative):
                    raise ValueError(f'Refusing unexpected Plan-Bench image reference: {relative!r}')
                destination = osp.abspath(osp.join(root, relative))
                if not destination.startswith(root + os.sep):
                    raise RuntimeError(f'Refusing to acquire an image outside {root}: {relative}')
                if osp.isfile(destination):
                    continue
                os.makedirs(osp.dirname(destination), exist_ok=True)
                url = f'{PLAN_BENCH_RAW_ROOT}/{urllib.parse.quote(relative, safe="/")}'
                download_file(url, destination)

    @staticmethod
    def normalize_data_paths(data, data_dir):
        if 'image_path' not in data and 'question_image' in data:
            image_paths = []
            for value in data['question_image']:
                paths = []
                for path in split_mixedqa_paths(value):
                    path = str(path).replace('\\', '/').strip()
                    if osp.isabs(path) or re.match(r'^[A-Za-z]:/', path):
                        paths.append(path)
                    else:
                        paths.append(osp.abspath(osp.join(data_dir, path)).replace('\\', '/'))
                image_paths.append(paths[0] if len(paths) == 1 else paths)
            data['image_path'] = image_paths

        if 'image_path' in data:
            fixed = []
            for value in data['image_path']:
                paths = []
                for path in split_mixedqa_paths(value):
                    path = str(path).replace('\\', '/').strip()
                    if osp.isabs(path) or re.match(r'^[A-Za-z]:/', path):
                        paths.append(path)
                    else:
                        paths.append(osp.abspath(osp.join(data_dir, path)).replace('\\', '/'))
                fixed.append(paths[0] if len(paths) == 1 else paths)
            data['image_path'] = fixed

        return data

    @staticmethod
    def infer_question_type(line, has_options):
        question_type = str(line.get('question_type', '')).strip().lower()
        aliases = {
            'single': 'single_choice',
            'single-choice': 'single_choice',
            'multiple': 'multiple_choice',
            'multi_choice': 'multiple_choice',
            'multi-choice': 'multiple_choice',
            'single_or_multiple_choice': 'multiple_choice',
            'open_ended': 'open',
            'open-ended': 'open',
            'free_form': 'open',
        }
        question_type = aliases.get(question_type, question_type)
        if question_type:
            return question_type
        answer = str(line.get('GT', line.get('answer', ''))).strip()
        if has_options and re.search(r'[A-Z]\s*,\s*[A-Z]', answer.upper()):
            return 'multiple_choice'
        if has_options:
            return 'single_choice'
        return 'open'

    @staticmethod
    def answer_instruction(question_type, has_options):
        base = (
            'Answer directly. Do not explain your reasoning.\n'
            'For single-choice questions, answer with one option letter only, such as A.\n'
            'For multiple-answer questions, answer with all correct option letters separated by commas, such as A,C,E.\n'
            'For open questions, follow the required answer format exactly.\n'
        )
        if question_type == 'single_choice':
            return base + 'This is a single-choice question. Return one option letter only.\n'
        if question_type in ['multiple_choice', 'single_or_multiple_choice']:
            return (
                base
                + 'This is a multiple-answer question. Select all correct options. '
                'There may be more than one correct answer. Return option letters only, separated by commas.\n'
            )
        if question_type == 'open':
            return base + 'This is an open question. Return only the requested structured answer.\n'
        if has_options:
            return base + 'Return only the option letter(s) in the required format.\n'
        return base + 'Return only the final answer in the required format.\n'

    @staticmethod
    def image_instruction(image_paths, choices, line=None):
        paths = image_paths if isinstance(image_paths, list) else [image_paths]
        if not paths:
            return ''

        option_letters = list(choices.keys())
        option_flags = [is_mixedqa_option_image(path) for path in paths]
        option_count = len(option_letters)
        option_start = None

        if option_count:
            marked_indices = [idx for idx, marked in enumerate(option_flags) if marked]
            if len(marked_indices) == option_count:
                candidate_start = len(paths) - option_count
                if marked_indices == list(range(candidate_start, len(paths))):
                    option_start = candidate_start
            elif not marked_indices and len(paths) == option_count + 1:
                # Backward compatibility for legacy one-base-plus-options data.
                option_start = 1

        question_count = option_start if option_start is not None else len(paths)
        question_paths = paths[:question_count]
        roles = infer_mixedqa_question_image_roles(line, question_paths)
        relation_note = infer_mixedqa_question_image_note(line, question_paths)

        # Preserve the historical no-extra-text behavior for a plain single-image
        # open question unless explicit multi-image/option semantics need describing.
        if len(paths) == 1 and not roles and not relation_note:
            return ''

        lines = []

        if question_count == 1:
            if roles:
                lines.append(f'Image 1: {roles[0]}')
            elif option_start is not None:
                lines.append('Image 1 is the main question image.')
        elif question_count > 1:
            lines.append(f'Images 1-{question_count} are question/reference images.')
            if len(roles) == question_count:
                for idx, role in enumerate(roles, start=1):
                    lines.append(f'Image {idx}: {role}')
            else:
                lines.append('Use all question/reference images together in the order provided.')
            # Even with explicit roles, make the multi-image contract explicit.
            if len(roles) == question_count:
                lines.append('Use all question/reference images together in the order provided.')

        if relation_note:
            lines.append(relation_note)

        if option_start is None:
            if option_letters:
                lines.append('The answer options are the text options listed above, not image numbers.')
        else:
            for offset, letter in enumerate(option_letters):
                lines.append(f'Image {option_start + offset + 1} is option {letter}.')
            first_option_image = option_start + 1
            lines.append(
                f'If the correct candidate is Image {first_option_image}, '
                f'answer {option_letters[0]}, not {first_option_image}.'
            )
            lines.append('Answer with option letters only, not image numbers.')

        return '\n'.join(lines) + '\n'

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]

        if self.meta_only:
            tgt_path = toliststr(line['image_path'])
        else:
            tgt_path = self.dump_image(line)

        question = line['question']
        options = build_mixedqa_choices(line)
        question_type = self.infer_question_type(line, has_options=bool(options))

        prompt = ''
        hint = line['hint'] if ('hint' in line and not pd.isna(line['hint'])) else None
        if hint is not None:
            prompt += f'Hint: {hint}\n'
        prompt += f'Question: {question}\n'
        if options:
            prompt += 'Options:\n'
            for key, item in options.items():
                prompt += f'{key}. {item}\n'
        prompt += self.image_instruction(tgt_path, options, line=line)
        prompt += self.answer_instruction(question_type, has_options=bool(options))

        msgs = []
        if isinstance(tgt_path, list):
            msgs.extend([dict(type='image', value=p) for p in tgt_path])
        else:
            msgs = [dict(type='image', value=tgt_path)]
        msgs.append(dict(type='text', value=prompt))
        return PlanBenchMessages(msgs, plan_bench_call_id(line['index'], 'prediction', 0))

    def build_judge_model(self, **judge_kwargs):
        model = judge_kwargs.pop('model', None) or self.DEFAULT_JUDGE_MODEL
        if not isinstance(model, str) or not model:
            raise RuntimeError('Plan-Bench requires an explicit non-empty judge model; refusing to fall back.')
        name_str = _sanitize_result_token(model)
        if model == 'exact_matching':
            return None, 'exact_matching'

        judge_kwargs.pop('nproc', None)
        judge_kwargs.pop('use_vllm', None)
        judge_kwargs.pop('use_verifier', None)

        if model == 'deepseek-v4-flash':
            key = judge_kwargs.get('key') or os.environ.get('DEEPSEEK_API_KEY')
            if not key:
                raise RuntimeError(
                    'Plan-Bench requires a configured DeepSeek-V4-Flash judge; '
                    'DEEPSEEK_API_KEY or an explicit judge key is missing.'
                )
            judge_kwargs.setdefault('key', key)
            judge_kwargs.setdefault('api_base', 'https://api.deepseek.com/chat/completions')
            judge_kwargs.setdefault('reasoning_effort', 'high')
            judge_kwargs.setdefault('extra_body', {'thinking': {'type': 'enabled'}})

        judge = PlanBenchOpenAIWrapper(model, **judge_kwargs)
        if judge is None or not judge.working():
            warnings.warn(DEBUG_MESSAGE)
            raise RuntimeError(
                'Plan-Bench judge initialization or endpoint check failed; aborting instead of '
                'falling back to exact matching.'
            )
        return judge, name_str

    @staticmethod
    def _judge_text(model, response):
        text = str(response).strip()
        fail_msg = str(getattr(model, 'fail_msg', 'Failed to obtain answer via API.')).strip()
        if text == fail_msg:
            raise RuntimeError(f'Plan-Bench judge call failed: {text}')
        return text

    def extract_choice_answer(self, model, item, question_type):
        choices = build_mixedqa_choices(item)
        if question_type in ['multiple_choice', 'single_or_multiple_choice']:
            ret = normalize_mixedqa_choice_answer(item['prediction'], choices)
        else:
            ret = plan_bench_can_infer(item['prediction'], choices)
        if ret:
            return ret, item['prediction']
        if model is None:
            return 'Z', 'Failed in Prefetch, no judge-based answer matching under exact_matching policy.'

        prompt = build_mixedqa_extractor_prompt(
            item['question'], build_mixedqa_option_str(choices), item['prediction'], question_type
        )
        for attempt in range(3):
            call_id = plan_bench_call_id(item['index'], 'extract', attempt)
            ans = self._judge_text(model, model.generate(prompt, call_id=call_id))
            if question_type in ['multiple_choice', 'single_or_multiple_choice']:
                ret = normalize_mixedqa_choice_answer(ans, choices)
            else:
                ret = plan_bench_can_infer(ans, choices)
            if ret:
                return ret, ans
        return 'Z', 'Failed to extract a valid option.'

    def eval_item(self, model, item):
        choices = build_mixedqa_choices(item)
        question_type = self.infer_question_type(item, has_options=bool(choices))

        if question_type == 'open':
            pred = normalize_mixedqa_open_answer(item['prediction'])
            gt = normalize_mixedqa_open_answer(item['GT'])
            if pred == gt:
                return dict(hit=1, log=f'Normalized prediction: {pred}; normalized answer: {gt}. ')
            if model is None:
                return dict(hit=0, log=f'Normalized prediction: {pred}; normalized answer: {gt}. ')
            prompt = build_mixedqa_open_judge_prompt(
                item['question'], item['GT'], item['prediction'], item.get('answer_hint')
            )
            call_id = plan_bench_call_id(item['index'], 'judge', 0)
            judgement = self._judge_text(model, model.generate(prompt, call_id=call_id))
            hit = int(judgement.lower().startswith('correct'))
            return dict(hit=hit, log=f'Judge: {judgement}. Normalized prediction: {pred}; normalized answer: {gt}. ')

        opt, match_log = self.extract_choice_answer(model, item, question_type)
        if question_type in ['multiple_choice', 'single_or_multiple_choice']:
            gt = normalize_mixedqa_choice_answer(item['GT'], choices)
            pred = normalize_mixedqa_choice_answer(opt, choices)
            hit = int(bool(gt) and gt == pred)
        else:
            hit = int(opt == item['GT'])
        return dict(hit=hit, log=f'Match Log: {match_log}. ')

    def evaluate(self, eval_file, **judge_kwargs):
        nproc = judge_kwargs.pop('nproc', 4)
        model, name_str = self.build_judge_model(**judge_kwargs)

        data = load_plan_bench_prediction_table(eval_file)
        data['index'] = [str(x) for x in data['index']]
        data = data.sort_values(by='index')
        data['prediction'] = [str(x) for x in data['prediction']]
        for k in data.keys():
            data[k.lower() if k not in list(string.ascii_uppercase) else k] = data.pop(k)

        meta = self.data
        validate_plan_bench_metadata(
            meta,
            data_dir=getattr(self, 'data_dir', None),
            check_images=True,
            require_full=False,
        )
        answer_map = {str(i): c for i, c in zip(meta['index'], meta['answer'])}
        predicted_indices = [str(x) for x in data['index']]
        if len(predicted_indices) != len(set(predicted_indices)):
            raise RuntimeError('Plan-Bench predictions contain duplicate indices; refusing to score.')
        expected_indices = [str(x) for x in meta['index']]
        if len(predicted_indices) != len(expected_indices):
            raise RuntimeError(
                f'Plan-Bench predictions have {len(predicted_indices)} rows for an explicit '
                f'evaluated scope of {len(expected_indices)}.'
            )
        predicted_set = set(predicted_indices)
        missing = [idx for idx in expected_indices if idx not in predicted_set]
        if missing:
            raise RuntimeError(
                f'Plan-Bench predictions are missing {len(missing)} expected indices; '
                'the denominator cannot be shrunk silently.'
            )
        unexpected = [idx for idx in predicted_indices if idx not in answer_map]
        if unexpected:
            raise RuntimeError(
                f'Plan-Bench predictions contain {len(unexpected)} indices outside the evaluated scope.'
            )
        if predicted_set != {str(x) for x in meta['index']}:
            raise RuntimeError('Plan-Bench prediction indices do not match the explicit evaluated scope.')
        if len(data) == 0:
            raise RuntimeError('Plan-Bench evaluation has zero valid rows and is explicitly unscorable.')
        data = data[data['index'].isin(answer_map)]
        data['GT'] = [answer_map[idx] for idx in data['index']]

        result_file = get_intermediate_file_path(eval_file, f'_{name_str}_result', 'pkl')
        result = load(result_file) if osp.exists(result_file) else {}
        pending = [item for item in data.to_dict('records') if item['index'] not in result]
        if pending:
            def eval_one(**item):
                return self.eval_item(model, item)

            track_progress_rich(
                eval_one,
                pending,
                nproc=nproc,
                keys=[item['index'] for item in pending],
                save=result_file,
            )
            result = load(result_file) if osp.exists(result_file) else {}
        missing_results = [idx for idx in data['index'] if idx not in result]
        if missing_results:
            raise RuntimeError(f'Plan-Bench evaluation did not produce results for {len(missing_results)} rows.')

        data['hit'] = [int(result[i]['hit']) for i in data['index']]
        data['log'] = [result[i]['log'] for i in data['index']]
        if 'GT' in data:
            data.pop('GT')

        eval_record = get_intermediate_file_path(eval_file, f'_{name_str}_result')
        dump(data, eval_record)

        from .utils.multiple_choice import report_acc
        acc = report_acc(data)
        score_file = get_intermediate_file_path(eval_file, '_acc', 'csv')
        dump(acc, score_file)
        return acc


def validate_plan_bench_metadata(data, data_dir=None, check_images=True, require_full=True):
    """Validate the frozen Plan-Bench metadata before scoring.

    `require_full=False` keeps structural checks for small subsets/fixtures while
    skipping the benchmark-wide count assertions.
    """
    required = ['index', 'question', 'question_type', 'answer', 'answer_hint', 'category', 'category_2', 'question_image']
    for column in required:
        assert column in data.columns, f'Plan-Bench metadata is missing required column `{column}`'

    indices = [str(x) for x in data['index']]
    assert len(indices) == len(set(indices)), 'Plan-Bench indices must be unique'

    if require_full:
        assert len(data) == PLAN_BENCH_TOTAL, f'Plan-Bench must have {PLAN_BENCH_TOTAL} rows, found {len(data)}'
        assert set(indices) == PLAN_BENCH_INDEXES, 'Plan-Bench must contain exactly the frozen indices 1 through 699'

    question_types = [str(x).strip().lower() for x in data['question_type']]
    invalid_types = sorted(set(question_types) - {'single', 'open'})
    assert not invalid_types, f'Unexpected Plan-Bench question_type values: {invalid_types}'

    for offset, row in data.reset_index(drop=True).iterrows():
        paths = split_mixedqa_paths(row['question_image'])
        assert 1 <= len(paths) <= 16, f'Plan-Bench row {row["index"]} must reference 1-16 images'
        for path in paths:
            text = str(path).replace('\\', '/').strip()
            if require_full:
                assert re.match(r'^image/\d+(?:_\d+)?\.jpg$', text), f'Unexpected image reference {text!r}'

        choices = build_mixedqa_choices(row)
        if question_types[offset] == 'open':
            assert not choices, f'Open Plan-Bench row {row["index"]} must not carry options'
        else:
            assert set(choices) == set('ABCD'), f'Single-choice Plan-Bench row {row["index"]} must carry A-D'

        if check_images:
            if 'image_path' in row.index:
                resolved = split_mixedqa_paths(row['image_path'])
            else:
                assert data_dir is not None, 'data_dir is required to resolve image references'
                resolved = [
                    p if osp.isabs(str(p)) else osp.join(data_dir, str(p).replace('\\', '/'))
                    for p in paths
                ]
            for image_path in resolved:
                assert osp.isfile(image_path), f'Missing Plan-Bench image: {image_path}'
                assert os.access(image_path, os.R_OK), f'Unreadable Plan-Bench image: {image_path}'
                with open(image_path, 'rb') as fin:
                    magic = fin.read(2)
                assert magic == b'\xff\xd8', f'Plan-Bench image is not a JPEG: {image_path}'

    if not require_full:
        return

    assert question_types.count('single') == PLAN_BENCH_SINGLE
    assert question_types.count('open') == PLAN_BENCH_OPEN

    category_counts = {str(k): int(v) for k, v in data['category'].value_counts().items()}
    assert category_counts == PLAN_BENCH_CATEGORY_COUNTS, f'Unexpected category counts: {category_counts}'
    assert data['category_2'].nunique() == PLAN_BENCH_SUBTASKS
    assert data['category_2'].notna().all()

    open_mask = [q == 'open' for q in question_types]
    hint_flags = [is_effective_answer_hint(value) for value in data['answer_hint']]
    assert sum(hint_flags) == PLAN_BENCH_HINTS
    assert all(flag == is_open for flag, is_open in zip(hint_flags, open_mask) if flag), \
        'All answer hints must belong to open questions'

    distinct_images = set()
    for value in data['question_image']:
        for path in split_mixedqa_paths(value):
            distinct_images.add(str(path).replace('\\', '/').strip())
    assert len(distinct_images) == PLAN_BENCH_IMAGES, \
        f'Plan-Bench must reference {PLAN_BENCH_IMAGES} images, found {len(distinct_images)}'
