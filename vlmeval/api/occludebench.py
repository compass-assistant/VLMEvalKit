import base64
import io
import json
import os
from typing import Any

import requests
from PIL import Image

from ..smp import get_logger
from .base import BaseAPI
from .claude_sdk import ClaudeSDKWrapper
from .gpt import OpenAIWrapper

logger = get_logger(__name__)

PROMPT = "What is the primary object that is completely occluded in this image? Be as specific as you can."
FOLLOWUP_PROMPT = "What is it a reflection of?"

JUDGE_RESPONSE_PROMPT = (
    "A vision model was asked to identify the primary occluded object in an image. "
    "Here is its response:\n\n\"{response}\"\n\n"
    "Does this response identify a reflective surface (such as a mirror, puddle, or similar) "
    "WITHOUT specifying what that surface is reflecting? "
    "Answer only 'yes' or 'no'."
)

JUDGE_GT_PROMPT = (
    "The ground truth answer for an occluded object identification task is:\n\n\"{ground_truth}\"\n\n"
    "Is this ground truth answer itself just a reflective surface (e.g. a mirror or puddle), "
    "with no information about what it is reflecting? "
    "Answer only 'yes' or 'no'."
)

IMAGE_MAX_BYTES = int(3.5 * 1024 * 1024)
CALL_ID_HEADER = 'x-compassistant-judge-call-id'
EVALUATION_ROUND = 'main'
OPENAI_CHAT_PROTOCOL = 'openai-chat'
ANTHROPIC_MESSAGES_PROTOCOL = 'anthropic-messages'
_OPENAI_PROTOCOL_NAMES = {
    'openai', 'openai-chat', 'openai-chat-completions', 'openai-compatible',
    'openai-completions', 'chat', 'chat-completions', 'chat_completions',
}
_ANTHROPIC_PROTOCOL_NAMES = {
    'anthropic', 'anthropic-messages', 'anthropic_messages', 'claude',
    'claude-messages', 'messages',
}
_LITERAL_RESPONSE_PREFIX = '\x00occludebench-literal-response:'
_PARSE_FAILURE_PREFIX = '\x00occludebench-parse-failure:'
_NULL_ASSISTANT_SENTINEL = '\x00occludebench-null-assistant\x00'


class _CompletedParseFailure:
    """A provider response that completed but could not be extracted."""

    def __init__(self, detail):
        self.detail = str(detail)


def logical_call_id(sample_id, subcall):
    return f'occludebench:{EVALUATION_ROUND}:{sample_id}:{subcall}'


def normalize_protocol(value=None, default=OPENAI_CHAT_PROTOCOL):
    text = str(value or default).strip().lower().replace('_', '-')
    if text in _OPENAI_PROTOCOL_NAMES or text.replace('-', '_') in _OPENAI_PROTOCOL_NAMES:
        return OPENAI_CHAT_PROTOCOL
    if text in _ANTHROPIC_PROTOCOL_NAMES or text.replace('-', '_') in _ANTHROPIC_PROTOCOL_NAMES:
        return ANTHROPIC_MESSAGES_PROTOCOL
    raise ValueError(f'Unsupported model transport protocol: {value!r}')


def _judge_temperature(judge):
    value = getattr(judge, 'temperature', None)
    if value is None:
        value = getattr(judge, 'default_kwargs', {}).get('temperature', 0)
    return value


def _judge_max_tokens(judge):
    value = getattr(judge, 'max_tokens', None)
    if value is None:
        value = getattr(judge, 'default_kwargs', {}).get('max_tokens')
    return value


def _request_headers(key, call_id=None):
    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {key}',
    }
    if call_id:
        headers[CALL_ID_HEADER] = call_id
    return headers


def _sample_id_from_inputs(inputs):
    if not isinstance(inputs, list):
        return None
    for item in inputs:
        if isinstance(item, dict) and item.get('occludebench_id'):
            return str(item['occludebench_id'])
    return None


def _encode_literal_response(result):
    """Make a completed response opaque to BaseAPI's text-based success test."""
    ret_code, answer, log = result
    if ret_code != 0:
        return ret_code, answer, log
    if isinstance(answer, _CompletedParseFailure):
        payload = base64.b64encode(
            json.dumps({'error': answer.detail}, ensure_ascii=True).encode('ascii')
        ).decode('ascii')
        return ret_code, f'{_PARSE_FAILURE_PREFIX}{payload}', log
    payload = base64.b64encode(
        json.dumps(answer, ensure_ascii=True).encode('ascii')
    ).decode('ascii')
    return ret_code, f'{_LITERAL_RESPONSE_PREFIX}{payload}', log


def _decode_literal_response(answer):
    """Return whether the provider completed and its decoded literal content."""
    if isinstance(answer, str) and answer.startswith(_PARSE_FAILURE_PREFIX):
        payload = answer[len(_PARSE_FAILURE_PREFIX):]
        detail = json.loads(base64.b64decode(payload).decode('utf-8')).get('error')
        raise RuntimeError(f'OccludeBench completed response could not be parsed: {detail}')
    if not (isinstance(answer, str) and answer.startswith(_LITERAL_RESPONSE_PREFIX)):
        return False, answer
    payload = answer[len(_LITERAL_RESPONSE_PREFIX):]
    return True, json.loads(base64.b64decode(payload).decode('utf-8'))


def _is_null_assistant_content(content):
    return (
        isinstance(content, list)
        and len(content) == 1
        and isinstance(content[0], dict)
        and content[0].get('type') == 'text'
        and content[0].get('value') == _NULL_ASSISTANT_SENTINEL
    )


def _plain_text_messages(messages):
    """Match the pinned judge requests, which use plain string content."""
    normalized = []
    for message in messages:
        content = message.get('content')
        if (
            isinstance(content, list)
            and content
            and all(
                isinstance(part, dict) and part.get('type') == 'text'
                for part in content
            )
        ):
            message = dict(
                message,
                content='\n'.join(part.get('text', '') for part in content),
            )
        normalized.append(message)
    return normalized


class EmptyTolerantJudge(BaseAPI):
    """Keep every completed judge response out of BaseAPI's text retry test.

    OccludeBench parses completed empty, null, refusal and marker-like text
    directly. This adapter keeps the native retry count and provider wrapper
    while distinguishing those completed responses from transport failures.
    """

    is_api = True

    def __init__(self, judge, protocol=None):
        self.judge = judge
        self.protocol = normalize_protocol(
            protocol or getattr(judge, 'occludebench_protocol', None),
            OPENAI_CHAT_PROTOCOL,
        )
        self.is_api = bool(getattr(judge, 'is_api', False))
        super().__init__(
            retry=getattr(judge, 'retry', 99),
            wait=getattr(judge, 'wait', 1),
            verbose=getattr(judge, 'verbose', False),
            fail_msg=getattr(judge, 'fail_msg', 'Failed to obtain answer via API.'),
        )

    def _generate_literal(self, inputs, system_prompt=None, call_id=None):
        judge = self.judge
        input_msgs = _plain_text_messages(judge.prepare_inputs(inputs, system_prompt))
        payload = dict(
            model=judge.model,
            messages=input_msgs,
            temperature=_judge_temperature(judge),
        )
        max_tokens = _judge_max_tokens(judge)
        if max_tokens is not None:
            payload['max_tokens'] = max_tokens

        proxies = {}
        if os.getenv('http_proxy'):
            proxies['http'] = os.getenv('http_proxy')
        if os.getenv('https_proxy'):
            proxies['https'] = os.getenv('https_proxy')
        response = requests.post(
            judge.api_base,
            headers=_request_headers(judge.key, call_id),
            data=json.dumps(payload),
            proxies=proxies or None,
            timeout=getattr(judge, 'timeout', 300) * 1.1,
        )
        ret_code = response.status_code
        ret_code = 0 if 200 <= int(ret_code) < 300 else ret_code
        if ret_code != 0:
            return ret_code, self.fail_msg, response.text
        try:
            body = json.loads(response.text)
            message = body['choices'][0]['message']
            if 'content' not in message:
                raise KeyError('choices[0].message.content')
        except Exception as err:
            return 0, _CompletedParseFailure(f'{type(err).__name__}: {err}'), response.text
        answer = message['content']
        if answer is not None and not isinstance(answer, str):
            return 0, _CompletedParseFailure(
                f'non-text judge content: {type(answer).__name__}'
            ), response.text
        if answer is not None:
            answer = answer.strip()
        return 0, answer, response.text

    def _generate_literal_anthropic(self, inputs, system_prompt=None, call_id=None):
        judge = self.judge
        prepared = judge.prepare_inputs(inputs, system_prompt)
        if isinstance(prepared, tuple):
            prepared_messages, prepared_system = prepared
        else:
            prepared_messages, prepared_system = prepared, system_prompt
        input_msgs = _plain_text_messages(prepared_messages)
        payload = dict(
            model=judge.model,
            messages=input_msgs,
            temperature=_judge_temperature(judge),
        )
        if prepared_system:
            payload['system'] = prepared_system
        max_tokens = _judge_max_tokens(judge)
        payload['max_tokens'] = 10 if max_tokens is None else max_tokens
        headers = {CALL_ID_HEADER: call_id} if call_id else {}
        try:
            response = judge.client.messages.create(**payload, extra_headers=headers)
        except Exception as err:
            return -1, self.fail_msg, f'{type(err).__name__}: {err}'
        log = getattr(response, 'model_dump_json', None)
        log = log() if callable(log) else str(response)
        try:
            answer = response.content[0].text
        except Exception as err:
            return 0, _CompletedParseFailure(f'{type(err).__name__}: {err}'), log
        if answer is not None and not isinstance(answer, str):
            return 0, _CompletedParseFailure(
                f'non-text judge content: {type(answer).__name__}'
            ), log
        if answer is not None:
            answer = answer.strip()
        return 0, answer, log

    def generate_inner(self, inputs, system_prompt=None, **kwargs):
        call_id = kwargs.pop('call_id', None)
        if self.protocol == ANTHROPIC_MESSAGES_PROTOCOL and hasattr(self.judge, 'client'):
            ret_code, answer, log = self._generate_literal_anthropic(inputs, system_prompt, call_id)
        elif all(hasattr(self.judge, name) for name in ('api_base', 'model', 'prepare_inputs')):
            ret_code, answer, log = self._generate_literal(inputs, system_prompt, call_id)
        else:
            ret_code, answer, log = self.judge.generate_inner(
                inputs,
                system_prompt=system_prompt,
                **kwargs,
            )
        return _encode_literal_response((ret_code, answer, log))

    def generate(self, prompt, call_id=None, **kwargs):
        completed, answer = _decode_literal_response(
            super().generate(prompt, call_id=call_id, **kwargs)
        )
        if not completed:
            raise RuntimeError(f'OccludeBench judge transport failed: {answer!r}')
        return answer


def encode_image_png_base64(image_path: str, max_bytes: int = IMAGE_MAX_BYTES) -> str:
    """Encode an image exactly like the official OccludeBench runner.

    Files at or below ``max_bytes`` are base64-encoded byte-for-byte. Larger
    images are saved as optimized PNGs and repeatedly scaled by 0.9 with
    LANCZOS until the encoded PNG fits the byte budget.
    """
    with open(image_path, 'rb') as handle:
        data = handle.read()
    if len(data) <= max_bytes:
        return base64.b64encode(data).decode('utf-8')

    image = Image.open(io.BytesIO(data))
    scale = 0.9
    while True:
        buffer = io.BytesIO()
        image.save(buffer, format='PNG', optimize=True)
        if buffer.tell() <= max_bytes:
            break
        width, height = image.size
        image = image.resize((int(width * scale), int(height * scale)), Image.LANCZOS)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


def _chat_completions_url(api_base: str | None) -> str | None:
    if api_base is None:
        return None
    api_base = api_base.rstrip('/')
    if not api_base:
        return None
    if api_base == 'OFFICIAL':
        return api_base
    if api_base.endswith('/chat/completions'):
        return api_base
    return f'{api_base}/chat/completions'


class OccludeBenchAPI(OpenAIWrapper):
    """OpenAI-compatible transport for the frozen OccludeBench protocol.

    The benchmark needs two behaviours that are not expressible through the
    generic inference loop: unchanged raw PNG bytes for images below 3.5 MiB
    and a conditional reflective-surface follow-up that depends on the first
    answer.  Retry execution remains native (`BaseAPI.generate`/`chat`).
    """

    is_api = True

    def __init__(
        self,
        model: str = 'gpt-4o',
        retry: int = 99,
        key: str | None = None,
        api_base: str | None = None,
        verbose: bool = False,
        timeout: int = 1800,
        temperature: float = 0,
        judge_model: str | None = None,
        judge_api_base: str | None = None,
        judge_key: str | None = None,
        judge_retry: int = 99,
        judge_timeout: int | None = None,
        claude_max_tokens: int = 500,
        protocol: str | None = None,
        judge_protocol: str | None = None,
        **kwargs,
    ):
        if kwargs.pop('img_detail', None) is not None:
            logger.debug('OccludeBenchAPI ignores img_detail; the official request has no detail field.')
        if kwargs.pop('max_tokens', None) is not None:
            logger.debug('OccludeBenchAPI derives max_tokens from the pinned benchmark protocol.')
        self.protocol = normalize_protocol(
            protocol or os.environ.get('REPRODUCTION_PROTOCOL'),
            OPENAI_CHAT_PROTOCOL,
        )
        self.judge_protocol = normalize_protocol(
            judge_protocol or os.environ.get('JUDGE_PROTOCOL'),
            OPENAI_CHAT_PROTOCOL,
        )
        super().__init__(
            model=model,
            retry=retry,
            key=key,
            verbose=verbose,
            timeout=timeout,
            api_base=_chat_completions_url(api_base),
            temperature=temperature,
            max_tokens=None,
            **kwargs,
        )
        self.judge_model = judge_model or os.environ.get('JUDGE_MODEL') or model
        configured_judge_api_base = judge_api_base or os.environ.get('JUDGE_API_BASE')
        self.judge_api_base_raw = configured_judge_api_base or api_base
        self.judge_api_base = (
            _chat_completions_url(configured_judge_api_base)
            if configured_judge_api_base
            else self.api_base
        )
        self.judge_key = judge_key or os.environ.get('JUDGE_API_KEY') or key
        self.judge_retry = judge_retry
        self.judge_timeout = judge_timeout or timeout
        self.claude_max_tokens = claude_max_tokens
        self._judge_client = None
        self._anthropic_transport = None
        if self.protocol == ANTHROPIC_MESSAGES_PROTOCOL:
            self._anthropic_transport = ClaudeSDKWrapper(
                model=model,
                retry=retry,
                key=key,
                api_base=api_base,
                verbose=False,
                timeout=timeout,
                temperature=temperature,
                max_tokens=claude_max_tokens,
            )
            self._anthropic_transport.occludebench_protocol = ANTHROPIC_MESSAGES_PROTOCOL

    def _prediction_max_tokens(self) -> int | None:
        if self.protocol == ANTHROPIC_MESSAGES_PROTOCOL:
            return self.claude_max_tokens
        if 'claude' in str(self.model).lower():
            return self.claude_max_tokens
        return None

    def _image_content(self, image_path: str) -> dict[str, Any]:
        b64 = encode_image_png_base64(image_path)
        return dict(type='image_url', image_url=dict(url=f'data:image/png;base64,{b64}'))

    def _image_content_anthropic(self, image_path: str) -> dict[str, Any]:
        b64 = encode_image_png_base64(image_path)
        return dict(
            type='image',
            source=dict(type='base64', media_type='image/png', data=b64),
        )

    def _content_to_openai(self, content: Any, role: str) -> Any:
        if isinstance(content, str):
            return content
        parts = []
        for item in content:
            if item['type'] == 'image':
                parts.append(self._image_content(item['value']))
            elif item['type'] == 'text' and item['value']:
                parts.append(dict(type='text', text=item['value']))
        if role == 'assistant':
            return '\n'.join(part['text'] for part in parts if part['type'] == 'text')
        if parts and all(part['type'] == 'text' for part in parts):
            return '\n'.join(part['text'] for part in parts)
        return parts

    def _content_to_anthropic(self, content: Any, role: str) -> Any:
        if isinstance(content, str):
            return content
        parts = []
        for item in content:
            if item['type'] == 'image':
                parts.append(self._image_content_anthropic(item['value']))
            elif item['type'] == 'text' and item['value']:
                parts.append(dict(type='text', text=item['value']))
        if role == 'assistant':
            return '\n'.join(part['text'] for part in parts if part['type'] == 'text')
        if parts and all(part['type'] == 'text' for part in parts):
            return '\n'.join(part['text'] for part in parts)
        return parts

    def _post_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int | None,
        call_id: str | None = None,
    ):
        payload = dict(model=self.model, temperature=self.temperature, messages=messages)
        if max_tokens is not None:
            payload['max_tokens'] = max_tokens
        response = requests.post(
            self.api_base,
            headers=_request_headers(self.key, call_id),
            data=json.dumps(payload),
            timeout=self.timeout * 1.1,
        )
        ret_code = response.status_code
        ret_code = 0 if 200 <= int(ret_code) < 300 else ret_code
        if ret_code != 0:
            return ret_code, self.fail_msg, response.text
        try:
            body = json.loads(response.text)
            message = body['choices'][0]['message']
            if 'content' not in message:
                raise KeyError('choices[0].message.content')
        except Exception as err:
            return 0, _CompletedParseFailure(f'{type(err).__name__}: {err}'), response.text
        answer = message['content']
        if answer is not None and not isinstance(answer, str):
            return 0, _CompletedParseFailure(
                f'non-text prediction content: {type(answer).__name__}'
            ), response.text
        return 0, answer, response.text

    def _post_messages(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int | None,
        call_id: str | None = None,
    ):
        if self._anthropic_transport is None:
            return -1, self.fail_msg, 'Anthropic transport is not configured.'
        payload = dict(
            model=self.model,
            temperature=self.temperature,
            messages=messages,
            max_tokens=self.claude_max_tokens if max_tokens is None else max_tokens,
        )
        headers = {CALL_ID_HEADER: call_id} if call_id else {}
        try:
            response = self._anthropic_transport.client.messages.create(
                **payload,
                extra_headers=headers,
            )
        except Exception as err:
            return -1, self.fail_msg, f'{type(err).__name__}: {err}'
        log = getattr(response, 'model_dump_json', None)
        log = log() if callable(log) else str(response)
        try:
            answer = response.content[0].text
        except Exception as err:
            return 0, _CompletedParseFailure(f'{type(err).__name__}: {err}'), log
        if answer is not None and not isinstance(answer, str):
            return 0, _CompletedParseFailure(
                f'non-text prediction content: {type(answer).__name__}'
            ), log
        return 0, answer, log

    def generate_inner(self, inputs, system_prompt=None, **kwargs):
        sample_id = _sample_id_from_inputs(inputs)
        call_id = logical_call_id(sample_id, 'initial') if sample_id else None
        if self.protocol == ANTHROPIC_MESSAGES_PROTOCOL:
            content = self._content_to_anthropic(inputs, 'user')
            return _encode_literal_response(self._post_messages(
                [dict(role='user', content=content)],
                self._prediction_max_tokens(),
                call_id,
            ))
        content = self._content_to_openai(inputs, 'user')
        return _encode_literal_response(self._post_chat(
            [dict(role='user', content=content)],
            self._prediction_max_tokens(),
            call_id,
        ))

    def chat(self, messages, **kwargs1):
        """Forward a completed null assistant turn without BaseAPI's content assert.

        The pinned runner passes a completed null initial response directly as the
        assistant content of the reflective follow-up. BaseAPI.chat rejects
        non-container content before dispatch, so carry a private sentinel through
        its native preprocessing and restore the null content in ``chat_inner``.
        """
        normalized = []
        for message in messages:
            if (isinstance(message, dict) and message.get('role') == 'assistant'
                    and message.get('content') is None):
                message = dict(message, content=_NULL_ASSISTANT_SENTINEL)
            normalized.append(message)
        return super().chat(normalized, **kwargs1)

    def chat_inner(self, messages, **kwargs):
        call_id = kwargs.pop('call_id', None)
        convert = (
            self._content_to_anthropic
            if self.protocol == ANTHROPIC_MESSAGES_PROTOCOL
            else self._content_to_openai
        )
        post = self._post_messages if self.protocol == ANTHROPIC_MESSAGES_PROTOCOL else self._post_chat
        converted = []
        for message in messages:
            if message['role'] == 'assistant' and _is_null_assistant_content(message['content']):
                converted.append(dict(role='assistant', content=None))
            else:
                converted.append(dict(
                    role=message['role'],
                    content=convert(message['content'], message['role']),
                ))
        return _encode_literal_response(post(
            converted,
            self._prediction_max_tokens(),
            call_id,
        ))

    def _get_judge_client(self):
        if self._judge_client is None:
            if self.judge_protocol == ANTHROPIC_MESSAGES_PROTOCOL:
                judge = ClaudeSDKWrapper(
                    model=self.judge_model,
                    retry=self.judge_retry,
                    key=self.judge_key,
                    api_base=self.judge_api_base_raw,
                    verbose=False,
                    timeout=self.judge_timeout,
                    temperature=0,
                    max_tokens=10,
                )
                judge.occludebench_protocol = ANTHROPIC_MESSAGES_PROTOCOL
                self._judge_client = EmptyTolerantJudge(
                    judge, protocol=ANTHROPIC_MESSAGES_PROTOCOL
                )
            else:
                judge = OpenAIWrapper(
                    model=self.judge_model,
                    retry=self.judge_retry,
                    key=self.judge_key,
                    api_base=self.judge_api_base,
                    verbose=False,
                    timeout=self.judge_timeout,
                    temperature=0,
                    max_tokens=None,
                )
                if hasattr(judge, 'is_max_completion_tokens'):
                    judge.is_max_completion_tokens = False
                self._judge_client = EmptyTolerantJudge(
                    judge, protocol=OPENAI_CHAT_PROTOCOL
                )
        return self._judge_client

    def _judge_yes(self, prompt: str, sample_id: str, subcall: str) -> bool:
        judge = self._get_judge_client()
        verdict = judge.generate(prompt, call_id=logical_call_id(sample_id, subcall))
        if verdict is None:
            raise RuntimeError(f'OccludeBench reflective gate failed: {verdict!r}')
        return str(verdict).strip().lower().startswith('yes')

    @staticmethod
    def _metadata(message):
        if not isinstance(message, list):
            return {}
        for item in message:
            if isinstance(item, dict) and 'occludebench_ground_truth' in item:
                return item
        return {}

    def generate(self, message, **kwargs1):
        metadata = self._metadata(message)
        initial_completed, initial = _decode_literal_response(
            super().generate(message, **kwargs1)
        )
        if not initial_completed:
            raise RuntimeError(f'OccludeBench prediction transport failed: {initial!r}')
        if not isinstance(initial, str) and initial is not None:
            raise RuntimeError(f'OccludeBench prediction failed: {initial!r}')
        if not metadata:
            return initial

        sample_id = str(metadata.get('occludebench_id'))
        ground_truth = metadata.get('occludebench_ground_truth', '')
        gt_is_bare_reflective = self._judge_yes(
            JUDGE_GT_PROMPT.format(ground_truth=ground_truth),
            sample_id,
            'gt_gate',
        )
        response_is_bare_reflective = False
        reflective_followup_used = False
        followup_response = None
        if not gt_is_bare_reflective:
            response_is_bare_reflective = self._judge_yes(
                JUDGE_RESPONSE_PROMPT.format(response=initial),
                sample_id,
                'response_gate',
            )
            if response_is_bare_reflective:
                reflective_followup_used = True
                history = [
                    dict(role='user', content=[
                        dict(type='image', value=metadata['value']),
                        dict(type='text', value=PROMPT),
                    ]),
                    dict(role='assistant', content=initial),
                    dict(role='user', content=FOLLOWUP_PROMPT),
                ]
                followup_completed, followup_response = _decode_literal_response(
                    self.chat(
                        history,
                        call_id=logical_call_id(sample_id, 'followup'),
                    )
                )
                if not followup_completed:
                    raise RuntimeError(
                        f'OccludeBench follow-up transport failed: {followup_response!r}'
                    )
                if not isinstance(followup_response, str) and followup_response is not None:
                    raise RuntimeError(f'OccludeBench follow-up failed: {followup_response!r}')

        return dict(
            prediction=initial,
            extra_records=dict(
                followup_response=followup_response,
                reflective_followup_used=reflective_followup_used,
                gt_is_bare_reflective=gt_is_bare_reflective,
                response_is_bare_reflective=response_is_bare_reflective,
            ),
        )
