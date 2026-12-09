"""Hob-VL OpenAI-compatible adapter with the released request contract.

The shared ``GPT4V`` wrapper re-encodes every image and always sends a
sampling temperature.  Hob-VL's pinned runner transmits the released image
bytes unchanged when they already satisfy its 2,048-edge/4 MiB policy and
omits temperature, ``n``, stop, and seed.  This subclass keeps the native
``BaseAPI`` retry loop and OpenAI-compatible transport while matching the
released chat-completions payload exactly and retaining per-call attempt
metadata through the native artifacts.
"""

from __future__ import annotations

import base64
import json
import os
import threading
from pathlib import Path

import requests

from ..smp import get_logger
from .gpt import GPT4V

logger = get_logger(__name__)


def _token_value(value):
    return value if type(value) is int and value >= 0 else None


def _usage(response):
    raw = response.get('usage') if isinstance(response, dict) else None
    if not isinstance(raw, dict):
        return {}
    incoming = _token_value(raw.get('prompt_tokens'))
    outgoing = _token_value(raw.get('completion_tokens'))
    thinking = _token_value((raw.get('completion_tokens_details') or {}).get('reasoning_tokens'))
    total = _token_value(raw.get('total_tokens'))
    if total is None and incoming is not None and outgoing is not None:
        total = incoming + outgoing
    values = {
        'input_tokens': incoming,
        'output_tokens': outgoing,
        'total_tokens': total,
        'reasoning_tokens': thinking,
        'cost_in_usd_ticks': _token_value(raw.get('cost_in_usd_ticks')),
    }
    return {name: value for name, value in values.items() if value is not None}


class _CompletedText(str):
    """Carry one provider response through BaseAPI's text-only retry gate."""

    def __new__(cls, value: str, fail_msg: str):
        instance = super().__new__(cls, value)
        instance._fail_msg = fail_msg
        return instance

    def __reduce__(self):
        return type(self), (str(self), self._fail_msg)

    def __contains__(self, value):
        if value == self._fail_msg:
            return False
        return super().__contains__(value)

    def __ne__(self, other):
        if other == '':
            return True
        return super().__ne__(other)


class HobVLGPT4V(GPT4V):
    """OpenAI-compatible chat wrapper for the four Hob-VL format aliases."""

    is_api = True

    def __init__(self, *args, **kwargs):
        self._temperature_explicit = (
            'temperature' in kwargs and kwargs.get('temperature') is not None
        )
        kwargs.setdefault('max_tokens', 4096)
        kwargs.setdefault('img_detail', 'high')
        kwargs.setdefault('retry', 99)
        super().__init__(*args, **kwargs)
        if self._temperature_explicit:
            self.default_kwargs.setdefault('temperature', self.temperature)
        self._attempt_lock = threading.Lock()
        self._attempts = {}

    def _begin_attempt(self, call_id: str) -> int:
        with self._attempt_lock:
            history = self._attempts.setdefault(call_id, [])
            return len(history) + 1

    def _finish_attempt(self, call_id: str, record: dict, *, final: bool) -> list[dict]:
        with self._attempt_lock:
            history = self._attempts.setdefault(call_id, [])
            history.append(record)
            snapshot = [dict(item) for item in history]
            if final:
                self._attempts.pop(call_id, None)
            return snapshot

    def _failure(
        self,
        *,
        call_id: str,
        attempt_number: int,
        ret_code: int,
        error: str,
        error_type: str,
        http_status: int | None = None,
        evidence: dict | None = None,
    ):
        """Return an error attempt and surface the terminal attempt as evidence."""
        extra = {
            'status': 'error',
            'error': error,
            'error_type': error_type,
            'complete': False,
            'call_id': call_id,
        }
        if evidence:
            extra.update(evidence)
        if http_status is not None:
            extra['http_status'] = http_status
        record = dict(extra)
        record.update({'attempt': attempt_number, 'ret_code': ret_code})
        final = attempt_number >= self.retry
        history = self._finish_attempt(call_id, record, final=final)
        extra['attempt_count'] = len(history)
        extra['attempt_history'] = history
        if final:
            return 0, _CompletedText(self.fail_msg, self.fail_msg), extra
        return ret_code, self.fail_msg, extra

    def prepare_itlist(self, inputs):
        from ..dataset.utils.hob_vl import cached_prepared_image

        content = []
        for message in inputs:
            if message['type'] == 'text' and message['value']:
                content.append({'type': 'text', 'text': message['value']})
            elif message['type'] == 'image':
                image_bytes, mime_type = cached_prepared_image(
                    Path(message['value']), max_image_edge=2048
                )
                encoded = base64.b64encode(image_bytes).decode('ascii')
                content.append({
                    'type': 'image_url',
                    'image_url': {
                        'url': f'data:{mime_type};base64,{encoded}',
                        'detail': self.img_detail,
                    },
                })
        return content

    @staticmethod
    def _request_evidence(inputs) -> dict:
        from ..dataset.utils.hob_vl import image_hashes, sha256_bytes

        prompts = [
            message['value'] for message in inputs
            if message.get('type') == 'text' and isinstance(message.get('value'), str)
        ]
        images = [
            message['value'] for message in inputs
            if message.get('type') == 'image' and message.get('value')
        ]
        if len(prompts) != 1 or len(images) != 1:
            raise ValueError('Hob-VL requests require exactly one prompt and one image')
        hashes = image_hashes(Path(images[0]), max_image_edge=2048)
        return {
            'prompt_sha256': sha256_bytes(prompts[0].encode('utf-8')),
            'original_image_sha256': hashes['original_sha256'],
            'prepared_image_sha256': hashes['prepared_sha256'],
        }

    def _request_options(self, kwargs: dict) -> tuple[int, dict]:
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError('max_tokens must be a positive integer')
        temperature = kwargs.get('temperature')
        options = {}
        if temperature is not None:
            options['temperature'] = temperature
        for name in ('reasoning_effort', 'thinking'):
            value = kwargs.get(name)
            if value is not None:
                options[name] = value
        return max_tokens, options

    def generate_inner(self, inputs, system_prompt=None, **kwargs):
        if system_prompt:
            raise ValueError('Hob-VL requests do not add a system message')
        call_ids = {
            str(item['call_id'])
            for item in inputs
            if item.get('call_id') is not None
        }
        if len(call_ids) != 1:
            raise ValueError('Hob-VL requests require exactly one logical call id')
        call_id = next(iter(call_ids))
        attempt_number = self._begin_attempt(call_id)
        evidence = None
        try:
            evidence = self._request_evidence(inputs)
            max_tokens, options = self._request_options(kwargs)
            content = self.prepare_itlist(inputs)
            payload = {
                'model': self.model,
                'messages': [{'role': 'user', 'content': content}],
                'max_tokens': max_tokens,
                **options,
            }
            headers = {
                'Content-Type': 'application/json',
                'Accept': 'application/json',
                'Authorization': f'Bearer {self.key}',
                'x-compassistant-judge-call-id': call_id,
            }
            proxies = {}
            if os.getenv('http_proxy'):
                proxies['http'] = os.getenv('http_proxy')
            if os.getenv('https_proxy'):
                proxies['https'] = os.getenv('https_proxy')
            response = requests.post(
                self.api_base,
                headers=headers,
                data=json.dumps(payload, ensure_ascii=False, allow_nan=False,
                                sort_keys=True, separators=(',', ':')),
                proxies=proxies or None,
                timeout=self.timeout,
            )
            http_status = int(response.status_code)
        except Exception as err:
            return self._failure(
                call_id=call_id,
                attempt_number=attempt_number,
                ret_code=-1,
                error=type(err).__name__,
                error_type=type(err).__name__,
                evidence=evidence,
            )
        ret_code = 0 if 200 <= http_status < 300 else http_status
        if ret_code != 0:
            return self._failure(
                call_id=call_id,
                attempt_number=attempt_number,
                ret_code=ret_code,
                error='http_error',
                error_type='HTTPStatusError',
                http_status=http_status,
                evidence=evidence,
            )
        try:
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError('provider returned a non-object JSON response')
            if body.get('error'):
                return self._failure(
                    call_id=call_id,
                    attempt_number=attempt_number,
                    ret_code=-1,
                    error='provider_error',
                    error_type='ProviderError',
                    http_status=http_status,
                    evidence=evidence,
                )
            choices = body.get('choices') or []
            if not choices:
                raise ValueError('provider returned no choices')
            choice = choices[0]
            if not isinstance(choice, dict):
                raise ValueError('provider returned a malformed choice')
            message = choice.get('message')
            if not isinstance(message, dict):
                raise ValueError('provider returned a malformed message')
            content_value = message.get('content')
            if isinstance(content_value, list):
                text_parts = []
                for part in content_value:
                    if not isinstance(part, dict):
                        raise ValueError('provider returned a malformed content part')
                    if part.get('type') == 'text':
                        if not isinstance(part.get('text'), str):
                            raise ValueError('provider returned a text part without text')
                        text_parts.append(part['text'])
                text = '\n'.join(text_parts)
            elif isinstance(content_value, str):
                text = content_value
            elif content_value is None:
                text = ''
            else:
                raise ValueError('non-string message content')
            refusal = bool(message.get('refusal'))
            reason = choice.get('finish_reason')
            complete = reason == 'stop'
            if refusal:
                reason = 'refusal'
            elif not text.strip() and complete:
                reason = 'empty_output'
            complete = bool(complete and text.strip() and not refusal)
            extra = {
                'status': 'ok',
                'complete': complete,
                'finish_reason': reason if isinstance(reason, str) else None,
                'response_id': body.get('id') if isinstance(body.get('id'), str) else None,
                'usage': _usage(body),
                'refusal': refusal,
                'call_id': call_id,
                **evidence,
            }
            record = {
                'attempt': attempt_number,
                'status': 'ok',
                'ret_code': 0,
                'http_status': http_status,
                'complete': complete,
                'finish_reason': extra['finish_reason'],
                'call_id': call_id,
            }
            if extra['response_id'] is not None:
                record['response_id'] = extra['response_id']
            history = self._finish_attempt(call_id, record, final=True)
            extra['attempt_count'] = len(history)
            extra['attempt_history'] = history
            return 0, _CompletedText(text, self.fail_msg), extra
        except Exception as err:
            return self._failure(
                call_id=call_id,
                attempt_number=attempt_number,
                ret_code=-1,
                error=type(err).__name__,
                error_type=type(err).__name__,
                http_status=http_status,
                evidence=evidence,
            )


__all__ = ['HobVLGPT4V']
