"""OpenAI-compatible model adapter for the pinned ReGap-Bench request schema."""

import base64
import io
import json
import os

import requests

from .gpt import GPT4V


_EMPTY_RESPONSE_MARKER = '\x00regap-empty-response\x00'
_TRANSPORT_FAILURE_MARKER = '\x00regap-transport-failure\x00'
_PINNED_TEMPERATURE = 1.0
_BENCHMARK_CONTROLLED_KEYS = frozenset({'model', 'messages', 'temperature'})
_UNSUPPORTED_PAYLOAD_KEYS = frozenset({'stream', 'max_tokens'})


def _validate_temperature(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('ReGap-Bench temperature is pinned at 1.0.')
    if float(value) != _PINNED_TEMPERATURE:
        raise ValueError(
            'ReGap-Bench temperature is pinned at 1.0 and cannot be overridden.'
        )
    return _PINNED_TEMPERATURE


def _validate_max_completion_tokens(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError('max_completion_tokens must be a positive integer.')
    return value


def _validate_payload_overrides(values):
    controlled = sorted(set(values) & _BENCHMARK_CONTROLLED_KEYS)
    if controlled:
        raise ValueError(
            'ReGap-Bench benchmark-controlled request fields cannot be overridden: '
            + ', '.join(controlled)
        )
    unsupported = sorted(set(values) & _UNSUPPORTED_PAYLOAD_KEYS)
    if unsupported:
        message = (
            'ReGap-Bench does not support these configured request fields: '
            + ', '.join(unsupported)
        )
        if 'max_tokens' in unsupported:
            message += '; use max_completion_tokens for an explicit output limit'
        raise ValueError(message)
    return dict(values)


def _validate_split_think():
    if os.environ.get('SPLIT_THINK', ''):
        raise ValueError(
            'ReGap-Bench requires SPLIT_THINK to be unset or empty: native thinking '
            'separation would replace the raw model output before evaluation.'
        )


class ReGapOpenAI(GPT4V):
    """OpenAI-compatible client preserving ReGap-Bench's pinned request schema."""

    def __init__(
        self,
        model,
        retry=99,
        key=None,
        api_base=None,
        temperature=1.0,
        timeout=300,
        verbose=False,
        max_completion_tokens=None,
        **kwargs,
    ):
        _validate_split_think()
        temperature = _validate_temperature(temperature)
        self.max_completion_tokens = _validate_max_completion_tokens(
            max_completion_tokens
        )
        _validate_payload_overrides(kwargs)
        explicit_key = key
        explicit_api_base = (
            api_base
            if isinstance(api_base, str) and api_base.startswith('http')
            else None
        )
        super().__init__(
            model=model,
            retry=retry,
            key=key,
            api_base=api_base,
            temperature=temperature,
            timeout=timeout,
            verbose=verbose,
            **kwargs,
        )
        if explicit_api_base is not None:
            self.api_base = explicit_api_base
        if explicit_key is not None:
            self.key = explicit_key
        self.fail_msg = _TRANSPORT_FAILURE_MARKER

    @staticmethod
    def _encode_image(image_path):
        from PIL import Image

        with Image.open(image_path) as image:
            image = image.convert('RGB')
            with io.BytesIO() as output:
                image.save(output, format='PNG')
                encoded = base64.b64encode(output.getvalue()).decode('ascii')
        return f'data:image/png;base64,{encoded}'

    def generate_inner(self, inputs, system_prompt=None, **kwargs):
        _validate_split_think()
        if system_prompt is not None:
            raise ValueError('ReGap-Bench does not use a system prompt.')
        if not isinstance(inputs, list) or not inputs:
            raise ValueError('ReGap-Bench expects one non-empty user message.')

        call_ids = {
            str(item['call_id'])
            for item in inputs
            if item.get('call_id') not in (None, '')
        }
        if len(call_ids) != 1:
            raise ValueError('ReGap-Bench requests require one logical call ID.')
        call_id = call_ids.pop()

        content = []
        for item in inputs:
            if item.get('type') == 'text':
                if item.get('value'):
                    content.append(dict(type='text', text=item['value']))
            elif item.get('type') == 'image':
                content.append(
                    dict(type='image_url', image_url=dict(url=self._encode_image(item['value'])))
                )
            else:
                raise ValueError(f"Unsupported ReGap-Bench input type: {item.get('type')}")

        request_kwargs = dict(kwargs)
        request_kwargs.pop('dataset', None)
        temperature = _validate_temperature(
            request_kwargs.pop('temperature', self.temperature)
        )
        max_completion_tokens = _validate_max_completion_tokens(
            request_kwargs.pop('max_completion_tokens', self.max_completion_tokens)
        )
        payload_overrides = _validate_payload_overrides(request_kwargs)
        payload = dict(
            model=self.model,
            messages=[dict(role='user', content=content)],
            temperature=temperature,
            **payload_overrides,
        )
        if max_completion_tokens is not None:
            payload['max_completion_tokens'] = max_completion_tokens
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.key}',
            'x-compassistant-judge-call-id': call_id,
        }
        proxies = {}
        if os.getenv('http_proxy'):
            proxies['http'] = os.getenv('http_proxy')
        if os.getenv('https_proxy'):
            proxies['https'] = os.getenv('https_proxy')
        proxies = proxies or None

        response = requests.post(
            self.api_base,
            headers=headers,
            data=json.dumps(payload),
            proxies=proxies,
            timeout=self.timeout * 1.1,
        )
        ret_code = 0 if 200 <= int(response.status_code) < 300 else response.status_code
        answer = self.fail_msg
        if ret_code == 0:
            try:
                response_data = response.json()
                choice = response_data['choices'][0]
                if choice.get('finish_reason') == 'content_filter':
                    answer = 'The response was filtered'
                else:
                    answer = choice['message']['content']
                    if answer is None:
                        answer = ''
                    if answer == '':
                        answer = _EMPTY_RESPONSE_MARKER
            except Exception:
                answer = self.fail_msg
        return ret_code, answer, response

    def generate(self, message, dataset=None):
        _validate_split_think()
        answer = super().generate(message, dataset=dataset)
        if answer == self.fail_msg:
            raise RuntimeError('ReGap-Bench API request failed after native retries.')
        return '' if answer == _EMPTY_RESPONSE_MARKER else answer
