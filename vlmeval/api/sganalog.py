"""Model transports for the frozen SGAnalog benchmark.

SGAnalog's pinned clients send only the user message, an optional image part,
and a single output budget.  They deliberately omit temperature, top-p, seed,
stop and response-format fields and treat an empty completion as the model's
answer.  These wrappers keep those semantics while using VLMEvalKit's native
API scheduling and retry count.  Each request carries the benchmark sample's
stable logical call ID in ``x-compassistant-judge-call-id`` for strict replay.
"""
import base64
import json

import requests

from .claude_sdk import ClaudeSDKWrapper
from .gpt import OpenAIWrapper


DATASET_ID = 'sga_vlm_tasks'
LOGICAL_CALL_ID_HEADER = 'x-compassistant-judge-call-id'
COMPLETION_ENVELOPE = '\x00sganalog-completion:'
OPENAI_FAIL_MSG = 'Failed to obtain answer via API. '


def logical_call_id(sample_id):
    """Stable identity for the single evaluation round and subcall of a sample."""
    return f'{DATASET_ID}:{sample_id}:0:0'


def _message_sample_id(message):
    if isinstance(message, dict):
        sample_id = message.get('sample_id')
        if sample_id not in (None, ''):
            return str(sample_id)
        content = message.get('content')
        if isinstance(content, (list, tuple)):
            return _message_sample_id(content)
    elif isinstance(message, (list, tuple)):
        for item in message:
            sample_id = _message_sample_id(item)
            if sample_id is not None:
                return sample_id
    return None


def _chat_url(base):
    base = (base or '').rstrip('/')
    if not base:
        return base
    return base if base.endswith('/chat/completions') else base + '/chat/completions'


def _provider(model):
    name = str(model or '').lower()
    if name.startswith('claude'):
        return 'anthropic'
    if name.startswith(('gpt', 'o1', 'o3', 'o4', 'chatgpt')):
        return 'openai'
    if name.startswith('gemini'):
        return 'google'
    return 'openrouter'


def _model_for_payload(model, provider):
    # The pinned evidence client names Gemini models with a models/ prefix on
    # Google's OpenAI-compatible endpoint; accept bare names elsewhere.
    if provider == 'google' and not str(model).startswith('models/'):
        return 'models/' + str(model)
    return model


def _completion_text(value):
    text = value if isinstance(value, str) else ''
    encoded = base64.b64encode(text.encode('utf-8')).decode('ascii')
    return COMPLETION_ENVELOPE + encoded


def _unwrap_completion_text(value):
    if not isinstance(value, str) or not value.startswith(COMPLETION_ENVELOPE):
        return None
    encoded = value[len(COMPLETION_ENVELOPE):]
    return base64.b64decode(encoded, validate=True).decode('utf-8')


class _SGAnalogGenerateMixin:
    """Preserve completed text while delegating retry policy to ``BaseAPI``."""

    def generate(self, message, dataset=None, sample_id=None, **kwargs):
        sample_id = sample_id or _message_sample_id(message)
        result = super().generate(
            message, dataset=dataset, sample_id=sample_id, **kwargs
        )
        if isinstance(result, dict):
            text = _unwrap_completion_text(result.get('prediction'))
            if text is not None:
                return {**result, 'prediction': text}
            return result
        text = _unwrap_completion_text(result)
        if text is not None:
            return text
        if result == self.fail_msg:
            raise RuntimeError('SGAnalog model request produced no completed response')
        return result


class SGAnalogAPI(_SGAnalogGenerateMixin, OpenAIWrapper):
    """Pinned SGAnalog textual/vision request shape."""

    is_api = True

    def __init__(self,
                 model='gpt-5',
                 api_base=None,
                 key=None,
                 retry=99,
                 timeout=900,
                 max_tokens=16000,
                 verbose=False,
                 **kwargs):
        explicit_api_base = _chat_url(api_base) if api_base is not None else None
        explicit_key = key
        kwargs.setdefault('fail_msg', OPENAI_FAIL_MSG)
        super().__init__(
            model=model,
            api_base=explicit_api_base,
            key=key,
            retry=retry,
            timeout=timeout,
            max_tokens=max_tokens,
            verbose=verbose,
            **kwargs,
        )
        if explicit_api_base is not None:
            self.api_base = explicit_api_base
        if explicit_key is not None:
            self.key = explicit_key

    def prepare_itlist(self, inputs):
        has_images = any(item.get('type') == 'image' for item in inputs)
        if not has_images:
            text = '\n'.join(item['value'] for item in inputs if item.get('type') == 'text')
            return [dict(type='text', text=text)]
        content = []
        for item in inputs:
            if item.get('type') == 'text' and item.get('value'):
                content.append(dict(type='text', text=item['value']))
            elif item.get('type') == 'image':
                with open(item['value'], 'rb') as handle:
                    encoded = base64.b64encode(handle.read()).decode('ascii')
                content.append(dict(
                    type='image_url',
                    image_url=dict(url='data:image/png;base64,' + encoded),
                ))
        return content

    def generate_inner(
        self, inputs, system_prompt=None, sample_id=None, dataset=None, **kwargs
    ):
        messages = self.prepare_inputs(inputs, None)
        provider = _provider(self.model)
        payload = {'model': _model_for_payload(self.model, provider), 'messages': messages}
        budget_key = 'max_completion_tokens' if provider == 'openai' else 'max_tokens'
        payload[budget_key] = int(self.max_tokens)
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.key}',
        }
        if sample_id is not None:
            headers[LOGICAL_CALL_ID_HEADER] = logical_call_id(sample_id)
        response = requests.post(
            self.api_base,
            headers=headers,
            data=json.dumps(payload),
            timeout=self.timeout,
        )
        response.raise_for_status()
        body = response.json()
        choice = body['choices'][0]
        return 0, _completion_text(choice.get('message', {}).get('content')), {
            'stop_reason': choice.get('finish_reason', '')
        }


class SGAnalogClaudeAPI(_SGAnalogGenerateMixin, ClaudeSDKWrapper):
    """Pinned SGAnalog Anthropic Messages request shape."""

    is_api = True

    def __init__(self,
                 model='claude-opus-5',
                 api_base=None,
                 key=None,
                 retry=99,
                 timeout=900,
                 max_tokens=16000,
                 verbose=False,
                 **kwargs):
        super().__init__(
            model=model,
            api_base=api_base,
            key=key,
            retry=retry,
            timeout=timeout,
            verbose=verbose,
            stream=True,
            max_tokens=max_tokens,
            **kwargs,
        )
        self.max_tokens = int(max_tokens)

    def prepare_itlist(self, inputs, max_image_dimension=None):
        content = []
        for item in inputs:
            if item.get('type') == 'text' and item.get('value'):
                content.append(dict(type='text', text=item['value']))
            elif item.get('type') == 'image':
                with open(item['value'], 'rb') as handle:
                    encoded = base64.b64encode(handle.read()).decode('ascii')
                content.append(dict(
                    type='image',
                    source=dict(
                        type='base64', media_type='image/png', data=encoded
                    ),
                ))
        return content

    def generate_inner(
        self, inputs, dataset=None, system_prompt=None, sample_id=None, **kwargs
    ):
        messages, _ = self.prepare_inputs(inputs, None)
        payload = {
            'model': self.model,
            'messages': messages,
            'max_tokens': int(self.max_tokens),
        }
        if sample_id is not None:
            payload['extra_headers'] = {
                LOGICAL_CALL_ID_HEADER: logical_call_id(sample_id)
            }
        with self.client.messages.stream(**payload) as stream:
            response = stream.get_final_message()
        text = ''.join(
            block.text for block in response.content
            if getattr(block, 'type', None) == 'text'
        )
        return 0, _completion_text(text), {
            'stop_reason': getattr(response, 'stop_reason', '')
        }
