import base64
import json
import mimetypes
import threading
from pathlib import Path

import requests

from ..smp import get_logger
from .lmdeploy import LMDeployWrapper

logger = get_logger(__name__)

EMPTY_RESPONSE = '\x00AgentVQA:empty-response\x00'
TRANSPORT_FAILURE = '\x00AgentVQA:transport-failure\x00'


def _text_content(content):
    if isinstance(content, str):
        return content
    return '\n'.join(
        part.get('text', '')
        for part in content or []
        if isinstance(part, dict)
    )


def _data_url(path, default_mime):
    value = str(path)
    if value.startswith('data:'):
        return value
    raw = Path(value).read_bytes()
    mime = mimetypes.guess_type(value)[0] or default_mime
    return f'data:{mime};base64,{base64.b64encode(raw).decode("ascii")}'


class AgentVQAOpenAIAPI(LMDeployWrapper):
    """OpenAI-compatible transport preserving AgentVQA request semantics."""

    def __init__(self, **kwargs):
        kwargs.setdefault('temperature', None)
        kwargs.setdefault('max_tokens', 4096)
        self._agentvqa_histories = {}
        self._agentvqa_lock = threading.Lock()
        super().__init__(**kwargs)
        self.fail_msg = TRANSPORT_FAILURE

    def _history(self, call_id):
        with self._agentvqa_lock:
            return self._agentvqa_histories.setdefault(call_id, [])

    def _record_attempt(self, call_id, detail):
        history = self._history(call_id)
        detail = {'call_id': call_id, 'attempt': len(history) + 1, **detail}
        history.append(detail)
        return detail

    def generate(self, message, dataset=None):
        call_id = None
        if isinstance(message, list):
            cleaned = []
            for item in message:
                if isinstance(item, dict) and 'agentvqa_call_id' in item:
                    found = str(item['agentvqa_call_id'])
                    if call_id is not None and found != call_id:
                        raise ValueError('One AgentVQA request cannot contain multiple call IDs')
                    call_id = found
                    item = {key: value for key, value in item.items() if key != 'agentvqa_call_id'}
                cleaned.append(item)
            message = cleaned
        if not call_id:
            raise ValueError('AgentVQA requires a stable agentvqa_call_id on each request')

        result = super().generate(
            message,
            dataset=dataset,
            agentvqa_call_id=call_id,
        )
        history = self._history(call_id)
        with self._agentvqa_lock:
            self._agentvqa_histories.pop(call_id, None)
        extra_records = {
            'call_id': call_id,
            'attempts': history,
            'attempt_count': len(history),
        }
        if not isinstance(result, dict):
            extra_records['status'] = 'api_error'
            for attempt in reversed(history):
                if attempt.get('error'):
                    extra_records['error'] = attempt['error']
                    break
            return {'prediction': None, 'extra_records': extra_records}
        prediction = result.get('prediction')
        if prediction == EMPTY_RESPONSE:
            prediction = ''
        return {'prediction': prediction, 'extra_records': extra_records}

    def prepare_itlist(self, inputs):
        content_list = []
        for msg in inputs:
            if msg['type'] == 'text' and msg['value'].strip():
                content_list.append({'type': 'text', 'text': msg['value']})
            elif msg['type'] == 'image':
                extra = {k: v for k, v in msg.items() if k not in ('type', 'value')}
                content_list.append(
                    {
                        'type': 'image_url',
                        'image_url': {
                            'url': _data_url(msg['value'], 'image/jpeg'),
                            **extra,
                        },
                    }
                )
            elif msg['type'] == 'video':
                extra = {k: v for k, v in msg.items() if k not in ('type', 'value')}
                content_list.append(
                    {
                        'type': 'video_url',
                        'video_url': {
                            'url': _data_url(msg['value'], 'video/mp4'),
                            **extra,
                        },
                    }
                )
            elif msg['type'] == 'audio':
                extra = {k: v for k, v in msg.items() if k not in ('type', 'value')}
                content_list.append(
                    {
                        'type': 'audio_url',
                        'audio_url': {
                            'url': _data_url(msg['value'], 'audio/wav'),
                            **extra,
                        },
                    }
                )
        return content_list

    def generate_inner(self, inputs, dataset=None, system_prompt=None, **kwargs):
        call_id = kwargs.pop('agentvqa_call_id', None)
        input_msgs = self.prepare_inputs(inputs, system_prompt)
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.key}',
            'x-compassistant-judge-call-id': call_id,
        }
        payload = dict(model=self.model, messages=input_msgs, **kwargs)
        stream = payload.pop('stream', self.stream)
        if stream:
            payload['stream'] = True

        try:
            response = requests.post(
                self.api_base,
                headers=headers,
                data=json.dumps(payload),
                timeout=self.timeout * 1.1,
                stream=stream,
            )
        except Exception as error:
            self._record_attempt(
                call_id,
                {'status': 'transport_error', 'error': f'{type(error).__name__}: {error}'},
            )
            raise

        ret_code = 0 if 200 <= int(response.status_code) < 300 else response.status_code
        if ret_code:
            self._record_attempt(
                call_id,
                {
                    'status': 'http_error',
                    'status_code': ret_code,
                    'error': response.text[:1000],
                },
            )
            return ret_code, self.fail_msg, {'attempts': self._history(call_id)}

        try:
            response_struct = json.loads(response.text)
            choice = response_struct['choices'][0]
            message = choice['message']
            text = _text_content(message.get('content'))
            detail = {
                'status': 'completed',
                'status_code': ret_code,
                'finish_reason': choice.get('finish_reason'),
                'response_id': response_struct.get('id'),
                'returned_model': response_struct.get('model'),
                'usage': response_struct.get('usage') or {},
                'response': text,
            }
        except Exception as error:
            self._record_attempt(
                call_id,
                {
                    'status': 'malformed_response',
                    'status_code': ret_code,
                    'error': f'{type(error).__name__}: {error}',
                    'response': response.text[:4000],
                },
            )
            return 502, self.fail_msg, {'attempts': self._history(call_id)}

        self._record_attempt(call_id, detail)
        answer = EMPTY_RESPONSE if text == '' else text
        return 0, answer, {'attempts': self._history(call_id), 'response': text}
