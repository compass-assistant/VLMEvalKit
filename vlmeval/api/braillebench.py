import base64
import io
import json
import os
from pathlib import Path

import requests
from PIL import Image

from vlmeval.smp import get_logger
from .gpt import APIBASES, GPT4V
from .openai_sdk import _apply_response_charset, _collect_streaming_content


logger = get_logger(__name__)
CALL_ID_HEADER = 'x-compassistant-judge-call-id'


class _SuccessfulResponse(str):
    """Completed model text, including empty or failure-looking content."""

    def __contains__(self, value):
        return False

    def __eq__(self, value):
        if value == '':
            return False
        return str.__eq__(self, value)

    def __ne__(self, value):
        return not self == value

    __hash__ = str.__hash__


def _image_data_url(image):
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    encoded = base64.b64encode(stream.getvalue()).decode('ascii')
    return f'data:image/png;base64,{encoded}'


def _logical_call_id(inputs):
    for item in inputs:
        if not isinstance(item, dict):
            continue
        if item.get('type') == 'image':
            sample_id = item.get('sample_id')
            if sample_id is None and item.get('value') is not None:
                sample_id = Path(str(item['value'])).stem
            return f'braillebench:{sample_id or "unknown"}:0:0'
        content = item.get('content')
        if isinstance(content, list):
            call_id = _logical_call_id(content)
            if not call_id.endswith(':unknown:0:0'):
                return call_id
    return 'braillebench:unknown:0:0'


class BrailleBenchAPI(GPT4V):
    """OpenAI-compatible chat wrapper preserving successful empty responses."""

    def __init__(self, *args, **kwargs):
        explicit_api_base = kwargs.get('api_base')
        explicit_key = kwargs.get('key')
        super().__init__(*args, **kwargs)
        if explicit_api_base is not None:
            if explicit_api_base in APIBASES:
                self.api_base = APIBASES[explicit_api_base]
            elif explicit_api_base.startswith('http'):
                self.api_base = explicit_api_base
        if explicit_key is not None:
            self.key = explicit_key

    def prepare_itlist(self, inputs):
        content_list = []
        for msg in inputs:
            if msg['type'] == 'text' and msg['value']:
                content_list.append(dict(type='text', text=msg['value']))
            elif msg['type'] == 'image':
                with Image.open(msg['value']) as source_image:
                    image = source_image.convert('RGB')
                    url = _image_data_url(image)
                content_list.append(dict(
                    type='image_url',
                    image_url=dict(url=url, detail=self.img_detail),
                ))
        return content_list

    def generate_inner(self, inputs, system_prompt=None, **kwargs):
        call_id = kwargs.pop('logical_call_id', _logical_call_id(inputs))
        input_msgs = self.prepare_inputs(inputs, system_prompt)
        temperature = kwargs.pop('temperature', self.temperature)
        max_tokens = kwargs.pop('max_tokens', self.max_tokens)
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.key}',
            CALL_ID_HEADER: call_id,
        }
        payload = dict(
            model=self.model,
            messages=input_msgs,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        stream = payload.pop('stream', self.stream)
        if stream:
            payload['stream'] = True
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
            stream=stream,
        )
        _apply_response_charset(response, self.response_charset)
        ret_code = response.status_code
        ret_code = 0 if 200 <= int(ret_code) < 300 else ret_code
        answer = self.fail_msg
        if ret_code != 0:
            return ret_code, answer, response
        try:
            if stream and ret_code == 0:
                answer = _collect_streaming_content(response, verbose=self.verbose)
            else:
                message = json.loads(response.text)['choices'][0]['message']
                content = message.get('content')
                answer = '' if content is None else str(content)
        except Exception as err:
            logger.warning('Unable to parse BrailleBench API response: %s', err)
            raise RuntimeError(f'Unable to parse BrailleBench API response: {err}') from err
        return ret_code, _SuccessfulResponse(answer), response

    def generate(self, message, dataset=None):
        answer = super().generate(message)
        if isinstance(answer, _SuccessfulResponse):
            return str(answer)
        raise RuntimeError(f'BrailleBench API request exhausted {self.retry} attempts: {answer}')
