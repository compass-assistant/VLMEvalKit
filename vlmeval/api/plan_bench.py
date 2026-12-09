"""Plan-Bench API adapter for benchmark-frozen request and response semantics."""
import hashlib
import json
import os
import threading

import requests

from vlmeval.smp import get_logger
from .gpt import OpenAIWrapper, _collect_streaming_content
from .openai_sdk import _apply_response_charset

logger = get_logger(__name__)

EMPTY_COMPLETION_SENTINEL = '\x00compassistant-plan-bench-empty-completion\x00'
REQUEST_FAILURE_SENTINEL = '\x00compassistant-plan-bench-request-failure\x00'


class PlanBenchRequestError(RuntimeError):
    """Raised when a Plan-Bench model request is exhausted without a response."""


def _fallback_call_id(message):
    try:
        material = json.dumps(message, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        material = repr(message)
    digest = hashlib.sha256(material.encode('utf-8')).hexdigest()[:32]
    return f'plan-bench:auto:{digest}'


class PlanBenchOpenAIWrapper(OpenAIWrapper):
    """OpenAI-compatible wrapper preserving Plan-Bench call identity and answer semantics.

    Successful empty completions are returned as empty strings and are not regenerated.
    Transport failures are retried by the native ``BaseAPI.generate`` loop, and an
    exhausted failure raises instead of becoming a scored answer.  The native loop
    treats any answer containing ``fail_msg`` as a failed attempt, so the adapter
    installs an opaque failure marker that completed completions can never contain;
    refusal text such as ``Failed to obtain answer via API.`` is returned as-is.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('fail_msg', REQUEST_FAILURE_SENTINEL)
        super().__init__(*args, **kwargs)
        self._plan_bench_call_state = threading.local()

    def generate(self, message, dataset=None, call_id=None, **kwargs):
        if call_id is None:
            call_id = getattr(message, 'plan_bench_call_id', None)
        if call_id is None:
            call_id = _fallback_call_id(message)
        self._plan_bench_call_state.call_id = str(call_id)
        answer = super().generate(message, **kwargs)
        if answer == EMPTY_COMPLETION_SENTINEL:
            return ''
        if answer is None or answer == self.fail_msg:
            raise PlanBenchRequestError(
                f'Plan-Bench request {call_id} failed after {self.retry} attempts.'
            )
        return answer

    def generate_inner(self, inputs, system_prompt=None, **kwargs):
        input_msgs = self.prepare_inputs(inputs, system_prompt)
        temperature = kwargs.pop('temperature', self.temperature)
        max_tokens = kwargs.pop('max_tokens', self.max_tokens)
        extra_body = kwargs.pop('extra_body', None)

        if self.use_azure:
            headers = {'Content-Type': 'application/json', 'api-key': self.key}
        elif 'internvl2-pro' in self.model:
            headers = {'Content-Type': 'application/json', 'Authorization': self.key}
        else:
            headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {self.key}'}
        if hasattr(self, 'baidu_appid'):
            headers['appid'] = self.baidu_appid
        call_id = getattr(self._plan_bench_call_state, 'call_id', None)
        if call_id:
            headers['x-compassistant-judge-call-id'] = call_id

        payload = dict(
            model=self.model,
            messages=input_msgs,
            n=1,
            **kwargs)
        if 'claude' not in self.model.lower():
            payload['temperature'] = temperature
        if extra_body:
            payload.update(extra_body)
        stream = payload.pop('stream', self.stream)

        if self.is_max_completion_tokens:
            payload['max_completion_tokens'] = max_tokens
            payload.pop('temperature')
        else:
            payload['max_tokens'] = max_tokens

        if 'gemini' in self.model:
            payload.pop('max_tokens')
            payload.pop('n')
            payload['reasoning_effort'] = 'low'

        if 'claude' in self.model.lower():
            payload.pop('temperature', None)
            payload.pop('n', None)
            payload.setdefault('thinking', {'type': 'adaptive'})
            payload.setdefault('output_config', {'effort': 'high'})

        if 'openai.com' not in self.api_base and payload.get('n') == 1:
            payload.pop('n', None)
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
        ret_code = 0 if (200 <= int(ret_code) < 300) else ret_code
        if ret_code != 0:
            if self.verbose:
                logger.info(f'Plan-Bench request {call_id} failed with HTTP {ret_code}.')
            return ret_code, self.fail_msg, response

        try:
            if stream:
                answer = _collect_streaming_content(response, verbose=self.verbose)
            else:
                resp_struct = json.loads(response.text)
                content = resp_struct['choices'][0]['message']['content']
                if content is None:
                    content = ''
                if not isinstance(content, str):
                    raise TypeError(f'Unexpected message.content type: {type(content).__name__}')
                answer = content.strip()
        except Exception as err:  # noqa: BLE001
            if self.verbose:
                logger.error(f'{type(err)}: {err}')
                logger.error(response.text if hasattr(response, 'text') else response)
            return ret_code, self.fail_msg, response

        if answer == '':
            answer = EMPTY_COMPLETION_SENTINEL
        return ret_code, answer, response


class PlanBenchGPT4V(PlanBenchOpenAIWrapper):
    """Named model class used by the frozen Plan-Bench run configuration."""

