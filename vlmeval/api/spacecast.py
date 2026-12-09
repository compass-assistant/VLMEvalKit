"""SpaceCast-Bench API adapters.

The pinned evaluator sends the prepared JPEG bytes unchanged, uses OpenAI
image parts with only a data URL (no ``detail`` field), and keeps separately
returned CoT reasoning text.  These subclasses keep VLMEvalKit's native
``BaseAPI`` retry and scheduling behavior while reproducing that wire format.
"""

import base64
import json
import os
import threading
from pathlib import Path

import requests
from PIL import Image

from vlmeval.smp import get_logger
from .claude_sdk import ClaudeSDKAPI
from .gpt import GPT4V
from .openai_sdk import _apply_response_charset

logger = get_logger(__name__)

IMAGE_MEDIA_TYPES = {"JPEG": "image/jpeg", "PNG": "image/png"}
COMPLETED_EMPTY_RESPONSE = "\x00spacecast-completed-empty-response\x00"
TRANSPORT_FAILURE_MARKER = "\x00spacecast-transport-failure\x00"
CALL_ID_HEADER = "x-compassistant-judge-call-id"


class SpaceCastStreamError(RuntimeError):
    """An HTTP-success SSE stream that cannot be trusted as a completed answer."""


def logical_call_id(uid):
    """Stable identity for the single generation subcall of one evaluation round."""
    return f"spacecast:{uid}:0:0"


def _message_call_id(inputs):
    for item in inputs:
        if isinstance(item, dict) and item.get("spacecast_call_id"):
            return logical_call_id(item["spacecast_call_id"])
    return None


def _finalize_answer(model, answer):
    if getattr(model._request_state, "failed", True):
        raise RuntimeError(
            "SpaceCast-Bench model request exhausted native transport retries"
        )
    if answer == COMPLETED_EMPTY_RESPONSE:
        return ""
    return answer


def is_reasoning_chat_model(model):
    """GPT-5 and o-series chat names take max_completion_tokens and no temperature."""
    return (model or "").lower().startswith(("gpt-5", "o1", "o3", "o4"))


def should_omit_temperature(model):
    name = (model or "").lower()
    return is_reasoning_chat_model(model) or name.startswith(
        ("claude-opus-4", "claude-sonnet-4", "claude-sonnet-5", "claude-4")
    )


def _field(value, name):
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def _content_text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            else:
                text = getattr(item, "text", None) or getattr(item, "content", None)
                if text:
                    parts.append(str(text))
        return "".join(parts)
    return str(value)


def chunk_text(chunk, include_reasoning):
    """Text carried by one streamed chunk, mirroring the pinned evaluator."""
    if isinstance(chunk, str):
        return chunk
    fields = ("content", "reasoning_content", "text") if include_reasoning else ("content", "text")
    parts = []
    for choice in _field(chunk, "choices") or []:
        for container_name in ("delta", "message"):
            container = _field(choice, container_name)
            if container is None:
                continue
            for field in fields:
                text = _content_text(_field(container, field))
                if text:
                    parts.append(text)
        text = _content_text(_field(choice, "text"))
        if text:
            parts.append(text)
    return "".join(parts) or _content_text(_field(chunk, "content"))


def collect_streaming_text(response, include_reasoning, verbose=False):
    parts = []
    for line in response.iter_lines(decode_unicode=True):
        if not line:
            continue
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError as err:
            if verbose:
                logger.warning(f"Invalid streaming chunk: {data[:120]}")
            raise SpaceCastStreamError("Malformed streaming chunk") from err
        if isinstance(chunk, dict) and (
            chunk.get("error") is not None or chunk.get("type") == "error"
        ):
            raise SpaceCastStreamError("Stream returned an error object")
        text = chunk_text(chunk, include_reasoning)
        if text:
            parts.append(text)
    return "".join(parts).strip()


def _image_media_type(path):
    with Image.open(path) as image:
        media_type = IMAGE_MEDIA_TYPES.get(image.format)
    if not media_type:
        raise ValueError(f"Unsupported image format: {path}")
    return media_type


def _image_part(path):
    blob = Path(path).read_bytes()
    media_type = _image_media_type(str(path))
    encoded = base64.b64encode(blob).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{encoded}"}}


class SpaceCastOpenAIAPI(GPT4V):
    """OpenAI-compatible chat client with the SpaceCast-Bench request format."""

    is_api = True

    def split_thinking(self, response):
        """Keep the complete protocol response when SPLIT_THINK is enabled."""
        return response, ""

    def __init__(
        self,
        model="gpt-3.5-turbo-0613",
        include_reasoning=True,
        omit_temperature=None,
        **kwargs,
    ):
        supplied_api_base = kwargs.get("api_base")
        supplied_key = kwargs.get("key")
        self.include_reasoning = bool(include_reasoning)
        self.omit_temperature = (
            should_omit_temperature(model)
            if omit_temperature is None
            else bool(omit_temperature)
        )
        kwargs.setdefault("img_detail", "low")
        kwargs["fail_msg"] = TRANSPORT_FAILURE_MARKER
        super().__init__(model=model, **kwargs)
        if supplied_api_base is not None:
            self.api_base = supplied_api_base
        if supplied_key is not None:
            self.key = supplied_key
        self._request_state = threading.local()

    def generate(self, message, dataset=None):
        self._request_state.failed = True
        return _finalize_answer(self, super().generate(message))

    def prepare_itlist(self, inputs):
        content = []
        for message in inputs:
            if message["type"] == "text":
                if message["value"]:
                    content.append({"type": "text", "text": message["value"]})
            elif message["type"] == "image":
                content.append(_image_part(message["value"]))
            else:
                raise ValueError(f"Unsupported input type: {message['type']}")
        if not content:
            raise ValueError("SpaceCast-Bench requests require text or image content")
        return content

    def generate_inner(self, inputs, system_prompt=None, **kwargs):
        self._request_state.failed = True
        call_id = _message_call_id(inputs)
        input_msgs = self.prepare_inputs(inputs, system_prompt)
        temperature = kwargs.pop("temperature", self.temperature)
        max_tokens = kwargs.pop("max_tokens", self.max_tokens)
        extra_body = kwargs.pop("extra_body", None)
        if isinstance(extra_body, dict):
            kwargs.update(extra_body)

        payload = {"model": self.model, "messages": input_msgs}
        if is_reasoning_chat_model(self.model):
            payload["max_completion_tokens"] = max_tokens
        else:
            payload["max_tokens"] = max_tokens
            if not self.omit_temperature:
                payload["temperature"] = temperature
        payload.update(kwargs)
        payload["stream"] = True

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.key}",
        }
        if call_id:
            headers[CALL_ID_HEADER] = call_id
        proxies = {}
        if os.getenv("http_proxy"):
            proxies["http"] = os.getenv("http_proxy")
        if os.getenv("https_proxy"):
            proxies["https"] = os.getenv("https_proxy")
        proxies = proxies or None

        response = requests.post(
            self.api_base,
            headers=headers,
            data=json.dumps(payload),
            proxies=proxies,
            timeout=self.timeout * 1.1,
            stream=True,
        )
        _apply_response_charset(response, self.response_charset)
        ret_code = response.status_code
        ret_code = 0 if 200 <= int(ret_code) < 300 else ret_code
        answer = self.fail_msg
        try:
            if ret_code == 0:
                answer = collect_streaming_text(
                    response, self.include_reasoning, verbose=self.verbose
                )
                if not answer:
                    answer = COMPLETED_EMPTY_RESPONSE
                self._request_state.failed = False
            else:
                if self.verbose:
                    logger.error(response.text if hasattr(response, "text") else response)
        except Exception as err:
            ret_code = -1
            answer = self.fail_msg
            logger.error(f"{type(err)}: {err}")
            if self.verbose:
                logger.error(response.text if hasattr(response, "text") else response)
        return ret_code, answer, response


class SpaceCastAnthropicAPI(ClaudeSDKAPI):
    """Anthropic Messages client with SpaceCast-Bench media and text handling."""

    is_api = True

    def split_thinking(self, response):
        """Keep the complete protocol response when SPLIT_THINK is enabled."""
        return response, ""

    def __init__(self, *args, **kwargs):
        kwargs["fail_msg"] = TRANSPORT_FAILURE_MARKER
        super().__init__(*args, **kwargs)
        self._request_state = threading.local()

    def generate(self, message, dataset=None, **kwargs):
        self._request_state.failed = True
        return _finalize_answer(
            self, super().generate(message, dataset=dataset, **kwargs)
        )

    def prepare_itlist(self, inputs, max_image_dimension=None):
        content = []
        for message in inputs:
            if message["type"] == "text":
                if message["value"].strip():
                    content.append({"type": "text", "text": message["value"]})
            elif message["type"] == "image":
                path = Path(message["value"])
                media_type = _image_media_type(str(path))
                content.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": base64.b64encode(path.read_bytes()).decode("ascii"),
                        },
                    }
                )
            else:
                raise ValueError(f"Unsupported input type: {message['type']}")
        if not content:
            raise ValueError("SpaceCast-Bench requests require text or image content")
        return content

    def generate_inner(self, inputs, dataset=None, system_prompt=None, **kwargs):
        self._request_state.failed = True
        call_id = _message_call_id(inputs)
        stream = kwargs.pop("stream", self.stream)
        thinking = kwargs.pop("thinking", self.thinking)
        effort = kwargs.pop("effort", self.effort)
        max_tokens = kwargs.pop("max_tokens", self.default_kwargs.get("max_tokens", 16384))
        messages, system_prompt = self.prepare_inputs(inputs, system_prompt)
        payload = dict(model=self.model, messages=messages, max_tokens=max_tokens, **kwargs)
        if call_id:
            payload["extra_headers"] = {CALL_ID_HEADER: call_id}
        if system_prompt is not None:
            payload["system"] = system_prompt
        if thinking is not None:
            payload["thinking"] = thinking
        if effort is not None:
            payload["output_config"] = {
                **(payload.get("output_config") or {}),
                "effort": effort,
            }
        try:
            if stream:
                with self.client.messages.stream(**payload) as message_stream:
                    response = message_stream.get_final_message()
            else:
                response = self.client.messages.create(**payload)
            answer = "\n".join(
                block.text
                for block in response.content
                if block.type == "text" and getattr(block, "text", None)
            ).strip()
            if not answer:
                answer = COMPLETED_EMPTY_RESPONSE
            self._request_state.failed = False
            return 0, answer, response.model_dump_json()
        except Exception as err:
            if self.verbose:
                logger.error(f"{type(err).__name__}: {err}")
            return -1, self.fail_msg, str(err)
