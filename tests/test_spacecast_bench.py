import base64
import io
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
import pytest
from PIL import Image

from vlmeval.api.spacecast import (
    CALL_ID_HEADER,
    SpaceCastAnthropicAPI,
    SpaceCastOpenAIAPI,
    chunk_text,
)
from vlmeval.dataset import SUPPORTED_DATASETS
from vlmeval.dataset.spacecast import SpaceCastBench
from vlmeval.dataset.utils.spacecast import (
    SYSTEM_PROMPT,
    build_prompt,
    parse_response,
    prepare_image,
    protocol_hash,
)
from vlmeval.smp import dump


REPO = Path(__file__).resolve().parents[1]
OFFICIAL_PROTOCOL_HASH = "007cfdbf07c48691d32223a41523df63545182103f177ed2e58eda1e4e810322"


def _png_bytes(color="navy", size=(160, 120)):
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, format="PNG")
    return out.getvalue()


def _record(uid, question, answer, multi, source_type, level, image_name, aux):
    names = [image_name, *aux]
    return {
        "question_uid": uid,
        "dataset": "scannet",
        "scene_id": "scene0000_00",
        "level": level,
        "type": {
            "direction_agent": "Camera Direction",
            "object_move_agent": "Move Camera Direction",
        }[source_type],
        "question_type": {
            "direction_agent": "Camera Direction",
            "object_move_agent": "Move Camera Direction",
        }[source_type],
        "source_type": source_type,
        "task": "diagnostic",
        "question": question,
        "options": ["left", "right", "front", "back"],
        "option_labels": ["A", "B", "C", "D"],
        "answer": answer,
        "multi_select": multi,
        "correct_values": [["left", "right", "front", "back"][ord(letter) - 65] for letter in answer],
        "image_name": image_name,
        "auxiliary_image_names": aux,
        "image_paths": [f"scannet/scene0000_00/{name}" for name in names],
        "relation_unchanged": False,
        "source_record_json": "{}",
        "main_image_a_name": image_name if len(names) > 1 else None,
        "main_image_b_name": names[-1] if len(names) > 1 else None,
        "bridge_view_names": names[1:-1],
        "image_roles": ["main_a", "bridge", "main_b"] if len(names) == 3 else (
            ["main_a", "main_b"] if len(names) == 2 else ["image"]
        ),
    }


def _write_parquet(path, records=None, image_blobs=None, embedded_paths=None):
    records = records or [
        _record("q-single", "Pick one camera direction.", ["A"], False, "direction_agent", "L1", "a.png", []),
        _record(
            "q-multi", "Pick multiple camera directions.", ["A", "C"], True,
            "object_move_agent", "L2", "b.png", ["c.png"],
        ),
    ]
    rows = []
    for record in records:
        row = dict(record)
        names = [record["image_name"], *record["auxiliary_image_names"]]
        blobs = image_blobs.get(record["question_uid"]) if image_blobs else None
        blobs = blobs or [_png_bytes() for _ in names]
        paths = embedded_paths.get(record["question_uid"]) if embedded_paths else record["image_paths"]
        row["images"] = [
            {"bytes": blob, "path": embedded_path}
            for blob, embedded_path in zip(blobs, paths)
        ]
        rows.append(row)
    schema = pa.schema(
        [
            ("images", pa.list_(pa.struct([("bytes", pa.binary()), ("path", pa.string())]))),
            ("question_uid", pa.string()),
            ("dataset", pa.string()),
            ("scene_id", pa.string()),
            ("level", pa.string()),
            ("type", pa.string()),
            ("question_type", pa.string()),
            ("source_type", pa.string()),
            ("task", pa.string()),
            ("question", pa.string()),
            ("options", pa.list_(pa.string())),
            ("option_labels", pa.list_(pa.string())),
            ("answer", pa.list_(pa.string())),
            ("multi_select", pa.bool_()),
            ("correct_values", pa.list_(pa.string())),
            ("image_name", pa.string()),
            ("auxiliary_image_names", pa.list_(pa.string())),
            ("image_paths", pa.list_(pa.string())),
            ("relation_unchanged", pa.bool_()),
            ("source_record_json", pa.string()),
            ("main_image_a_name", pa.string()),
            ("main_image_b_name", pa.string()),
            ("bridge_view_names", pa.list_(pa.string())),
            ("image_roles", pa.list_(pa.string())),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


def test_spacecast_parser_prompt_protocol_and_registration():
    assert "SpaceCast-Bench" in SUPPORTED_DATASETS
    row = {
        "question": "Which option?", "options": ["first", "second", "third"],
        "multi_select": False,
    }
    assert parse_response("Reasoning: x.\nAnswer: B", row) == ["B"]
    assert parse_response("Answer: second", row) == ["B"]
    multi = {"question": "Which options?", "options": ["first", "second", "third"], "multi_select": True}
    assert parse_response("Answer: C and A", multi) == ["A", "C"]
    assert parse_response("No option is recoverable.", row) is None
    assert protocol_hash() == OFFICIAL_PROTOCOL_HASH
    assert build_prompt(row, "cot").endswith("Answer: <single letter>")
    assert build_prompt(multi, "direct").endswith(
        "Answer with the correct letter(s) only, comma-separated if more than one. Do not explain."
    )


def test_spacecast_image_preprocessing_and_openai_wire_format(tmp_path):
    source = io.BytesIO()
    Image.new("RGB", (2000, 1500), "forestgreen").save(source, format="PNG")
    prepared = prepare_image(source.getvalue())
    with Image.open(io.BytesIO(prepared)) as image:
        assert image.format == "JPEG"
        assert image.size == (1280, 960)
    expected = io.BytesIO()
    with Image.open(io.BytesIO(source.getvalue())) as image:
        expected_image = image.convert("RGB")
        expected_image.thumbnail((1280, 1280))
        expected_image.save(expected, format="JPEG", quality=90)
    assert prepared == expected.getvalue()

    image_path = tmp_path / "prepared.jpg"
    image_path.write_bytes(prepared)
    adapter = SpaceCastOpenAIAPI(
        model="mock-spacecast",
        api_base="http://127.0.0.1:1/v1/chat/completions",
        key="test-key",
        retry=1,
        verbose=False,
        include_reasoning=True,
    )
    content = adapter.prepare_itlist(
        [{"type": "text", "value": "Question"}, {"type": "image", "value": str(image_path)}]
    )
    assert content[0] == {"type": "text", "text": "Question"}
    assert content[1]["type"] == "image_url"
    assert set(content[1]["image_url"]) == {"url"}
    encoded = content[1]["image_url"]["url"].split(",", 1)[1]
    assert base64.b64decode(encoded) == prepared

    reasoning_chunk = {
        "choices": [
            {"delta": {"reasoning_content": "Considered the views. "}}
        ]
    }
    answer_chunk = {
        "choices": [{"delta": {"content": "Reasoning: mock.\nAnswer: A"}}]
    }
    assert chunk_text(reasoning_chunk, True) == "Considered the views. "
    assert chunk_text(reasoning_chunk, False) == ""
    assert chunk_text(answer_chunk, True) == "Reasoning: mock.\nAnswer: A"


class _AdapterResponse:
    headers = {"Content-Type": "text/event-stream"}
    encoding = "utf-8"

    def __init__(self, status_code, lines=(), text=""):
        self.status_code = status_code
        self._lines = list(lines)
        self.text = text

    def iter_lines(self, decode_unicode=True):
        return iter(self._lines)


def test_spacecast_completed_empty_and_failed_http_responses():
    message = [{"type": "text", "value": "Prompt", "spacecast_call_id": "q-1"}]
    empty_stream = [
        "data: " + json.dumps(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        ),
        "data: [DONE]",
    ]

    adapter = SpaceCastOpenAIAPI(
        model="mock-spacecast",
        api_base="http://127.0.0.1:1/v1/chat/completions",
        key="test-key",
        retry=3,
        wait=0,
        timeout=10,
        include_reasoning=True,
        max_tokens=3072,
        system_prompt=SYSTEM_PROMPT,
        verbose=False,
    )
    completed_requests = []

    def completed_post(*args, **kwargs):
        completed_requests.append(kwargs)
        return _AdapterResponse(200, empty_stream)

    with patch("vlmeval.api.spacecast.requests.post", completed_post):
        assert adapter.generate(message=message, dataset="SpaceCast-Bench") == ""
    assert len(completed_requests) == 1
    assert completed_requests[0]["headers"][CALL_ID_HEADER] == "spacecast:q-1:0:0"

    failed_adapter = SpaceCastOpenAIAPI(
        model="mock-spacecast",
        api_base="http://127.0.0.1:1/v1/chat/completions",
        key="test-key",
        retry=2,
        wait=0,
        timeout=10,
        include_reasoning=True,
        max_tokens=3072,
        system_prompt=SYSTEM_PROMPT,
        verbose=False,
    )
    failed_requests = []
    error_body = json.dumps(
        {"choices": [{"message": {"content": "Reasoning: invalid.\nAnswer: A"}}]}
    )

    def failed_post(*args, **kwargs):
        failed_requests.append(kwargs)
        return _AdapterResponse(500, text=error_body)

    with patch("vlmeval.api.spacecast.requests.post", failed_post):
        with pytest.raises(RuntimeError, match="exhausted native transport retries"):
            failed_adapter.generate(message=message, dataset="SpaceCast-Bench")
    assert len(failed_requests) == 2


def test_spacecast_explicit_endpoint_survives_ernie_parent_defaults():
    configured_endpoint = "http://127.0.0.1:1/configured/chat/completions"
    stream = [
        "data: " + json.dumps({"choices": [{"delta": {"content": "Answer: A"}}]}),
        "data: [DONE]",
    ]
    requests_made = []

    def post(url, **kwargs):
        requests_made.append((url, kwargs))
        return _AdapterResponse(200, stream)

    adapter = SpaceCastOpenAIAPI(
        model="ernie-spacecast",
        api_base=configured_endpoint,
        key="configured-key",
        retry=1,
        wait=0,
        timeout=10,
        include_reasoning=False,
        max_tokens=3072,
        system_prompt=SYSTEM_PROMPT,
        verbose=False,
    )
    assert adapter.api_base == configured_endpoint
    assert adapter.key == "configured-key"
    with patch("vlmeval.api.spacecast.requests.post", post):
        assert adapter.generate(
            message=[{"type": "text", "value": "Prompt", "spacecast_call_id": "q-ernie"}],
            dataset="SpaceCast-Bench",
        ) == "Answer: A"
    assert requests_made[0][0] == configured_endpoint
    assert requests_made[0][1]["headers"]["Authorization"] == "Bearer configured-key"


def _streaming_adapter(retry=2):
    return SpaceCastOpenAIAPI(
        model="mock-spacecast",
        api_base="http://127.0.0.1:1/v1/chat/completions",
        key="test-key",
        retry=retry,
        wait=0,
        timeout=10,
        include_reasoning=True,
        max_tokens=3072,
        system_prompt=SYSTEM_PROMPT,
        verbose=False,
    )


def test_spacecast_stream_errors_are_transport_failures():
    message = [{"type": "text", "value": "Prompt", "spacecast_call_id": "q-error"}]
    partial_chunk = {"choices": [{"delta": {"content": "Reasoning: partial."}}]}
    error_chunk = {"error": {"message": "upstream failed"}}
    scenarios = [
        [
            "data: " + json.dumps(partial_chunk),
            "data: " + json.dumps(error_chunk),
        ],
        ["data: {not-json"],
    ]
    for lines in scenarios:
        adapter = _streaming_adapter()
        requests_made = []

        def post(*args, _lines=lines, **kwargs):
            requests_made.append(kwargs)
            return _AdapterResponse(200, _lines)

        with patch("vlmeval.api.spacecast.requests.post", post):
            with pytest.raises(RuntimeError, match="exhausted native transport retries"):
                adapter.generate(message=message, dataset="SpaceCast-Bench")
        assert len(requests_made) == 2


def test_spacecast_completed_answer_with_failure_phrase_is_single_parse():
    phrase = "Reasoning: Failed to obtain answer on the first pass.\nAnswer: A"
    stream = [
        "data: " + json.dumps({"choices": [{"delta": {"content": phrase}}]}),
        "data: [DONE]",
    ]
    adapter = _streaming_adapter(retry=99)
    requests_made = []

    def post(*args, **kwargs):
        requests_made.append(kwargs)
        return _AdapterResponse(200, stream)

    with patch("vlmeval.api.spacecast.requests.post", post):
        assert adapter.generate(
            message=[
                {"type": "text", "value": "Prompt", "spacecast_call_id": "q-phrase"}
            ],
            dataset="SpaceCast-Bench",
        ) == phrase
    assert len(requests_made) == 1


def test_spacecast_anthropic_adapter_payload(tmp_path, monkeypatch):
    image_path = tmp_path / "view.jpg"
    prepared = prepare_image(_png_bytes())
    image_path.write_bytes(prepared)

    recorded = []
    created = {}

    class _Block:
        def __init__(self, kind, text):
            self.type = kind
            self.text = text

    class _Response:
        content = [_Block("text", "A"), _Block("thinking", "hidden"), _Block("text", "C")]

        def model_dump_json(self):
            return "{}"

    class _Messages:
        def create(self, **kwargs):
            recorded.append(kwargs)
            return _Response()

    class _Client:
        def __init__(self):
            self.messages = _Messages()

    def _create_client(**kwargs):
        created.update(kwargs)
        return _Client()

    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", _create_client)
    adapter = SpaceCastAnthropicAPI(
        model="claude-test",
        api_base="http://127.0.0.1:1/v1/messages",
        key="test-key",
        retry=99,
        timeout=30,
        max_tokens=3072,
        system_prompt=SYSTEM_PROMPT,
        temperature=0.0,
        verbose=False,
    )
    assert created == {
        "base_url": "http://127.0.0.1:1",
        "api_key": "test-key",
        "timeout": 30,
        "max_retries": 0,
    }
    assert adapter.retry == 99
    result = adapter.generate(
        [{"type": "image", "value": str(image_path)}, {"type": "text", "value": "Prompt"}],
        dataset="SpaceCast-Bench",
    )
    assert result == "A\nC"
    assert len(recorded) == 1
    payload = recorded[0]
    assert payload["model"] == "claude-test"
    assert payload["system"] == SYSTEM_PROMPT
    assert payload["max_tokens"] == 3072
    assert payload["temperature"] == 0.0
    assert "stream" not in payload
    content = payload["messages"][0]["content"]
    assert [part["type"] for part in content] == ["image", "text"]
    assert content[0]["source"]["media_type"] == "image/jpeg"
    assert base64.b64decode(content[0]["source"]["data"]) == prepared
    assert content[1]["text"] == "Prompt"


def test_spacecast_loader_prompt_images_and_scoring(tmp_path):
    parquet_path = tmp_path / "spacecast.parquet"
    _write_parquet(parquet_path)
    dataset = SpaceCastBench(
        parquet_path=str(parquet_path),
        cache_dir=str(tmp_path / "cache"),
        verify_sha256=False,
    )
    assert list(dataset.data["index"]) == ["q-single", "q-multi"]
    messages = dataset.build_prompt(1)
    assert [message["type"] for message in messages] == ["text", "image", "image"]
    assert messages[0]["value"] == build_prompt(dataset.data.iloc[1], "cot")
    for image_message in messages[1:]:
        with Image.open(image_message["value"]) as image:
            assert image.format == "JPEG"
            assert image.size == (160, 120)

    predictions = tmp_path / "predictions.json"
    predictions.write_text(
        json.dumps(
            [
                {"index": "q-single", "prediction": "Reasoning: one view.\nAnswer: A"},
                {"index": "q-multi", "prediction": "A, C"},
            ]
        ),
        encoding="utf-8",
    )
    metrics = dataset.evaluate(str(predictions))
    assert metrics["overall"]["accuracy"] == 1.0
    assert metrics["evaluation_scope"] == "nonstandard"
    assert metrics["macro_type_accuracy"] is None
    detail_path = predictions.with_name("predictions_results.json")
    details = json.loads(detail_path.read_text(encoding="utf-8"))
    assert [row["correct"] for row in details] == [True, True]
    assert [row["parsed_prediction"] for row in details] == [["A"], ["A", "C"]]


def test_spacecast_empty_response_status(tmp_path):
    parquet_path = tmp_path / "spacecast.parquet"
    _write_parquet(parquet_path)
    dataset = SpaceCastBench(
        parquet_path=str(parquet_path),
        cache_dir=str(tmp_path / "cache"),
        verify_sha256=False,
    )
    predictions = tmp_path / "predictions.json"
    predictions.write_text(
        json.dumps(
            [
                {"index": "q-single", "prediction": ""},
                {"index": "q-multi", "prediction": "A, C"},
            ]
        ),
        encoding="utf-8",
    )
    metrics = dataset.evaluate(str(predictions))
    assert metrics["overall"]["error"] == 1
    assert metrics["error_types"] == {"EmptyResponseError": 1}
    details = json.loads(
        predictions.with_name("predictions_results.json").read_text(encoding="utf-8")
    )
    assert [row["status"] for row in details] == ["error", "valid"]


def test_spacecast_report_uses_effective_generation_settings(tmp_path):
    parquet_path = tmp_path / "spacecast.parquet"
    _write_parquet(parquet_path)
    predictions = tmp_path / "predictions.json"
    predictions.write_text(
        json.dumps(
            [
                {"index": "q-single", "prediction": "Reasoning: one view.\nAnswer: A"},
                {"index": "q-multi", "prediction": "A, C"},
            ]
        ),
        encoding="utf-8",
    )
    dataset = SpaceCastBench(
        parquet_path=str(parquet_path),
        cache_dir=str(tmp_path / "cache"),
        verify_sha256=False,
        generation_settings={
            "api_provider": "openai_chat",
            "model": "gpt-5-mini",
            "timeout": 45,
            "max_tokens": 3072,
            "token_param": "max_completion_tokens",
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "seed": None,
            "thinking": "default",
            "thinking_request": {},
            "base_url": "https://secret.invalid",
            "api_key": "secret",
        },
    )
    settings = dataset.evaluate(str(predictions))["settings"]
    assert settings["generation_source"] == "configured"
    assert settings["model"] == "gpt-5-mini"
    assert settings["token_param"] == "max_completion_tokens"
    assert settings["temperature"] is None
    assert settings["thinking"] == "default"
    assert settings["thinking_request"] == {}
    assert "base_url" not in settings
    assert "api_key" not in settings

    offline = SpaceCastBench(
        parquet_path=str(parquet_path),
        cache_dir=str(tmp_path / "cache"),
        verify_sha256=False,
    )
    offline_settings = offline.evaluate(str(predictions))["settings"]
    assert offline_settings["generation_source"] == "unavailable"
    assert offline_settings["model"] is None
    assert offline_settings["token_param"] is None
    assert offline_settings["temperature"] is None


def test_spacecast_completed_failure_phrase_is_parsed_not_aborted(tmp_path):
    parquet_path = tmp_path / "spacecast.parquet"
    _write_parquet(parquet_path)
    dataset = SpaceCastBench(
        parquet_path=str(parquet_path),
        cache_dir=str(tmp_path / "cache"),
        verify_sha256=False,
    )
    predictions = tmp_path / "predictions.json"
    predictions.write_text(
        json.dumps(
            [
                {
                    "index": "q-single",
                    "prediction": (
                        "Reasoning: Failed to obtain answer on the first pass.\n"
                        "Answer: A"
                    ),
                },
                {
                    "index": "q-multi",
                    "prediction": (
                        "Reasoning: Failed to obtain answer once; retried.\n"
                        "Answer: A, C"
                    ),
                },
            ]
        ),
        encoding="utf-8",
    )
    metrics = dataset.evaluate(str(predictions))
    assert metrics["overall"]["accuracy"] == 1.0
    assert metrics["overall"]["invalid"] == 0
    details = json.loads(
        predictions.with_name("predictions_results.json").read_text(encoding="utf-8")
    )
    assert [row["parsed_prediction"] for row in details] == [["A"], ["A", "C"]]


def test_spacecast_direct_invalid_completion_is_an_error(tmp_path):
    parquet_path = tmp_path / "spacecast.parquet"
    _write_parquet(parquet_path)
    dataset = SpaceCastBench(
        mode="direct",
        parquet_path=str(parquet_path),
        cache_dir=str(tmp_path / "cache"),
        verify_sha256=False,
    )
    predictions = tmp_path / "predictions.json"
    predictions.write_text(
        json.dumps(
            [
                {"index": "q-single", "prediction": "No recoverable option."},
                {"index": "q-multi", "prediction": "A, C"},
            ]
        ),
        encoding="utf-8",
    )
    metrics = dataset.evaluate(str(predictions))
    assert metrics["overall"]["error"] == 1
    assert metrics["overall"]["invalid"] == 0
    assert metrics["error_types"] == {"invalid_direct_response": 1}
    details = json.loads(
        predictions.with_name("predictions_results.json").read_text(encoding="utf-8")
    )
    assert details[0]["status"] == "error"
    assert details[0]["prediction"] is None
    assert details[0]["error_type"] == "invalid_direct_response"


def test_spacecast_prediction_table_preserves_stored_fields(tmp_path):
    parquet_path = tmp_path / "spacecast.parquet"
    _write_parquet(parquet_path)
    dataset = SpaceCastBench(
        parquet_path=str(parquet_path),
        cache_dir=str(tmp_path / "cache"),
        verify_sha256=False,
    )
    predictions = tmp_path / "predictions.json"
    predictions.write_text(
        json.dumps(
            [
                {
                    "index": "q-single",
                    "prediction": None,
                    "raw_response": "backend detail",
                    "status": "error",
                    "error_type": "TimeoutError",
                    "error_status": 504,
                },
                {
                    "index": "q-multi",
                    "prediction": "A,A",
                    "raw_response": "Answer: A, C",
                },
            ]
        ),
        encoding="utf-8",
    )
    metrics = dataset.evaluate(str(predictions))
    assert metrics["overall"]["error"] == 1
    assert metrics["overall"]["invalid"] == 1
    assert metrics["error_types"] == {"TimeoutError (504)": 1}
    details = json.loads(
        predictions.with_name("predictions_results.json").read_text(encoding="utf-8")
    )
    assert details[0]["status"] == "error"
    assert details[0]["prediction"] is None
    assert details[0]["error_type"] == "TimeoutError"
    assert details[0]["error_status"] == 504
    assert details[1]["status"] == "invalid"
    assert details[1]["parsed_prediction"] is None

    raw_fallback = tmp_path / "raw_fallback.json"
    raw_fallback.write_text(
        json.dumps(
            [
                {"index": "q-single", "prediction": None, "raw_response": "Answer: A"},
                {"index": "q-multi", "prediction": "A, C", "raw_response": None},
            ]
        ),
        encoding="utf-8",
    )
    metrics = dataset.evaluate(str(raw_fallback))
    assert metrics["overall"]["accuracy"] == 1.0
    assert metrics["overall"]["invalid"] == 0

    stored_only = tmp_path / "stored_only.json"
    stored_only.write_text(
        json.dumps(
            [
                {"question_uid": "q-single", "prediction": "A"},
                {"question_uid": "q-multi", "prediction": "A,A"},
            ]
        ),
        encoding="utf-8",
    )
    metrics = dataset.evaluate(str(stored_only))
    assert metrics["overall"]["accuracy"] == 0.5
    assert metrics["overall"]["invalid"] == 1


def test_spacecast_persisted_invalid_predictions_keep_raw_text(tmp_path):
    parquet_path = tmp_path / "spacecast.parquet"
    _write_parquet(parquet_path)

    blank_predictions = tmp_path / "blank_persisted.json"
    blank_predictions.write_text(
        json.dumps(
            [
                {"question_uid": "q-single", "prediction": "", "raw_response": None},
                {"question_uid": "q-multi", "prediction": "A, C", "raw_response": None},
            ]
        ),
        encoding="utf-8",
    )
    dataset = SpaceCastBench(
        parquet_path=str(parquet_path),
        cache_dir=str(tmp_path / "cache"),
        verify_sha256=False,
    )
    metrics = dataset.evaluate(str(blank_predictions))
    assert metrics["overall"]["invalid"] == 1
    assert metrics["overall"]["error"] == 0
    assert metrics["error_types"] == {}
    details = json.loads(
        blank_predictions.with_name("blank_persisted_results.json").read_text(
            encoding="utf-8"
        )
    )
    assert details[0]["status"] == "invalid"
    assert details[0]["prediction"] == ""

    direct_predictions = tmp_path / "direct_persisted.json"
    direct_predictions.write_text(
        json.dumps(
            [
                {
                    "question_uid": "q-single",
                    "prediction": None,
                    "raw_response": "No recoverable option.",
                },
                {"question_uid": "q-multi", "prediction": ["A", "C"], "raw_response": None},
            ]
        ),
        encoding="utf-8",
    )
    direct_dataset = SpaceCastBench(
        mode="direct",
        parquet_path=str(parquet_path),
        cache_dir=str(tmp_path / "cache"),
        verify_sha256=False,
    )
    metrics = direct_dataset.evaluate(str(direct_predictions))
    assert metrics["overall"]["invalid"] == 1
    assert metrics["overall"]["error"] == 0
    assert metrics["error_types"] == {}
    details = json.loads(
        direct_predictions.with_name("direct_persisted_results.json").read_text(
            encoding="utf-8"
        )
    )
    assert details[0]["status"] == "invalid"
    assert details[0]["prediction"] == "No recoverable option."


def test_spacecast_empty_prediction_inputs_and_spreadsheet_empty(tmp_path):
    parquet_path = tmp_path / "spacecast.parquet"
    _write_parquet(parquet_path)
    dataset = SpaceCastBench(
        parquet_path=str(parquet_path),
        cache_dir=str(tmp_path / "cache"),
        verify_sha256=False,
    )
    empty_predictions = tmp_path / "empty.json"
    empty_predictions.write_text("[]", encoding="utf-8")
    metrics = dataset.evaluate(str(empty_predictions))
    assert metrics["overall"]["accuracy"] == 0.0
    assert metrics["overall"]["missing"] == 2

    null_predictions = tmp_path / "null.json"
    null_predictions.write_text(
        json.dumps(
            [
                {"index": "q-single", "prediction": None},
                {"index": "q-multi", "prediction": "A, C"},
            ]
        ),
        encoding="utf-8",
    )
    metrics = dataset.evaluate(str(null_predictions))
    assert metrics["overall"]["invalid"] == 1
    assert metrics["overall"]["error"] == 0

    spreadsheet_rows = pd.DataFrame(
        [
            {"index": "q-single", "prediction": ""},
            {"index": "q-multi", "prediction": "A, C"},
        ]
    )
    for suffix in ("tsv", "xlsx"):
        spreadsheet_predictions = tmp_path / f"predictions.{suffix}"
        dump(spreadsheet_rows, str(spreadsheet_predictions))
        metrics = dataset.evaluate(str(spreadsheet_predictions))
        assert metrics["overall"]["error"] == 1
        assert metrics["error_types"] == {"EmptyResponseError": 1}


def test_spacecast_embedded_path_order_and_cache_identity(tmp_path):
    parquet_path = tmp_path / "spacecast.parquet"
    records = [
        _record("q-single", "Pick one camera direction.", ["A"], False, "direction_agent", "L1", "a.png", []),
        _record(
            "q-multi", "Pick multiple camera directions.", ["A", "C"], True,
            "object_move_agent", "L2", "b.png", ["c.png"],
        ),
    ]
    first_blobs = {
        "q-single": [_png_bytes("red")],
        "q-multi": [_png_bytes("blue"), _png_bytes("green")],
    }
    _write_parquet(parquet_path, records=records, image_blobs=first_blobs)
    dataset = SpaceCastBench(
        parquet_path=str(parquet_path),
        cache_dir=str(tmp_path / "cache"),
        verify_sha256=False,
    )
    first_paths = list(dataset._image_files["q-multi"])
    assert [Path(path).read_bytes() for path in first_paths] == [
        prepare_image(first_blobs["q-multi"][0]),
        prepare_image(first_blobs["q-multi"][1]),
    ]

    Path(first_paths[0]).write_bytes(b"corrupt")
    repaired = SpaceCastBench(
        parquet_path=str(parquet_path),
        cache_dir=str(tmp_path / "cache"),
        verify_sha256=False,
    )
    assert Path(repaired._image_files["q-multi"][0]).read_bytes() == prepare_image(
        first_blobs["q-multi"][0]
    )

    second_blobs = {
        "q-single": [_png_bytes("yellow")],
        "q-multi": [_png_bytes("black"), _png_bytes("white")],
    }
    _write_parquet(parquet_path, records=records, image_blobs=second_blobs)
    refreshed = SpaceCastBench(
        parquet_path=str(parquet_path),
        cache_dir=str(tmp_path / "cache"),
        verify_sha256=False,
    )
    second_paths = list(refreshed._image_files["q-multi"])
    assert second_paths[0] != first_paths[0]
    assert [Path(path).read_bytes() for path in second_paths] == [
        prepare_image(second_blobs["q-multi"][0]),
        prepare_image(second_blobs["q-multi"][1]),
    ]

    _write_parquet(
        parquet_path,
        records=records,
        image_blobs=first_blobs,
        embedded_paths={
            "q-single": records[0]["image_paths"],
            "q-multi": list(reversed(records[1]["image_paths"])),
        },
    )
    with pytest.raises(ValueError, match="Embedded image order disagrees"):
        SpaceCastBench(
            parquet_path=str(parquet_path),
            cache_dir=str(tmp_path / "cache-two"),
            verify_sha256=False,
        )


class _StreamingHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        self.server.requests.append(payload)
        self.server.request_headers.append(
            {key.lower(): value for key, value in self.headers.items()}
        )
        text = payload["messages"][-1]["content"][0]["text"]
        answer = "A, C" if "Pick multiple" in text else "A"
        reasoning_chunk = {
            "choices": [{"delta": {"reasoning_content": "Considered the views. "}}]
        }
        answer_chunk = {
            "choices": [{"delta": {"content": f"Reasoning: mock.</think>\nAnswer: {answer}"}}]
        }
        body = (
            f"data: {json.dumps(reasoning_chunk)}\n\n"
            f"data: {json.dumps(answer_chunk)}\n\n"
            "data: [DONE]\n\n"
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


@pytest.fixture
def streaming_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StreamingHandler)
    server.requests = []
    server.request_headers = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=5)


def test_spacecast_runner_end_to_end_with_mocked_provider(tmp_path, streaming_server):
    parquet_path = tmp_path / "spacecast.parquet"
    _write_parquet(parquet_path)
    work_dir = tmp_path / "work"
    config = {
        "model": {
            "SpaceCast-Mock": {
                "class": "SpaceCastOpenAIAPI",
                "model": "mock-spacecast",
                "api_base": f"http://127.0.0.1:{streaming_server.server_port}/v1/chat/completions",
                "key": "test-key",
                "retry": 1,
                "timeout": 20,
                "max_tokens": 3072,
                "temperature": 0.0,
                "system_prompt": SYSTEM_PROMPT,
                "include_reasoning": True,
                "img_detail": "low",
                "verbose": False,
            }
        },
        "data": {
            "SpaceCast-Bench": {
                "class": "SpaceCastBench",
                "dataset": "SpaceCast-Bench",
                "mode": "cot",
                "parquet_path": str(parquet_path),
                "cache_dir": str(tmp_path / "runner-cache"),
                "verify_sha256": False,
            }
        },
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    env = dict(os.environ, PRED_FORMAT="json", EVAL_FORMAT="json", SPLIT_THINK="1")
    completed = subprocess.run(
        [
            sys.executable,
            "-u",
            "run.py",
            "--config",
            str(config_path),
            "--work-dir",
            str(work_dir),
            "--api-nproc",
            "2",
            "--judge-api-nproc",
            "2",
            "--retry",
            "99",
            "--judge-retry",
            "99",
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result_paths = {path.resolve() for path in work_dir.rglob("SpaceCast-Mock_SpaceCast-Bench_results.json")}
    metric_paths = {path.resolve() for path in work_dir.rglob("SpaceCast-Mock_SpaceCast-Bench_metrics.json")}
    assert len(result_paths) == 1 and len(metric_paths) == 1
    details = json.loads(next(iter(result_paths)).read_text(encoding="utf-8"))
    metrics = json.loads(next(iter(metric_paths)).read_text(encoding="utf-8"))
    assert [row["question_uid"] for row in details] == ["q-single", "q-multi"]
    assert [row["correct"] for row in details] == [True, True]
    assert all(str(row["prediction"]).startswith("Considered the views. ") for row in details)
    assert metrics["overall"]["accuracy"] == 1.0
    assert metrics["by_type"]["L1 / Camera Direction"]["accuracy"] == 1.0
    assert metrics["by_type"]["L2 / Move Camera Direction"]["accuracy"] == 1.0

    assert len(streaming_server.requests) == 2
    image_dataset = SpaceCastBench(
        parquet_path=str(parquet_path),
        cache_dir=str(tmp_path / "runner-cache"),
        verify_sha256=False,
    )
    expected_images = {}
    expected_call_ids = {}
    for index in range(len(image_dataset.data)):
        row = image_dataset.data.iloc[index]
        messages = image_dataset.build_prompt(row)
        expected_images[messages[0]["value"]] = [
            Path(message["value"]).read_bytes() for message in messages[1:]
        ]
        expected_call_ids[messages[0]["value"]] = f"spacecast:{row['question_uid']}:0:0"
    for request, headers in zip(streaming_server.requests, streaming_server.request_headers):
        assert request["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
        content = request["messages"][1]["content"]
        assert content[0]["type"] == "text"
        expected = expected_images[content[0]["text"]]
        assert headers["x-compassistant-judge-call-id"] == expected_call_ids[content[0]["text"]]
        assert [message["type"] for message in content[1:]] == ["image_url"] * len(expected)
        sent_images = []
        for message in content[1:]:
            assert set(message["image_url"]) == {"url"}
            assert message["image_url"]["url"].startswith("data:image/jpeg;base64,")
            sent_images.append(
                base64.b64decode(message["image_url"]["url"].split(",", 1)[1])
            )
        assert sent_images == expected
        assert request["max_tokens"] == 3072
        assert request["temperature"] == 0.0
        assert request["stream"] is True

