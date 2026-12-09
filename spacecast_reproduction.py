"""Frozen VLMEvalKit command for SpaceCast-Bench alignment and reproduction."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def _manifest_parquet(manifest_path):
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    for item in payload.get("items", []):
        if isinstance(item, dict) and str(item.get("path", "")).endswith(".parquet"):
            if item.get("id") == "spacecast-bench-test" or "spacecast" in str(item["path"]).lower():
                return Path(item["path"])
    raise RuntimeError("No SpaceCast-Bench Parquet in COMPASSISTANT_DATASET_MANIFEST")


def _read_subset():
    for name in (
        "COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST",
        "COMPASSISTANT_ALIGNMENT_SUBSET",
    ):
        path = os.environ.get(name)
        if not path:
            continue
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(payload, list):
            ids = payload
        elif isinstance(payload, dict):
            ids = payload.get("selected_ids") or payload.get("sample_ids")
            if ids is None and isinstance(payload.get("items"), list):
                ids = [
                    item.get("sample_id", item.get("question_uid", item.get("id")))
                    for item in payload["items"]
                ]
        else:
            ids = None
        if ids:
            return [str(value) for value in ids]
    return None


def _subset_ids(dataset):
    requested = _read_subset()
    if requested:
        return requested
    return sorted(str(uid) for uid in dataset.data["index"])


def _result_ids():
    raw = os.environ.get("COMPASSISTANT_REPRODUCTION_BASELINES", "")
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else [str(parsed)]
    except json.JSONDecodeError:
        return [value for value in raw.split(",") if value]


def _canonical_metrics(report):
    overall = report["overall"]
    metrics = {
        "overall_accuracy": overall["accuracy"],
        "overall_count": overall["count"],
        "overall_correct": overall["correct"],
        "missing": overall["missing"],
        "invalid": overall["invalid"],
        "error": overall["error"],
        "prediction_coverage": report["prediction_coverage"],
        "by_level": report["by_level"],
        "by_dataset": report["by_dataset"],
        "by_type": report["by_type"],
        "by_level_type": report["by_level_type"],
    }
    if report.get("macro_type_accuracy") is not None:
        metrics["macro_type_accuracy"] = report["macro_type_accuracy"]
    return metrics


def _write_payload(sample_ids, sample_results, metrics, scope):
    result_ids = _result_ids()
    metric_key = (
        "macro_type_accuracy"
        if isinstance(metrics.get("macro_type_accuracy"), (int, float))
        else "overall_accuracy"
    )
    payload = {
        "dataset_ids": ["spacecast-bench-test"],
        "sample_ids": sample_ids,
        "sample_results": sample_results,
        "metrics": metrics,
        "results": [
            {"result_id": result_id, "metric_key": metric_key, "value": metrics[metric_key]}
            for result_id in result_ids
        ],
        "evidence": {
            "sample_count": len(sample_ids),
            "prediction_count": sum(item.get("status") != "missing" for item in sample_results),
        },
        "evaluation_scope": scope,
    }
    output = Path(os.environ["COMPASSISTANT_ALIGNMENT_OUTPUT"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sample_path = os.environ.get("COMPASSISTANT_SAMPLE_RESULTS")
    if sample_path:
        sample_output = Path(sample_path)
        sample_output.parent.mkdir(parents=True, exist_ok=True)
        sample_output.write_text(
            json.dumps({"items": sample_results}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def _chat_completions_url(base):
    base = base.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _is_reasoning_chat_model(model):
    return (model or "").lower().startswith(("gpt-5", "o1", "o3", "o4"))


def _should_omit_temperature(model):
    name = (model or "").lower()
    return _is_reasoning_chat_model(model) or name.startswith(
        ("claude-opus-4", "claude-sonnet-4", "claude-sonnet-5", "claude-4")
    )


def _thinking_settings(model, mode):
    thinking = os.environ.get("SPACECAST_BENCH_THINKING", "default")
    if thinking == "disabled":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    if thinking == "enabled":
        return {"chat_template_kwargs": {"enable_thinking": True}}
    if thinking != "default":
        raise ValueError(f"Unsupported SPACECAST_BENCH_THINKING: {thinking}")
    normalized = str(model).strip().lower().replace("_", "-")
    if "qwen3.5" in normalized or "qwen3-5" in normalized:
        return {"enable_thinking": mode == "cot"}
    return {}


def _model_config(mode):
    protocol = (os.environ.get("REPRODUCTION_PROTOCOL") or "openai-chat").lower()
    model_name = os.environ["REPRODUCTION_MODEL"]
    api_key = os.environ["REPRODUCTION_API_KEY"]
    base_url = os.environ["REPRODUCTION_API_BASE"]
    timeout = float(os.environ.get("COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS") or 900)
    if "anthropic" in protocol:
        config = {
            "class": "SpaceCastAnthropicAPI",
            "model": model_name,
            "api_base": base_url,
            "key": api_key,
            "retry": 99,
            "timeout": timeout,
            "max_tokens": 3072,
            "system_prompt": (
                "You are a careful vision-language assistant solving multiple-choice "
                "spatial reasoning questions about an image."
            ),
            "verbose": False,
        }
        if not _should_omit_temperature(model_name):
            config["temperature"] = 0.0
        return config
    config = {
        "class": "SpaceCastOpenAIAPI",
        "model": model_name,
        "api_base": _chat_completions_url(base_url),
        "key": api_key,
        "retry": 99,
        "timeout": timeout,
        "max_tokens": 3072,
        "include_reasoning": mode == "cot",
        "omit_temperature": _should_omit_temperature(model_name),
        "system_prompt": (
            "You are a careful vision-language assistant solving multiple-choice "
            "spatial reasoning questions about an image."
        ),
        "img_detail": "low",
        "verbose": False,
    }
    if not _should_omit_temperature(model_name):
        config["temperature"] = 0.0
    config.update(_thinking_settings(model_name, mode))
    return config


def _generation_settings(mode):
    protocol = (os.environ.get("REPRODUCTION_PROTOCOL") or "openai-chat").lower()
    provider = "anthropic" if "anthropic" in protocol else "openai_chat"
    model_name = os.environ["REPRODUCTION_MODEL"]
    timeout = float(os.environ.get("COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS") or 900)
    if provider == "anthropic":
        token_param = "max_tokens"
        thinking = "default"
        thinking_request = {}
    else:
        token_param = (
            "max_completion_tokens" if _is_reasoning_chat_model(model_name) else "max_tokens"
        )
        thinking = os.environ.get("SPACECAST_BENCH_THINKING", "default")
        thinking_request = _thinking_settings(model_name, mode)
    return {
        "api_provider": provider,
        "model": model_name,
        "timeout": timeout,
        "max_tokens": 3072,
        "token_param": token_param,
        "temperature": None if _should_omit_temperature(model_name) else 0.0,
        "top_p": None,
        "top_k": None,
        "seed": None,
        "thinking": thinking,
        "thinking_request": thinking_request,
    }


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    target = Path(os.environ.get("COMPASSISTANT_TARGET_DIR") or Path.cwd())
    sys.path.insert(0, str(target))
    from vlmeval.dataset.spacecast import SpaceCastBench

    manifest = os.environ.get("COMPASSISTANT_DATASET_MANIFEST")
    if not manifest:
        raise RuntimeError("COMPASSISTANT_DATASET_MANIFEST is required")
    parquet = _manifest_parquet(manifest)
    mode_name = os.environ.get("SPACECAST_BENCH_MODE", "cot")
    run_mode = os.environ.get("COMPASSISTANT_REPRODUCTION_MODE", "execute")
    limit_value = os.environ.get("COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT")
    limit = int(limit_value) if run_mode == "smoke" and limit_value else None
    run_dir = Path(tempfile.mkdtemp(prefix="spacecast-framework-", dir=os.environ.get("COMPASSISTANT_RUN_DIR")))
    cache_dir = run_dir / "image-cache"

    if run_mode == "preflight":
        dataset = SpaceCastBench(
            parquet_path=str(parquet),
            cache_dir=str(cache_dir),
            preprocess_images=False,
            limit=limit,
            mode=mode_name,
        )
        selected_ids = _subset_ids(dataset)
        selected_ids = sorted(selected_ids) if not _read_subset() else selected_ids
        if limit:
            selected_ids = selected_ids[:limit]
        payload = {
            "status": "ready",
            "result_ids": _result_ids(),
            "evaluation_scope": {
                "dataset_ids": ["spacecast-bench-test"],
                "sample_ids": selected_ids,
            },
            "expected_evidence": {
                "sample_count": len(selected_ids),
                "prediction_count": len(selected_ids),
            },
        }
        Path(os.environ["COMPASSISTANT_ALIGNMENT_OUTPUT"]).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return

    requested = _read_subset()
    if requested:
        selection_ids = requested
    else:
        metadata_only = SpaceCastBench(
            parquet_path=str(parquet),
            cache_dir=str(cache_dir),
            preprocess_images=False,
            mode=mode_name,
        )
        selection_ids = sorted(str(uid) for uid in metadata_only.data["index"])
    if limit:
        selection_ids = selection_ids[:limit]
    selection_file = run_dir / "selection.json"
    selection_file.write_text(
        json.dumps({"selected_ids": selection_ids}, ensure_ascii=False), encoding="utf-8"
    )
    dataset_config = {
        "class": "SpaceCastBench",
        "dataset": "SpaceCast-Bench",
        "mode": mode_name,
        "parquet_path": str(parquet),
        "cache_dir": str(cache_dir),
        "subset_file": str(selection_file),
        "preprocess_images": True,
        "image_order": "images_first" if "anthropic" in (os.environ.get("REPRODUCTION_PROTOCOL") or "").lower() else "text_first",
        "generation_settings": _generation_settings(mode_name),
    }
    config = {
        "model": {"SpaceCast-Eval": _model_config(mode_name)},
        "data": {"SpaceCast-Bench": dataset_config},
    }
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    work_dir = run_dir / "native"
    env = dict(os.environ)
    env.pop("MMEVAL_ROOT", None)
    env.update({"PRED_FORMAT": "json", "EVAL_FORMAT": "json"})
    command = [
        sys.executable,
        "-u",
        "run.py",
        "--config",
        str(config_path),
        "--work-dir",
        str(work_dir),
        "--api-nproc",
        "128",
        "--judge-api-nproc",
        "128",
        "--retry",
        "99",
        "--judge-retry",
        "99",
    ]
    completed = subprocess.run(
        command,
        cwd=target,
        env=env,
        capture_output=True,
        text=True,
    )
    results_files = sorted(
        {path.resolve() for path in work_dir.rglob("SpaceCast-Eval_SpaceCast-Bench_results.json")}
    )
    metrics_files = sorted(
        {path.resolve() for path in work_dir.rglob("SpaceCast-Eval_SpaceCast-Bench_metrics.json")}
    )
    if completed.returncode != 0 or not results_files or not metrics_files:
        raise RuntimeError(
            "VLMEvalKit SpaceCast-Bench run did not produce native metrics\n"
            + completed.stdout[-4000:]
            + "\n"
            + completed.stderr[-4000:]
        )
    result_rows = _load_json(results_files[-1])
    metrics = _canonical_metrics(_load_json(metrics_files[-1]))
    sample_ids = [str(row["question_uid"]) for row in result_rows]
    if sample_ids != [str(uid) for uid in selection_ids]:
        raise RuntimeError("VLMEvalKit result sample order does not match the frozen selection")
    sample_results = []
    for row in result_rows:
        sample_results.append(
            {
                "sample_id": str(row["question_uid"]),
                "prediction": row.get("parsed_prediction"),
                "raw_response": row.get("prediction"),
                "correct": bool(row.get("correct")),
                "score": 1.0 if row.get("correct") else 0.0,
                "status": row.get("status", "missing"),
                "level": row.get("level"),
                "type": row.get("type"),
                "source_type": row.get("source_type"),
                "dataset": row.get("dataset"),
            }
        )
    metrics_report = _load_json(metrics_files[-1])
    _write_payload(sample_ids, sample_results, metrics, metrics_report.get("evaluation_scope"))


if __name__ == "__main__":
    main()

