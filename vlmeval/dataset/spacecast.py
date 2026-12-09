"""VLMEvalKit integration for SpaceCast-Bench.

Data are the embedded-image Parquet release from
``hongxingli/SpaceCast-Bench`` at revision
``b169e90f6de0bfb7dd23b239e14a0def46c10f2b``.  The benchmark prompt, parser and
metrics follow the pinned official evaluator (``spacecast-v1``).
"""

import hashlib
import json
import os
import os.path as osp
import platform
from importlib import metadata as importlib_metadata
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from vlmeval.smp import (
    LMUDataRoot,
    download_file,
    dump,
    get_intermediate_file_path,
    load,
)
from .image_base import ImageBaseDataset
from .utils.spacecast import (
    build_prompt as build_spacecast_prompt,
    check_mode,
    prepare_image,
    parse_response,
    release_check,
    score_predictions,
    source_type,
)


DATASET_ID = "spacecast-bench-test"
HF_REPO_ID = "hongxingli/SpaceCast-Bench"
HF_REVISION = "b169e90f6de0bfb7dd23b239e14a0def46c10f2b"
HF_FILENAME = "data/test-00000-of-00001.parquet"
EXPECTED_SHA256 = "27541adff7aec596d0846ccb86b5d49df01366087e2dc050834946b48c426ea2"
DATASET_URL = (
    f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/{HF_REVISION}/{HF_FILENAME}"
)

CACHE_MANIFEST_VERSION = 1
CACHE_PREPROCESS_IDENTITY = "spacecast-rgb-jpeg-thumbnail-1280-q90-v1"

REQUIRED_COLUMNS = {
    "images",
    "question_uid",
    "dataset",
    "scene_id",
    "level",
    "type",
    "question_type",
    "source_type",
    "task",
    "question",
    "options",
    "option_labels",
    "answer",
    "multi_select",
    "correct_values",
    "image_name",
    "auxiliary_image_names",
    "image_paths",
    "relation_unchanged",
    "source_record_json",
    "main_image_a_name",
    "main_image_b_name",
    "bridge_view_names",
    "image_roles",
}

LIST_COLUMNS = {
    "options",
    "option_labels",
    "answer",
    "correct_values",
    "auxiliary_image_names",
    "image_paths",
    "bridge_view_names",
    "image_roles",
}

GENERATION_SETTING_KEYS = (
    "api_provider",
    "model",
    "timeout",
    "max_tokens",
    "token_param",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "thinking",
    "thinking_request",
)


def _sanitize_generation_settings(settings):
    if not isinstance(settings, dict):
        return None
    return {
        key: settings[key]
        for key in GENERATION_SETTING_KEYS
        if key in settings
    } or None


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _image_source_identity(images):
    digest = hashlib.sha256()
    digest.update(CACHE_PREPROCESS_IDENTITY.encode("utf-8"))
    for image in images:
        path = str(image.get("path") or "").encode("utf-8")
        blob = image.get("bytes") or b""
        digest.update(len(path).to_bytes(8, "big"))
        digest.update(path)
        digest.update(len(blob).to_bytes(8, "big"))
        digest.update(blob)
    return digest.hexdigest()


def _cache_is_valid(paths, source_identity):
    if not paths:
        return False
    manifest_path = paths[0].parent / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    if (
        manifest.get("version") != CACHE_MANIFEST_VERSION
        or manifest.get("source_identity") != source_identity
        or manifest.get("preprocess_identity") != CACHE_PREPROCESS_IDENTITY
    ):
        return False
    files = manifest.get("files")
    if not isinstance(files, list) or len(files) != len(paths):
        return False
    for path, entry in zip(paths, files):
        if not isinstance(entry, dict) or entry.get("name") != path.name:
            return False
        if not path.is_file() or entry.get("sha256") != _sha256(path):
            return False
    return True


def _is_missing(value):
    if value is None or value is pd.NA:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return isinstance(result, (bool, np.bool_)) and bool(result)


def _error_status(value):
    if _is_missing(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _normalize_list(value):
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, float) and np.isnan(value):
        return []
    return list(value)


def _same_metadata_value(actual, expected):
    if isinstance(expected, list):
        return list(actual or []) == expected
    if expected is None:
        return actual is None or (isinstance(actual, float) and np.isnan(actual))
    return actual == expected


def _image_names(row):
    names = [row["image_name"]] + list(row.get("auxiliary_image_names") or [])
    if len(names) != len(set(names)):
        raise ValueError(f"Repeated image: {row.get('question_uid')}")
    for name in names:
        if (
            not isinstance(name, str)
            or not name
            or PurePosixPath(name).is_absolute()
            or "\\" in name
            or any(part in {"", ".", ".."} for part in name.split("/"))
        ):
            raise ValueError(f"Unsafe relative image name: {name!r}")
    return names


def _view_metadata(names):
    if not 1 <= len(names) <= 8:
        raise ValueError("Each question must have 1 to 8 images")
    return {
        "main_image_a_name": names[0] if len(names) > 1 else None,
        "main_image_b_name": names[-1] if len(names) > 1 else None,
        "bridge_view_names": names[1:-1],
        "image_roles": (
            ["main_a"] + ["bridge"] * (len(names) - 2) + ["main_b"]
            if len(names) > 1
            else ["image"]
        ),
    }


def _validate_metadata_row(row):
    uid = row.get("question_uid")
    if not isinstance(uid, str) or not uid:
        raise ValueError("Missing question UID")
    if row.get("dataset") not in {"scannet", "scannetpp"}:
        raise ValueError(f"Unknown source dataset for {uid}: {row.get('dataset')!r}")
    options = list(row.get("options") or [])
    if not isinstance(row.get("options"), (list, tuple, np.ndarray)) or not 2 <= len(options) <= 26:
        raise ValueError(f"Invalid options: {uid}")
    if not all(isinstance(option, str) for option in options):
        raise ValueError(f"Invalid options: {uid}")
    labels = [chr(65 + index) for index in range(len(options))]
    expected_labels = list(row.get("option_labels") or [])
    if expected_labels and expected_labels != labels:
        raise ValueError(f"Invalid option labels: {uid}")
    answer = list(row.get("answer") or [])
    multi = bool(row.get("multi_select", False))
    if (
        not answer
        or len(set(answer)) != len(answer)
        or not set(answer) <= set(labels)
        or (not multi and len(answer) != 1)
    ):
        raise ValueError(f"Invalid answer: {uid}")
    values = [options[labels.index(letter)] for letter in answer]
    correct_values = list(row.get("correct_values") or [])
    if len(correct_values) != len(values) or set(correct_values) != set(values):
        raise ValueError(f"Answer/text mismatch: {uid}")
    source_type(row)

    scene = row.get("scene_id")
    if (
        not isinstance(scene, str)
        or not scene
        or scene in {".", ".."}
        or PurePosixPath(scene).name != scene
        or "/" in scene
        or "\\" in scene
    ):
        raise ValueError(f"Invalid scene id: {scene!r}")
    names = _image_names(row)
    expected_view = _view_metadata(names)
    for key, expected in expected_view.items():
        if key in row and not _same_metadata_value(row[key], expected):
            raise ValueError(f"Inconsistent {key}: {uid}")
    if "image_paths" in row:
        expected_paths = [f"{row['dataset']}/{scene}/{name}" for name in names]
        if list(row.get("image_paths") or []) != expected_paths:
            raise ValueError(f"Inconsistent image_paths: {uid}")


def _metadata_fingerprint(rows):
    payload = {"gold": [_plain(row) for row in rows]}
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _find_manifest_parquet(path):
    manifest = Path(path)
    if not manifest.is_file():
        return None
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    items = payload.get("items", payload if isinstance(payload, list) else [])
    for item in items:
        if not isinstance(item, dict):
            continue
        item_path = item.get("path")
        if not item_path or not str(item_path).endswith(".parquet"):
            continue
        if item.get("id") in {None, DATASET_ID} or DATASET_ID in str(item_path):
            candidate = Path(item_path)
            if not candidate.is_absolute():
                candidate = manifest.parent / candidate
            return candidate
    return None


def _read_subset(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        values = payload
    elif isinstance(payload, dict):
        values = None
        for key in ("selected_ids", "sample_ids", "ids"):
            if isinstance(payload.get(key), list):
                values = payload[key]
                break
        if values is None and isinstance(payload.get("items"), list):
            values = [
                item.get("sample_id", item.get("question_uid", item.get("id")))
                if isinstance(item, dict)
                else item
                for item in payload["items"]
            ]
        if values is None:
            raise ValueError(f"Subset manifest has no selected ids: {path}")
    else:
        raise ValueError(f"Unsupported subset manifest: {path}")
    if not values or not all(isinstance(value, str) and value for value in values):
        raise ValueError(f"Empty or invalid subset manifest: {path}")
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate ids in subset manifest: {path}")
    return values


def _environment():
    versions = {}
    for package in ("datasets", "pyarrow", "Pillow"):
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = None
    return {"python": platform.python_version(), "packages": versions}


class SpaceCastBench(ImageBaseDataset):
    """SpaceCast-Bench multiple-choice questions with embedded image sequences."""

    TYPE = "MCQ"
    DEFAULT_JUDGE_MODEL = "exact_matching"
    PASS_K_HIT_COL = "correct"
    force_use_dataset_prompt = True
    DATASET_URL = {"SpaceCast-Bench": DATASET_URL}

    def __init__(
        self,
        dataset="SpaceCast-Bench",
        skip_noimg=True,
        mode="cot",
        parquet_path=None,
        cache_dir=None,
        limit=None,
        preprocess_images=True,
        subset_file=None,
        image_order="text_first",
        verify_sha256=True,
        generation_settings=None,
    ):
        self.mode = check_mode(mode)
        self._generation_settings = _sanitize_generation_settings(generation_settings)
        self._explicit_parquet = parquet_path
        self._cache_dir = cache_dir
        self._limit = None if limit is None else int(limit)
        if self._limit is not None and self._limit < 1:
            raise ValueError("limit must be positive")
        self._preprocess_images = bool(preprocess_images)
        self._subset_file = subset_file
        if image_order not in {"text_first", "images_first"}:
            raise ValueError("image_order must be text_first or images_first")
        self.image_order = image_order
        self._verify_sha256 = bool(verify_sha256)
        self._source_path = self._resolve_parquet()
        import pyarrow.parquet as pq

        self._source_total = pq.ParquetFile(self._source_path).metadata.num_rows
        self._selected_ids = self._load_subset_ids()
        super().__init__(dataset=dataset, skip_noimg=skip_noimg)

    def _resolve_parquet(self):
        if self._explicit_parquet:
            path = Path(self._explicit_parquet).expanduser()
        elif os.environ.get("SPACECAST_BENCH_PARQUET"):
            path = Path(os.environ["SPACECAST_BENCH_PARQUET"]).expanduser()
        else:
            path = None
            manifest = os.environ.get("COMPASSISTANT_DATASET_MANIFEST")
            if manifest:
                path = _find_manifest_parquet(manifest)
            if path is None:
                cache = Path(LMUDataRoot()) / "datasets" / "SpaceCast-Bench" / "test.parquet"
                if not cache.is_file():
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    download_file(self.DATASET_URL["SpaceCast-Bench"], str(cache))
                path = cache
        if not path.is_file():
            raise FileNotFoundError(f"SpaceCast-Bench Parquet not found: {path}")
        if self._verify_sha256 and _sha256(path) != EXPECTED_SHA256:
            raise ValueError(f"SpaceCast-Bench Parquet checksum mismatch: {path}")
        return path

    def _load_subset_ids(self):
        if self._subset_file:
            return _read_subset(self._subset_file)
        for variable in (
            "COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST",
            "COMPASSISTANT_ALIGNMENT_SUBSET",
        ):
            path = os.environ.get(variable)
            if path:
                return _read_subset(path)
        return None

    def _load_metadata(self):
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(self._source_path)
        names = parquet.schema_arrow.names
        missing = sorted(REQUIRED_COLUMNS - set(names))
        if missing:
            raise ValueError(f"Missing benchmark columns: {missing}")
        columns = [name for name in names if name != "images"]
        table = pq.read_table(self._source_path, columns=columns)
        frame = table.to_pandas()
        if frame.empty:
            raise ValueError("Empty benchmark")
        for column in LIST_COLUMNS & set(frame.columns):
            frame[column] = frame[column].map(_normalize_list)
        rows = frame.to_dict(orient="records")
        seen = set()
        for row in rows:
            uid = row.get("question_uid")
            if uid in seen:
                raise ValueError(f"Duplicate question UID: {uid}")
            seen.add(uid)
            _validate_metadata_row(row)
        return frame, rows

    def load_data(self, dataset):
        frame, all_rows = self._load_metadata()
        self._benchmark_rows = all_rows
        self._release_check = release_check(all_rows)
        positions = np.arange(len(frame))
        if self._selected_ids is not None:
            by_uid = {row["question_uid"]: index for index, row in enumerate(all_rows)}
            missing = [uid for uid in self._selected_ids if uid not in by_uid]
            if missing:
                raise ValueError(f"Unknown subset question UID(s): {missing[:5]}")
            positions = np.asarray([by_uid[uid] for uid in self._selected_ids], dtype=int)
        if self._limit is not None:
            positions = positions[: self._limit]
        if not len(positions):
            raise ValueError("Empty selected benchmark")
        frame = frame.iloc[positions].reset_index(drop=True)
        self._dataset_fingerprint = _metadata_fingerprint(frame.to_dict(orient="records"))
        self._row_positions = positions.tolist()
        self._image_files = self._prepare_selected_images(frame, positions)
        frame["index"] = [str(uid) for uid in frame["question_uid"]]
        frame["_image_files"] = [self._image_files[uid] for uid in frame["question_uid"]]
        frame["image_path"] = frame["_image_files"]
        frame["image_count"] = [len(self._image_files[uid]) for uid in frame["question_uid"]]
        self._data_source = {
            "kind": "parquet",
            "dataset": HF_REPO_ID,
            "revision": HF_REVISION,
            "sha256": _sha256(self._source_path) if self._verify_sha256 else None,
        }
        return frame

    def _cache_paths(self, uid, count, identity=None):
        root = Path(self._cache_dir or osp.join(self.img_root, "spacecast_bench"))
        key = uid if identity is None else f"{uid}\x00{identity}"
        folder = root / hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
        return [folder / f"{index:02d}.jpg" for index in range(count)]

    def _prepare_selected_images(self, frame, positions):
        if not self._preprocess_images:
            return {
                row["question_uid"]: [str(path) for path in self._cache_paths(
                    row["question_uid"], len(_image_names(row)))]
                for row in frame.to_dict(orient="records")
            }

        import pyarrow.parquet as pq

        rows_by_position = {
            int(position): row
            for position, row in zip(positions, frame.to_dict(orient="records"))
        }
        prepared_paths = {}
        parquet = pq.ParquetFile(self._source_path)
        row_group_start = 0
        for row_group in range(parquet.num_row_groups):
            row_group_rows = parquet.metadata.row_group(row_group).num_rows
            row_group_stop = row_group_start + row_group_rows
            selected = {
                position: row
                for position, row in rows_by_position.items()
                if row_group_start <= position < row_group_stop
            }
            if selected:
                images_column = parquet.read_row_group(
                    row_group, columns=["images"]
                ).column("images").to_pylist()
                for position, row in selected.items():
                    uid = row["question_uid"]
                    names = _image_names(row)
                    images = images_column[position - row_group_start]
                    if len(images) != len(names):
                        raise ValueError(f"Image count disagrees with source names: {uid}")
                    embedded_paths = []
                    for index, image in enumerate(images):
                        if not isinstance(image, dict):
                            raise ValueError(f"Missing embedded image {index}: {uid}")
                        embedded_paths.append(image.get("path"))
                        if not image.get("bytes"):
                            raise ValueError(f"Missing embedded image {index}: {uid}")
                    declared_paths = list(row.get("image_paths") or [])
                    if (
                        declared_paths
                        and all(embedded_paths)
                        and embedded_paths != declared_paths
                    ):
                        raise ValueError(
                            f"Embedded image order disagrees with references: {uid}"
                        )
                    identity = _image_source_identity(images)
                    paths = self._cache_paths(uid, len(names), identity)
                    if not _cache_is_valid(paths, identity):
                        prepared = [prepare_image(image["bytes"]) for image in images]
                        paths[0].parent.mkdir(parents=True, exist_ok=True)
                        for target, blob in zip(paths, prepared):
                            temporary = target.with_name(target.name + ".tmp")
                            temporary.write_bytes(blob)
                            temporary.replace(target)
                        manifest = {
                            "version": CACHE_MANIFEST_VERSION,
                            "source_identity": identity,
                            "preprocess_identity": CACHE_PREPROCESS_IDENTITY,
                            "files": [
                                {
                                    "name": target.name,
                                    "sha256": hashlib.sha256(blob).hexdigest(),
                                }
                                for target, blob in zip(paths, prepared)
                            ],
                        }
                        manifest_path = paths[0].parent / "manifest.json"
                        temporary = manifest_path.with_name(manifest_path.name + ".tmp")
                        temporary.write_text(
                            json.dumps(manifest, sort_keys=True), encoding="utf-8"
                        )
                        temporary.replace(manifest_path)
                    prepared_paths[uid] = [str(path) for path in paths]
            row_group_start = row_group_stop

        return prepared_paths

    def dump_image(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        uid = str(line["index"] if "index" in line and not line.get("question_uid") else line.get("question_uid"))
        if "image_count" not in line:
            raise ValueError(f"Missing image metadata: {uid}")
        cached = getattr(self, "_image_files", {}).get(uid)
        paths = [Path(path) for path in cached] if cached else self._cache_paths(
            uid, int(line["image_count"])
        )
        if not all(path.is_file() for path in paths):
            raise FileNotFoundError(f"Prepared images missing for {uid}")
        return [str(path) for path in paths]

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        paths = self.dump_image(line)
        text = {
            "type": "text",
            "value": build_spacecast_prompt(line, self.mode),
            # Non-wire identity consumed by the SpaceCast API adapters.
            "spacecast_call_id": str(line["question_uid"]),
        }
        images = [{"type": "image", "value": path} for path in paths]
        return [text, *images] if self.image_order == "text_first" else [*images, text]

    def _load_predictions(self, eval_file):
        data = load(eval_file)
        if isinstance(data, list):
            if not data:
                return []
            if not all(isinstance(row, dict) for row in data):
                raise ValueError(f"Invalid prediction table: {eval_file}")
            records = [dict(row) for row in data]
            tabular = False
        elif isinstance(data, pd.DataFrame):
            if data.empty:
                return []
            records = [row.to_dict() for _, row in data.iterrows()]
            tabular = True
        elif isinstance(data, dict):
            if not data:
                return []
            frame = pd.DataFrame(data)
            if frame.empty:
                return []
            records = [row.to_dict() for _, row in frame.iterrows()]
            tabular = True
        else:
            raise ValueError(f"Invalid prediction table: {eval_file}")
        predictions = []
        for row in records:
            uid = row.get("index", row.get("question_uid"))
            if _is_missing(uid):
                raise ValueError(f"Invalid prediction table: {eval_file}")
            has_prediction = "prediction" in row
            has_raw_response = "raw_response" in row
            if not has_prediction and not has_raw_response:
                raise ValueError(f"Missing prediction/raw_response: {uid}")
            native_table = not has_raw_response and "index" in row
            status = row.get("status")
            record = {"question_uid": str(uid)}
            if not _is_missing(status):
                record["status"] = str(status)
            error_type = row.get("error_type")
            if not _is_missing(error_type):
                record["error_type"] = str(error_type)
            status_code = _error_status(row.get("error_status"))
            if status_code is not None:
                record["error_status"] = status_code
            raw_response = row.get("raw_response")
            raw_present = not _is_missing(raw_response)
            if raw_present:
                record["raw_response"] = raw_response
            prediction = row.get("prediction")
            prediction_present = has_prediction and not _is_missing(prediction)
            if prediction_present:
                record["prediction"] = prediction
            else:
                record["prediction"] = None
            if (
                record.get("status") not in {"error"}
                and native_table
                and (
                    (prediction_present and isinstance(prediction, str) and not prediction.strip())
                    or (tabular and not prediction_present)
                )
            ):
                record["_empty_completion"] = True
            if (
                native_table
                and prediction_present
                and isinstance(prediction, str)
            ):
                record["_native_response"] = True
            predictions.append(record)
        return predictions

    def evaluate(self, eval_file, **judge_kwargs):
        predictions = self._load_predictions(eval_file)
        gold = self.data.to_dict(orient="records")
        gold_by_uid = {row["question_uid"]: row for row in gold}

        def mark_error(prediction, error_type):
            prediction["status"] = "error"
            prediction["error_type"] = error_type
            prediction["prediction"] = None
            prediction.pop("raw_response", None)
            prediction["_raw_prediction"] = None

        for prediction in predictions:
            if prediction.get("status") == "error":
                prediction["prediction"] = None
                prediction.pop("raw_response", None)
                prediction["_raw_prediction"] = None
                continue
            row = gold_by_uid[prediction["question_uid"]]
            if prediction.pop("_native_response", False):
                raw = prediction.get("prediction")
                prediction["_raw_prediction"] = raw
                if isinstance(raw, str) and not raw.strip():
                    mark_error(
                        prediction,
                        "EmptyResponseError"
                        if self.mode == "cot"
                        else "invalid_direct_response",
                    )
                    continue
                parsed = parse_response(raw, row) if isinstance(raw, str) else None
                if parsed is None:
                    if self.mode == "direct":
                        mark_error(prediction, "invalid_direct_response")
                    else:
                        prediction["prediction"] = None
                        prediction["raw_response"] = raw
                else:
                    prediction["prediction"] = parsed
                    prediction["raw_response"] = raw
                continue
            if prediction.pop("_empty_completion", False):
                mark_error(
                    prediction,
                    "EmptyResponseError"
                    if self.mode == "cot"
                    else "invalid_direct_response",
                )
                continue
            raw_response = prediction.get("raw_response")
            prediction["_raw_prediction"] = (
                raw_response
                if raw_response is not None
                else prediction.get("prediction")
            )
        report, details = score_predictions(gold, predictions)
        scope = (
            "subset"
            if len(self.data) < self._source_total
            else "full"
            if self._release_check["matches_release"]
            else "nonstandard"
        )
        if scope != "full":
            report["macro_type_accuracy"] = None
        generation = self._generation_settings
        report.update(
            {
                "dataset_fingerprint": self._dataset_fingerprint,
                "predictions_sha256": _sha256(eval_file),
                "evaluation_scope": scope,
                "release_check": self._release_check,
                "dataset_questions": len(self.data),
                "benchmark_questions": self._source_total,
                "data_source": self._data_source,
                "environment": _environment(),
                "mode": self.mode,
                "settings": {
                    "mode": self.mode,
                    "generation_source": "configured" if generation else "unavailable",
                    "api_provider": generation.get("api_provider") if generation else None,
                    "model": generation.get("model") if generation else None,
                    "timeout": generation.get("timeout") if generation else None,
                    "max_tokens": generation.get("max_tokens") if generation else None,
                    "token_param": generation.get("token_param") if generation else None,
                    "temperature": generation.get("temperature") if generation else None,
                    "top_p": generation.get("top_p") if generation else None,
                    "top_k": generation.get("top_k") if generation else None,
                    "seed": generation.get("seed") if generation else None,
                    "thinking": generation.get("thinking") if generation else None,
                    "thinking_request": generation.get("thinking_request") if generation else None,
                    "image_max_px": 1280,
                    "image_jpeg_quality": 90,
                },
            }
        )

        prediction_by_uid = {row["question_uid"]: row for row in predictions}
        export_rows = []
        for item in details:
            uid = item["question_uid"]
            pred = prediction_by_uid.get(uid)
            raw = pred.get("_raw_prediction") if pred else None
            export = {
                "index": uid,
                "question_uid": uid,
                "prediction": None if item["status"] == "error" else raw,
                "parsed_prediction": item["prediction"],
                "answer": item["answer"],
                "correct": bool(item["correct"]),
                "score": 1.0 if item["correct"] else 0.0,
                "status": item["status"],
                "level": item["level"],
                "type": item["type"],
                "source_type": item["source_type"],
                "dataset": item["dataset"],
                "category": f"{item['level']} / {item['type']}",
            }
            if pred and pred.get("error_type") is not None:
                export["error_type"] = pred["error_type"]
            if pred and pred.get("error_status") is not None:
                export["error_status"] = pred["error_status"]
            export_rows.append(export)
        dump(export_rows, get_intermediate_file_path(eval_file, "_results", "json"))
        dump(report, get_intermediate_file_path(eval_file, "_metrics", "json"))
        return report

    @classmethod
    def report_primary_metric(cls, metrics):
        if not isinstance(metrics, dict) or not metrics:
            return {}
        result = {}
        overall = metrics.get("overall")
        if isinstance(overall, dict) and isinstance(overall.get("accuracy"), (int, float)):
            result["Overall Acc"] = float(overall["accuracy"]) * 100
        macro = metrics.get("macro_type_accuracy")
        if isinstance(macro, (int, float)):
            result["Macro Type Acc"] = float(macro) * 100
        return result

