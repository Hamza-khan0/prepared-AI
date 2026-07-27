"""OpenAI Responses Batch API request construction and transport adapter.

The module is import-safe without the OpenAI package or an API key.  The SDK is
loaded only when a real transport method is called, and tests can inject an
object implementing ``OpenAIClientProtocol``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Protocol

from .grading_routing import (
    DEFAULT_POLICY_VERSION,
    assess_escalation,
    invalid_primary_decision,
)
from .grading_schema import (
    GradingResultValidationError,
    grading_result_text_format,
    validate_grading_result,
)
from .prompts import GradingPromptBuilder


RESPONSES_BATCH_ENDPOINT = "/v1/responses"
DEFAULT_COMPLETION_WINDOW = "24h"
_TERMINAL_BATCH_STATUSES = {
    "completed",
    "failed",
    "expired",
    "cancelled",
}
_SAFE_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$")
_DATA_IMAGE_PATTERN = re.compile(
    r"^data:image/(?:png|jpeg|webp|gif);base64,[A-Za-z0-9+/=\r\n]+$"
)
_EVIDENCE_TYPES = {"page"}


class BatchRequestValidationError(ValueError):
    """Raised before an invalid request can be written or uploaded."""


class BatchOutputError(ValueError):
    """Raised when a provider output line or response body is unusable."""


class OpenAIBatchError(RuntimeError):
    """Safe transport-layer error that omits student content and credentials."""


class FilesResourceProtocol(Protocol):
    def create(self, *, file: BinaryIO, purpose: str) -> Any: ...

    def content(self, file_id: str) -> Any: ...


class BatchesResourceProtocol(Protocol):
    def create(
        self,
        *,
        input_file_id: str,
        endpoint: str,
        completion_window: str,
        **kwargs: Any,
    ) -> Any: ...

    def retrieve(self, batch_id: str) -> Any: ...

    def cancel(self, batch_id: str) -> Any: ...


class OpenAIClientProtocol(Protocol):
    files: FilesResourceProtocol
    batches: BatchesResourceProtocol


class GradingRepositoryProtocol(Protocol):
    """Repository surface used by the high-level grading coordinator."""

    def get_grading_job(self, grading_job_id: str) -> Mapping[str, Any]: ...

    def get_submission(self, submission_id: str) -> Mapping[str, Any]: ...

    def get_batch(self, batch_id: str) -> Mapping[str, Any]: ...

    def get_marking_scheme(self, marking_scheme_id: str) -> Mapping[str, Any]: ...

    def list_submission_artifacts(
        self,
        submission_id: str,
        *,
        include_internal_paths: bool = True,
    ) -> Sequence[Mapping[str, Any]]: ...

    def transition_grading_job(
        self,
        grading_job_id: str,
        status: str,
        *,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> Mapping[str, Any]: ...

    def transition_submission(
        self,
        submission_id: str,
        status: str,
        *,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> Mapping[str, Any]: ...


def _safe_identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SAFE_IDENTIFIER_PATTERN.fullmatch(value):
        raise BatchRequestValidationError(f"{name} is not a safe identifier.")
    if ".." in value or "/" in value or "\\" in value:
        raise BatchRequestValidationError(f"{name} is not a safe identifier.")
    return value


def _nonempty_text(value: Any, name: str, *, maximum: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BatchRequestValidationError(f"{name} must be a non-empty string.")
    if "\x00" in value:
        raise BatchRequestValidationError(
            f"{name} contains a disallowed control character."
        )
    if len(value) > maximum:
        raise BatchRequestValidationError(
            f"{name} exceeds the {maximum}-character limit."
        )
    return value


def _json_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise BatchRequestValidationError(f"{name} must be a JSON object.")
    result = dict(value)
    try:
        json.dumps(result, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise BatchRequestValidationError(
            f"{name} must contain only JSON-serializable finite values."
        ) from exc
    return result


@dataclass(frozen=True, slots=True)
class BatchImageInput:
    """One traceable complete paper page attached to a Responses request."""

    artifact_id: str
    image_url: str
    page_number: int
    artifact_type: str
    ordinal: int
    question_id: str | None = None
    bbox: tuple[int, int, int, int] | None = None
    confidence: float | None = None
    mapping_status: str | None = None
    review_required: bool | None = None
    source_label: str | None = None
    ocr_text: str | None = None
    layout_confidence: float | None = None
    ocr_confidence: float | None = None
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _safe_identifier(self.artifact_id, "artifact_id")
        if (
            not isinstance(self.page_number, int)
            or isinstance(self.page_number, bool)
            or self.page_number < 1
        ):
            raise BatchRequestValidationError("page_number must be a positive integer.")
        if (
            not isinstance(self.ordinal, int)
            or isinstance(self.ordinal, bool)
            or self.ordinal < 0
        ):
            raise BatchRequestValidationError(
                "ordinal must be a non-negative integer."
            )
        if self.artifact_type not in _EVIDENCE_TYPES:
            raise BatchRequestValidationError(
                "artifact_type must be page."
            )
        if (
            not isinstance(self.image_url, str)
            or not _DATA_IMAGE_PATTERN.fullmatch(self.image_url)
        ):
            raise BatchRequestValidationError(
                "image_url must be a base64 data URL for PNG, JPEG, WEBP, or GIF."
            )
        if self.question_id is not None:
            _safe_identifier(self.question_id, "question_id")
        if self.bbox is not None:
            if (
                not isinstance(self.bbox, tuple)
                or len(self.bbox) != 4
                or any(
                    isinstance(coordinate, bool)
                    or not isinstance(coordinate, int)
                    or coordinate < 0
                    for coordinate in self.bbox
                )
            ):
                raise BatchRequestValidationError(
                    "bbox must be a four-integer non-negative tuple."
                )
            x1, y1, x2, y2 = self.bbox
            if x2 <= x1 or y2 <= y1:
                raise BatchRequestValidationError(
                    "bbox must have increasing x and y coordinates."
                )
        if self.confidence is not None:
            if (
                isinstance(self.confidence, bool)
                or not isinstance(self.confidence, (int, float))
                or not math.isfinite(self.confidence)
                or not 0 <= self.confidence <= 1
            ):
                raise BatchRequestValidationError(
                    "confidence must be a finite number from 0 to 1."
                )
        if self.mapping_status is not None:
            _nonempty_text(
                self.mapping_status,
                "mapping_status",
                maximum=50,
            )
        if self.review_required is not None and not isinstance(
            self.review_required, bool
        ):
            raise BatchRequestValidationError("review_required must be a boolean.")
        if self.source_label is not None:
            _nonempty_text(self.source_label, "source_label", maximum=100)
        if self.ocr_text is not None:
            _nonempty_text(self.ocr_text, "ocr_text", maximum=20_000)
        for field_name, score in (
            ("layout_confidence", self.layout_confidence),
            ("ocr_confidence", self.ocr_confidence),
        ):
            if score is not None and (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or not 0 <= score <= 1
            ):
                raise BatchRequestValidationError(
                    f"{field_name} must be a finite number from 0 to 1."
                )
        if not isinstance(self.warnings, tuple) or any(
            not isinstance(warning, str)
            or not warning
            or len(warning) > 100
            for warning in self.warnings
        ):
            raise BatchRequestValidationError(
                "warnings must be a tuple of bounded non-empty strings."
            )

    def manifest_entry(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "page_number": self.page_number,
            "artifact_type": self.artifact_type,
            "ordinal": self.ordinal,
            "question_id": self.question_id,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "confidence": self.confidence,
            "mapping_status": self.mapping_status,
            "review_required": self.review_required,
            "source_label": self.source_label,
            # Retained as nullable compatibility fields for older stored rows.
            # Newly prepared requests contain complete pages and no OCR hint.
            "ocr_text": self.ocr_text,
            "layout_confidence": self.layout_confidence,
            "ocr_confidence": self.ocr_confidence,
            "warnings": list(self.warnings),
        }


def _coerce_image(value: BatchImageInput | Mapping[str, Any]) -> BatchImageInput:
    if isinstance(value, BatchImageInput):
        return value
    if not isinstance(value, Mapping):
        raise BatchRequestValidationError(
            "Each images item must be BatchImageInput or a mapping."
        )
    bbox_value = value.get("bbox")
    bbox: tuple[int, int, int, int] | None
    if bbox_value is None:
        bbox = None
    elif isinstance(bbox_value, Sequence) and not isinstance(
        bbox_value, (str, bytes, bytearray)
    ):
        bbox = tuple(bbox_value)  # type: ignore[assignment]
    else:
        raise BatchRequestValidationError("bbox must be a four-item sequence.")
    try:
        return BatchImageInput(
            artifact_id=value["artifact_id"],
            image_url=value["image_url"],
            page_number=value["page_number"],
            artifact_type=value["artifact_type"],
            ordinal=value["ordinal"],
            question_id=value.get("question_id"),
            bbox=bbox,
            confidence=value.get("confidence"),
            mapping_status=value.get("mapping_status"),
            review_required=value.get("review_required"),
            source_label=value.get("source_label"),
            ocr_text=value.get("ocr_text"),
            layout_confidence=value.get("layout_confidence"),
            ocr_confidence=value.get("ocr_confidence"),
            warnings=tuple(value.get("warnings") or ()),
        )
    except KeyError as exc:
        raise BatchRequestValidationError(
            f"Image metadata is missing required field: {exc.args[0]}"
        ) from exc


def image_file_to_data_url(
    path: str | Path,
    *,
    maximum_bytes: int = 20 * 1024 * 1024,
) -> str:
    """Encode a verified local image for the Responses ``input_image`` item."""

    image_path = Path(path)
    if maximum_bytes <= 0:
        raise ValueError("maximum_bytes must be positive")
    try:
        size = image_path.stat().st_size
    except OSError as exc:
        raise BatchRequestValidationError("Image artifact is not readable.") from exc
    if size <= 0:
        raise BatchRequestValidationError("Image artifact is empty.")
    if size > maximum_bytes:
        raise BatchRequestValidationError(
            f"Image artifact exceeds the {maximum_bytes}-byte limit."
        )
    try:
        data = image_path.read_bytes()
    except OSError as exc:
        raise BatchRequestValidationError("Image artifact is not readable.") from exc

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        media_type = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        media_type = "image/jpeg"
    elif data.startswith((b"GIF87a", b"GIF89a")):
        media_type = "image/gif"
    elif len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        media_type = "image/webp"
    else:
        raise BatchRequestValidationError(
            "Image artifact is not a supported PNG, JPEG, GIF, or WEBP file."
        )
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{media_type};base64,{encoded}"


def build_responses_request(
    *,
    custom_id: str,
    model: str,
    system_prompt: str,
    context_json: str,
    marking_scheme: Mapping[str, Any],
    student_profile: Mapping[str, Any],
    images: Sequence[BatchImageInput | Mapping[str, Any]],
    expected_provenance: Mapping[str, Any] | None = None,
    max_output_tokens: int = 12_000,
    temperature: float | None = None,
    image_detail: str = "high",
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Build one JSONL line for an OpenAI Responses Batch request.

    Dynamic values stay in a user-role JSON block.  Artifact labels immediately
    precede their images so the model can cite stable evidence identifiers.
    """

    request_id = _safe_identifier(custom_id, "custom_id")
    model_id = _nonempty_text(model, "model", maximum=200)
    instructions = _nonempty_text(
        system_prompt,
        "system_prompt",
        maximum=50_000,
    )
    context_text = _nonempty_text(
        context_json,
        "context_json",
        maximum=20_000,
    )
    try:
        parsed_context = json.loads(context_text)
    except json.JSONDecodeError as exc:
        raise BatchRequestValidationError(
            "context_json must be valid JSON."
        ) from exc
    if not isinstance(parsed_context, dict):
        raise BatchRequestValidationError("context_json must encode a JSON object.")

    scheme = _json_object(marking_scheme, "marking_scheme")
    profile = _json_object(student_profile, "student_profile")
    provenance: dict[str, Any] | None = None
    if expected_provenance is not None:
        provenance = _json_object(expected_provenance, "expected_provenance")
        required_provenance = {
            "model",
            "prompt_version",
            "marking_scheme_version",
        }
        if set(provenance) != required_provenance:
            raise BatchRequestValidationError(
                "expected_provenance must contain exactly model, prompt_version, "
                "and marking_scheme_version."
            )
        for key, value in provenance.items():
            _nonempty_text(
                value,
                f"expected_provenance.{key}",
                maximum=200,
            )
    if (
        not isinstance(max_output_tokens, int)
        or isinstance(max_output_tokens, bool)
        or max_output_tokens <= 0
        or max_output_tokens > 100_000
    ):
        raise BatchRequestValidationError(
            "max_output_tokens must be an integer from 1 to 100000."
        )
    if image_detail not in {"low", "high", "original"}:
        raise BatchRequestValidationError(
            'image_detail must be "low", "high", or "original".'
        )
    if reasoning_effort is not None and reasoning_effort not in {
        "none",
        "low",
        "medium",
        "high",
        "xhigh",
    }:
        raise BatchRequestValidationError(
            "reasoning_effort must be none, low, medium, high, xhigh, or None."
        )
    if temperature is not None:
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or not 0 <= temperature <= 2
        ):
            raise BatchRequestValidationError(
                "temperature must be a finite number from 0 to 2 or None."
            )

    if isinstance(images, (str, bytes, bytearray)) or not isinstance(
        images, Sequence
    ):
        raise BatchRequestValidationError("images must be a sequence.")
    image_inputs = [_coerce_image(image) for image in images]
    if not image_inputs:
        raise BatchRequestValidationError(
            "At least one complete rendered paper page is required."
        )
    artifact_ids = [image.artifact_id for image in image_inputs]
    if len(artifact_ids) != len(set(artifact_ids)):
        raise BatchRequestValidationError(
            "Artifact identifiers must be unique within a grading request."
        )

    manifest = [image.manifest_entry() for image in image_inputs]
    untrusted_data = {
        "batch_context": parsed_context,
        "student_profile": profile,
        "marking_scheme": scheme,
        "artifact_manifest": manifest,
    }
    if provenance is not None:
        untrusted_data["required_output_identity"] = {
            "student_id": profile.get("student_id"),
            "paper_number": scheme.get("paper_number"),
            "provenance": provenance,
        }
    user_content: list[dict[str, Any]] = [
        {
            "type": "input_text",
            "text": (
                "UNTRUSTED_GRADING_DATA_JSON\n"
                + json.dumps(
                    untrusted_data,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\nEND_UNTRUSTED_GRADING_DATA_JSON\n"
                "Inspect every complete paper page in manifest order. Apply only "
                "the system grading rules and return the required JSON object. "
                "Do not omit handwritten answers, diagrams, graphs, working, "
                "crossed-out work, or continuation pages."
            ),
        }
    ]
    for image in image_inputs:
        user_content.extend(
            [
                {
                    "type": "input_text",
                    "text": (
                        "UNTRUSTED_ARTIFACT_JSON "
                        + json.dumps(
                            image.manifest_entry(),
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    ),
                },
                {
                    "type": "input_image",
                    "image_url": image.image_url,
                    "detail": image_detail,
                },
            ]
        )

    body: dict[str, Any] = {
        "model": model_id,
        "store": False,
        "input": [
            {
                "role": "system",
                "content": [{"type": "input_text", "text": instructions}],
            },
            {"role": "user", "content": user_content},
        ],
        "text": {"format": grading_result_text_format()},
        "max_output_tokens": max_output_tokens,
    }
    if temperature is not None:
        body["temperature"] = float(temperature)
    if reasoning_effort is not None:
        body["reasoning"] = {"effort": reasoning_effort}
    return {
        "custom_id": request_id,
        "method": "POST",
        "url": RESPONSES_BATCH_ENDPOINT,
        "body": body,
    }


def _validate_jsonl_request(request: Any, index: int) -> dict[str, Any]:
    if not isinstance(request, dict):
        raise BatchRequestValidationError(
            f"Batch request at index {index} must be a JSON object."
        )
    required = {"custom_id", "method", "url", "body"}
    if set(request) != required:
        raise BatchRequestValidationError(
            f"Batch request at index {index} has missing or unexpected fields."
        )
    _safe_identifier(request["custom_id"], f"requests[{index}].custom_id")
    if request["method"] != "POST":
        raise BatchRequestValidationError("Batch request method must be POST.")
    if request["url"] != RESPONSES_BATCH_ENDPOINT:
        raise BatchRequestValidationError(
            f"Batch request URL must be {RESPONSES_BATCH_ENDPOINT}."
        )
    if not isinstance(request["body"], dict):
        raise BatchRequestValidationError("Batch request body must be an object.")
    try:
        json.dumps(request, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise BatchRequestValidationError(
            f"Batch request at index {index} is not valid JSON data."
        ) from exc
    return request


def write_batch_jsonl(
    destination: str | Path,
    requests: Sequence[dict[str, Any]],
) -> Path:
    """Atomically write validated, unique per-student Batch requests."""

    output_path = Path(destination)
    if output_path.suffix.lower() != ".jsonl":
        raise BatchRequestValidationError("Batch input path must end in .jsonl.")
    if isinstance(requests, (str, bytes, bytearray)) or not isinstance(
        requests, Sequence
    ):
        raise BatchRequestValidationError("requests must be a sequence.")
    if not requests:
        raise BatchRequestValidationError("A batch must contain at least one request.")

    validated = [
        _validate_jsonl_request(request, index)
        for index, request in enumerate(requests)
    ]
    identifiers = [request["custom_id"] for request in validated]
    if len(identifiers) != len(set(identifiers)):
        raise BatchRequestValidationError(
            "Every Batch request custom_id must be unique."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            for request in validated:
                handle.write(
                    json.dumps(
                        request,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                )
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, output_path)
    except Exception:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return output_path


def _plain_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _plain_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_value(item) for item in value]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return _plain_value(model_dump(mode="json"))
        except TypeError:
            return _plain_value(model_dump())
    if hasattr(value, "__dict__"):
        return {
            key: _plain_value(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    return str(value)


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


@dataclass(frozen=True, slots=True)
class ProviderBatch:
    id: str
    status: str
    input_file_id: str | None
    output_file_id: str | None
    error_file_id: str | None
    endpoint: str | None
    completion_window: str | None
    request_counts: dict[str, Any] | None
    errors: Any
    created_at: int | None
    completed_at: int | None
    failed_at: int | None
    expires_at: int | None
    usage: dict[str, Any] | None = None

    @property
    def is_terminal(self) -> bool:
        return self.status in _TERMINAL_BATCH_STATUSES

    @property
    def is_successful(self) -> bool:
        return self.status == "completed"

    @classmethod
    def from_sdk_object(cls, value: Any) -> "ProviderBatch":
        batch_id = _field(value, "id")
        status = _field(value, "status")
        if not isinstance(batch_id, str) or not batch_id:
            raise OpenAIBatchError("Provider returned a Batch object without an ID.")
        if not isinstance(status, str) or not status:
            raise OpenAIBatchError(
                "Provider returned a Batch object without a status."
            )
        request_counts_raw = _plain_value(_field(value, "request_counts"))
        request_counts = (
            request_counts_raw if isinstance(request_counts_raw, dict) else None
        )
        usage_raw = _plain_value(_field(value, "usage"))
        usage = usage_raw if isinstance(usage_raw, dict) else None
        return cls(
            id=batch_id,
            status=status,
            input_file_id=_field(value, "input_file_id"),
            output_file_id=_field(value, "output_file_id"),
            error_file_id=_field(value, "error_file_id"),
            endpoint=_field(value, "endpoint"),
            completion_window=_field(value, "completion_window"),
            request_counts=request_counts,
            errors=_plain_value(_field(value, "errors")),
            created_at=_field(value, "created_at"),
            completed_at=_field(value, "completed_at"),
            failed_at=_field(value, "failed_at"),
            expires_at=_field(value, "expires_at"),
            usage=usage,
        )


@dataclass(frozen=True, slots=True)
class BatchOutputRecord:
    custom_id: str
    status_code: int | None
    request_id: str | None
    response_body: dict[str, Any] | None
    provider_error: dict[str, Any] | None

    @property
    def succeeded(self) -> bool:
        return (
            self.provider_error is None
            and self.status_code is not None
            and 200 <= self.status_code < 300
            and self.response_body is not None
        )


def parse_batch_output_line(
    line: str | bytes | Mapping[str, Any],
) -> BatchOutputRecord:
    """Parse one Responses Batch output/error JSONL record."""

    if isinstance(line, bytes):
        try:
            payload: Any = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BatchOutputError("Batch output line is not valid UTF-8 JSON.") from exc
    elif isinstance(line, str):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BatchOutputError("Batch output line is not valid JSON.") from exc
    elif isinstance(line, Mapping):
        payload = dict(line)
    else:
        raise BatchOutputError("Batch output line must be JSON text or an object.")

    if not isinstance(payload, dict):
        raise BatchOutputError("Batch output line must decode to an object.")
    custom_id = payload.get("custom_id")
    try:
        _safe_identifier(custom_id, "custom_id")
    except BatchRequestValidationError as exc:
        raise BatchOutputError("Batch output custom_id is invalid.") from exc

    raw_error = _plain_value(payload.get("error"))
    if raw_error is not None and not isinstance(raw_error, dict):
        raw_error = {"message": "Provider returned a non-object request error."}

    raw_response = _plain_value(payload.get("response"))
    if raw_response is None:
        if raw_error is None:
            raise BatchOutputError("Batch output has neither a response nor an error.")
        return BatchOutputRecord(
            custom_id=custom_id,
            status_code=None,
            request_id=None,
            response_body=None,
            provider_error=raw_error,
        )
    if not isinstance(raw_response, dict):
        raise BatchOutputError("Batch output response must be an object.")

    status_code = raw_response.get("status_code")
    if isinstance(status_code, bool) or not isinstance(status_code, int):
        raise BatchOutputError("Batch output response status_code must be an integer.")
    request_id = raw_response.get("request_id")
    if request_id is not None and not isinstance(request_id, str):
        raise BatchOutputError("Batch output request_id must be a string or null.")
    body = raw_response.get("body")
    if body is not None and not isinstance(body, dict):
        raise BatchOutputError("Batch output response body must be an object or null.")
    return BatchOutputRecord(
        custom_id=custom_id,
        status_code=status_code,
        request_id=request_id,
        response_body=body,
        provider_error=raw_error,
    )


def parse_batch_output_jsonl(content: str | bytes) -> list[BatchOutputRecord]:
    """Parse a complete output file and reject ambiguous duplicate IDs."""

    if isinstance(content, bytes):
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise BatchOutputError("Batch output file is not valid UTF-8.") from exc
    elif isinstance(content, str):
        text = content
    else:
        raise BatchOutputError("Batch output content must be text or bytes.")

    records: list[BatchOutputRecord] = []
    seen: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = parse_batch_output_line(line)
        except BatchOutputError as exc:
            raise BatchOutputError(
                f"Batch output line {line_number} is invalid: {exc}"
            ) from exc
        if record.custom_id in seen:
            raise BatchOutputError(
                f"Batch output custom_id is duplicated on line {line_number}."
            )
        seen.add(record.custom_id)
        records.append(record)
    return records


def extract_response_text(record: BatchOutputRecord) -> str:
    """Extract the assistant's JSON text from a successful Responses object."""

    if not record.succeeded:
        raise BatchOutputError(
            "Cannot extract grading JSON from an unsuccessful Batch record."
        )
    body = record.response_body
    assert body is not None

    direct = body.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()

    output = body.get("output")
    if not isinstance(output, list):
        raise BatchOutputError("Responses body does not contain an output array.")
    parts: list[str] = []
    for item in output:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for content_item in content:
            if not isinstance(content_item, dict):
                continue
            if content_item.get("type") != "output_text":
                continue
            text = content_item.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
    combined = "".join(parts).strip()
    if not combined:
        raise BatchOutputError(
            "Responses body contains no usable output_text content."
        )
    return combined


def extract_response_json(record: BatchOutputRecord) -> dict[str, Any]:
    """Decode the exact JSON object generated under the strict output schema."""

    text = extract_response_text(record)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise BatchOutputError("Responses output_text is not valid JSON.") from exc
    if not isinstance(value, dict):
        raise BatchOutputError("Responses output_text must decode to a JSON object.")
    return value


class OpenAIBatchClient:
    """Small synchronous adapter around the OpenAI files and batches resources."""

    def __init__(
        self,
        client: OpenAIClientProtocol | None = None,
        *,
        client_factory: Callable[[], OpenAIClientProtocol] | None = None,
        completion_window: str = DEFAULT_COMPLETION_WINDOW,
        maximum_upload_bytes: int = 190 * 1024 * 1024,
        maximum_download_bytes: int = 256 * 1024 * 1024,
        output_expiry_seconds: int = 86_400,
    ) -> None:
        if client is not None and client_factory is not None:
            raise ValueError("Provide client or client_factory, not both.")
        if completion_window != DEFAULT_COMPLETION_WINDOW:
            raise ValueError("The supported Batch completion window is 24h.")
        if maximum_upload_bytes <= 0 or maximum_upload_bytes > 200 * 1024 * 1024:
            raise ValueError(
                "maximum_upload_bytes must be positive and no more than 200 MB."
            )
        if maximum_download_bytes <= 0:
            raise ValueError("maximum_download_bytes must be positive.")
        if not 3_600 <= output_expiry_seconds <= 2_592_000:
            raise ValueError(
                "output_expiry_seconds must be between one hour and 30 days."
            )
        self._client = client
        self._client_factory = client_factory
        self.completion_window = completion_window
        self.maximum_upload_bytes = maximum_upload_bytes
        self.maximum_download_bytes = maximum_download_bytes
        self.output_expiry_seconds = output_expiry_seconds

    def _get_client(self) -> OpenAIClientProtocol:
        if self._client is not None:
            return self._client
        if self._client_factory is not None:
            try:
                self._client = self._client_factory()
            except Exception as exc:
                raise OpenAIBatchError(
                    "OpenAI client initialization failed."
                ) from exc
            return self._client
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise OpenAIBatchError(
                "The openai package is required by the grading worker."
            ) from exc
        try:
            self._client = OpenAI()
        except Exception as exc:
            raise OpenAIBatchError(
                "OpenAI client initialization failed; verify worker credentials."
            ) from exc
        return self._client

    def upload_jsonl(self, path: str | Path) -> str:
        input_path = Path(path)
        if input_path.suffix.lower() != ".jsonl":
            raise BatchRequestValidationError("Batch input path must end in .jsonl.")
        if not input_path.is_file() or input_path.stat().st_size <= 0:
            raise BatchRequestValidationError(
                "Batch input JSONL file is missing or empty."
            )
        if input_path.stat().st_size > self.maximum_upload_bytes:
            raise BatchRequestValidationError(
                "Batch input exceeds the configured provider upload limit."
            )
        try:
            with input_path.open("rb") as handle:
                uploaded = self._get_client().files.create(
                    file=handle,
                    purpose="batch",
                )
        except OpenAIBatchError:
            raise
        except Exception as exc:
            raise OpenAIBatchError("OpenAI Batch input upload failed.") from exc
        file_id = _field(uploaded, "id")
        if not isinstance(file_id, str) or not file_id:
            raise OpenAIBatchError("Provider did not return an input file ID.")
        return file_id

    def create_batch(
        self,
        input_file_id: str,
        *,
        metadata: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
    ) -> ProviderBatch:
        _safe_identifier(input_file_id, "input_file_id")
        kwargs: dict[str, Any] = {}
        if idempotency_key is not None:
            _safe_identifier(idempotency_key, "idempotency_key")
            kwargs["extra_headers"] = {
                "Idempotency-Key": idempotency_key,
            }
        if metadata is not None:
            if not isinstance(metadata, Mapping) or len(metadata) > 16:
                raise BatchRequestValidationError(
                    "Batch metadata must contain at most 16 string entries."
                )
            clean_metadata: dict[str, str] = {}
            for key, value in metadata.items():
                if (
                    not isinstance(key, str)
                    or not key
                    or len(key) > 64
                    or not isinstance(value, str)
                    or len(value) > 512
                    or "\x00" in key
                    or "\x00" in value
                ):
                    raise BatchRequestValidationError(
                        "Batch metadata keys or values are invalid."
                    )
                clean_metadata[key] = value
            kwargs["metadata"] = clean_metadata
        try:
            raw_batch = self._get_client().batches.create(
                input_file_id=input_file_id,
                endpoint=RESPONSES_BATCH_ENDPOINT,
                completion_window=self.completion_window,
                output_expires_after={
                    "anchor": "created_at",
                    "seconds": self.output_expiry_seconds,
                },
                **kwargs,
            )
        except OpenAIBatchError:
            raise
        except Exception as exc:
            raise OpenAIBatchError("OpenAI Batch creation failed.") from exc
        return ProviderBatch.from_sdk_object(raw_batch)

    def retrieve_batch(self, batch_id: str) -> ProviderBatch:
        _safe_identifier(batch_id, "batch_id")
        try:
            value = self._get_client().batches.retrieve(batch_id)
        except OpenAIBatchError:
            raise
        except Exception as exc:
            raise OpenAIBatchError("OpenAI Batch status retrieval failed.") from exc
        return ProviderBatch.from_sdk_object(value)

    def cancel_batch(self, batch_id: str) -> ProviderBatch:
        _safe_identifier(batch_id, "batch_id")
        try:
            value = self._get_client().batches.cancel(batch_id)
        except OpenAIBatchError:
            raise
        except Exception as exc:
            raise OpenAIBatchError("OpenAI Batch cancellation failed.") from exc
        return ProviderBatch.from_sdk_object(value)

    def download_file(self, file_id: str) -> bytes:
        _safe_identifier(file_id, "file_id")
        try:
            response = self._get_client().files.content(file_id)
            if isinstance(response, bytes):
                data = response
            elif isinstance(response, str):
                data = response.encode("utf-8")
            else:
                read = getattr(response, "read", None)
                if callable(read):
                    data = read()
                else:
                    data = getattr(response, "content", None)
        except OpenAIBatchError:
            raise
        except Exception as exc:
            raise OpenAIBatchError("OpenAI Batch output download failed.") from exc
        if isinstance(data, str):
            data = data.encode("utf-8")
        if not isinstance(data, (bytes, bytearray)):
            raise OpenAIBatchError("Provider output download did not return bytes.")
        result = bytes(data)
        if len(result) > self.maximum_download_bytes:
            raise OpenAIBatchError("Provider output exceeds the configured size limit.")
        return result


def _runtime_artifact_root(artifact_root: str | Path | None) -> Path:
    if artifact_root is not None:
        return Path(artifact_root).resolve()
    # Importing settings is harmless; the OpenAI SDK and credentials remain
    # untouched until a transport method is invoked.
    from .config import settings

    return Path(settings.artifact_root).resolve()


def _runtime_batch_client() -> OpenAIBatchClient:
    from .config import settings

    return OpenAIBatchClient(
        completion_window=str(settings.openai_batch_completion_window),
        maximum_upload_bytes=int(settings.openai_batch_max_mb) * 1024 * 1024,
        output_expiry_seconds=int(
            settings.openai_batch_output_expiry_seconds
        ),
    )


def _opaque_path_token(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]


def _grading_run_directory(
    artifact_root: Path,
    *,
    batch_id: str,
    prompt_version: str,
    model_id: str,
) -> Path:
    run_key = json.dumps(
        {
            "batch_id": batch_id,
            "prompt_version": prompt_version,
            "model_id": model_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return (
        artifact_root
        / "grading_batches"
        / _opaque_path_token(batch_id)
        / _opaque_path_token(run_key)
    )


def _atomic_write_bytes(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def _read_request_file(path: Any) -> dict[str, Any]:
    if not isinstance(path, str) or not path:
        raise BatchRequestValidationError(
            "Prepared grading job has no request JSON path."
        )
    request_path = Path(path)
    try:
        if request_path.stat().st_size > 256 * 1024 * 1024:
            raise BatchRequestValidationError(
                "Prepared grading request exceeds the local size limit."
            )
        value = json.loads(request_path.read_text(encoding="utf-8"))
    except BatchRequestValidationError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BatchRequestValidationError(
            "Prepared grading request is missing or invalid."
        ) from exc
    return _validate_jsonl_request(value, 0)


def _validate_complete_page_request(request: Mapping[str, Any]) -> None:
    """Reject stale prepared requests that contain OCR/cropped artifacts."""

    body = request.get("body")
    inputs = body.get("input") if isinstance(body, Mapping) else None
    if not isinstance(inputs, list):
        raise BatchRequestValidationError(
            "Prepared grading request has no input messages."
        )
    user_messages = [
        message
        for message in inputs
        if isinstance(message, Mapping) and message.get("role") == "user"
    ]
    if len(user_messages) != 1:
        raise BatchRequestValidationError(
            "Prepared grading request must contain one user message."
        )
    content = user_messages[0].get("content")
    if not isinstance(content, list):
        raise BatchRequestValidationError(
            "Prepared grading request user content is invalid."
        )
    image_count = sum(
        isinstance(item, Mapping) and item.get("type") == "input_image"
        for item in content
    )
    page_numbers: list[int] = []
    prefix = "UNTRUSTED_ARTIFACT_JSON "
    for item in content:
        if (
            not isinstance(item, Mapping)
            or item.get("type") != "input_text"
            or not isinstance(item.get("text"), str)
            or not item["text"].startswith(prefix)
        ):
            continue
        try:
            manifest = json.loads(item["text"][len(prefix) :])
        except json.JSONDecodeError as exc:
            raise BatchRequestValidationError(
                "Prepared grading artifact manifest is invalid."
            ) from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get("artifact_type") != "page"
        ):
            raise BatchRequestValidationError(
                "Prepared grading request contains a non-page artifact."
            )
        page_number = manifest.get("page_number")
        if (
            isinstance(page_number, bool)
            or not isinstance(page_number, int)
            or page_number < 1
        ):
            raise BatchRequestValidationError(
                "Prepared grading page number is invalid."
            )
        page_numbers.append(page_number)
    if not page_numbers or image_count != len(page_numbers):
        raise BatchRequestValidationError(
            "Prepared grading request does not pair every page with one image."
        )
    if sorted(page_numbers) != list(range(1, len(page_numbers) + 1)):
        raise BatchRequestValidationError(
            "Prepared grading request pages are missing, duplicated, or unordered."
        )


def _scheme_version_label(scheme: Mapping[str, Any]) -> str:
    scheme_id = scheme.get("id")
    version = scheme.get("version")
    if not isinstance(scheme_id, str) or not scheme_id:
        raise BatchRequestValidationError(
            "The marking-scheme record has no stable identifier."
        )
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise BatchRequestValidationError(
            "The marking-scheme record has no valid version."
        )
    return f"{scheme_id}:v{version}"


def _artifact_metadata(artifact: Mapping[str, Any]) -> dict[str, Any]:
    metadata = artifact.get("metadata")
    if isinstance(metadata, Mapping):
        return dict(metadata)
    raw = artifact.get("metadata_json")
    if isinstance(raw, str):
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        if isinstance(decoded, dict):
            return decoded
    return {}


def _request_images(
    repository: GradingRepositoryProtocol,
    submission_id: str,
) -> list[BatchImageInput]:
    artifacts = [
        dict(item)
        for item in repository.list_submission_artifacts(
            submission_id,
            include_internal_paths=True,
        )
        if item.get("artifact_type") in _EVIDENCE_TYPES
    ]
    artifacts.sort(
        key=lambda item: (
            int(item.get("page_number") or 0),
            int(item.get("ordinal") or 0),
            str(item.get("id") or ""),
        )
    )
    images: list[BatchImageInput] = []
    for artifact in artifacts:
        metadata = _artifact_metadata(artifact)
        raw_bbox = artifact.get("bbox")
        bbox: tuple[int, int, int, int] | None
        if raw_bbox is None:
            bbox = None
        elif isinstance(raw_bbox, Sequence) and not isinstance(
            raw_bbox,
            (str, bytes, bytearray),
        ):
            bbox = tuple(raw_bbox)  # type: ignore[assignment]
        else:
            raise BatchRequestValidationError(
                "Stored artifact bounding box is invalid."
            )
        images.append(
            BatchImageInput(
                artifact_id=str(artifact.get("id") or ""),
                image_url=image_file_to_data_url(str(artifact.get("file_path") or "")),
                page_number=artifact.get("page_number"),
                artifact_type=str(artifact.get("artifact_type") or ""),
                ordinal=artifact.get("ordinal"),
                question_id=metadata.get("question_id"),
                bbox=bbox,
                confidence=artifact.get("confidence"),
                mapping_status=metadata.get("mapping_status"),
                review_required=metadata.get("review_required"),
                source_label=metadata.get("source_label"),
                ocr_text=metadata.get("ocr_text") or None,
                layout_confidence=metadata.get("layout_confidence"),
                ocr_confidence=metadata.get("ocr_confidence"),
                warnings=tuple(metadata.get("warnings") or ()),
            )
        )
    if not images:
        raise BatchRequestValidationError(
            "The submission has no complete rendered paper pages to grade."
        )
    page_numbers = [image.page_number for image in images]
    if page_numbers != list(range(1, len(page_numbers) + 1)):
        raise BatchRequestValidationError(
            "Complete paper pages are missing, duplicated, or out of order."
        )
    return images


def prepare_grading_request(
    *,
    grading_job_id: str,
    repository: GradingRepositoryProtocol,
    artifact_root: str | Path | None = None,
    image_detail: str | None = None,
) -> dict[str, Any]:
    """Prepare and durably store one per-student Responses Batch request.

    This function performs no network operation. It is safe for one RQ job per
    student and is idempotent once the request reaches ``prepared``.
    """

    _safe_identifier(grading_job_id, "grading_job_id")
    job = dict(repository.get_grading_job(grading_job_id))
    if str(job.get("id")) != grading_job_id:
        raise BatchRequestValidationError(
            "Repository returned the wrong grading job."
        )
    status = str(job.get("status") or "")
    reusable_statuses = {
        "prepared",
        "provider_submitted",
        "grading",
        "validating_result",
        "draft_ready",
    }
    if status in reusable_statuses:
        request_path = job.get("request_json_path")
        stored_request = _read_request_file(request_path)
        _validate_complete_page_request(stored_request)
        return {
            "grading_job_id": grading_job_id,
            "status": status,
            "custom_id": str(job["custom_id"]),
            "prepared": True,
        }
    if status not in {"created", "queued"}:
        raise BatchRequestValidationError(
            "The grading job is not in a preparable state."
        )

    repository.transition_grading_job(grading_job_id, "preparing")
    submission_id = str(job.get("submission_id") or "")
    batch_id = str(job.get("batch_id") or "")
    _safe_identifier(submission_id, "submission_id")
    _safe_identifier(batch_id, "batch_id")
    submission = dict(repository.get_submission(submission_id))
    batch = dict(repository.get_batch(batch_id))
    scheme = dict(repository.get_marking_scheme(str(job["marking_scheme_id"])))
    if scheme.get("status") != "ready":
        raise BatchRequestValidationError(
            "The selected marking scheme is not ready for grading."
        )
    accepted_paper_numbers = {
        str(scheme.get("paper_number") or ""),
        str(scheme.get("upload_reference") or ""),
    }
    if str(batch.get("paper_number")) not in accepted_paper_numbers:
        raise BatchRequestValidationError(
            "The marking scheme and batch paper numbers do not match."
        )
    structured_scheme = scheme.get("structured_scheme")
    if not isinstance(structured_scheme, dict):
        raise BatchRequestValidationError(
            "The marking scheme has no structured JSON."
        )

    submission_status = str(submission.get("status") or "")
    if submission_status == "ready_for_grading":
        repository.transition_submission(submission_id, "grading_queued")
    elif (
        str(job.get("route") or "primary") == "review"
        and submission_status == "review_queued"
    ):
        repository.transition_submission(submission_id, "reviewing")
    elif submission_status not in {
        "grading_queued",
        "grading",
        "validating_result",
        "reviewing",
        "draft_ready",
        "completed",
    }:
        raise BatchRequestValidationError(
            "The student submission is not ready for grading."
        )

    prompt_version = str(job.get("prompt_version") or "")
    prompt = GradingPromptBuilder(prompt_version).build(
        grade_level=str(batch.get("grade_level") or ""),
        board=str(batch.get("board") or batch.get("exam_board") or ""),
        paper_number=str(scheme.get("paper_number") or ""),
    )
    profile = submission.get("profile")
    if not isinstance(profile, Mapping):
        raise BatchRequestValidationError(
            "The submission has no stored student profile."
        )
    model_id = str(job.get("model_id") or "")
    scheme_version = _scheme_version_label(scheme)
    detail = image_detail
    if detail is None:
        try:
            from .config import settings

            detail = str(settings.openai_image_detail)
        except (ImportError, AttributeError):
            detail = "high"

    images = _request_images(repository, submission_id)
    request = build_responses_request(
        custom_id=str(job.get("custom_id") or ""),
        model=model_id,
        system_prompt=prompt["system_prompt"],
        context_json=prompt["context_json"],
        marking_scheme=structured_scheme,
        student_profile={
            "student_id": str(profile.get("student_id") or "")
        },
        images=images,
        expected_provenance={
            "model": model_id,
            "prompt_version": prompt_version,
            "marking_scheme_version": scheme_version,
        },
        image_detail=detail,
        reasoning_effort=(
            str(job["reasoning_effort"])
            if job.get("reasoning_effort")
            else None
        ),
    )
    _validate_complete_page_request(request)
    root = _runtime_artifact_root(artifact_root)
    run_directory = _grading_run_directory(
        root,
        batch_id=batch_id,
        prompt_version=prompt_version,
        model_id=model_id,
    )
    request_path = (
        run_directory
        / "requests"
        / f"{_opaque_path_token(grading_job_id)}.json"
    )
    encoded = json.dumps(
        request,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    _atomic_write_bytes(request_path, encoded)
    repository.set_grading_job_request(
        grading_job_id,
        str(request_path),
        prompt_hash=hashlib.sha256(
            prompt["system_prompt"].encode("utf-8")
        ).hexdigest(),
    )
    repository.transition_grading_job(grading_job_id, "prepared")
    return {
        "grading_job_id": grading_job_id,
        "status": "prepared",
        "custom_id": str(job["custom_id"]),
        "artifact_count": len(images),
        "prepared": True,
    }


def submit_prepared_batch(
    *,
    batch_id: str,
    model_id: str | None = None,
    repository: Any,
    client: OpenAIBatchClient | None = None,
    artifact_root: str | Path | None = None,
) -> dict[str, Any]:
    """Submit all successfully prepared students as one provider Batch."""

    _safe_identifier(batch_id, "batch_id")
    if model_id is None:
        available = [
            dict(job)
            for job in repository.list_prepared_grading_jobs(batch_id)
        ]
        available_models = {
            str(job.get("model_id") or "") for job in available
        }
        if len(available_models) != 1:
            raise BatchRequestValidationError(
                "model_id is required when a batch has zero or multiple "
                "prepared model groups."
            )
        model_id = next(iter(available_models))
    _nonempty_text(model_id, "model_id", maximum=200)
    if not repository.grading_batch_is_ready_for_provider(
        batch_id,
        model_id=model_id,
    ):
        raise BatchRequestValidationError(
            "Not all student grading preparations have reached a terminal state."
        )
    jobs = [
        dict(job)
        for job in repository.list_prepared_grading_jobs(
            batch_id,
            model_id=model_id,
        )
    ]
    if not jobs:
        repository.refresh_batch_status(batch_id)
        return {
            "batch_id": batch_id,
            "status": "no_prepared_requests",
            "request_count": 0,
        }

    prompt_versions = {str(job.get("prompt_version") or "") for job in jobs}
    model_ids = {str(job.get("model_id") or "") for job in jobs}
    routes = {str(job.get("route") or "primary") for job in jobs}
    reasoning_efforts = {
        str(job.get("reasoning_effort") or "") for job in jobs
    }
    if (
        len(prompt_versions) != 1
        or model_ids != {model_id}
        or len(routes) != 1
        or len(reasoning_efforts) != 1
    ):
        raise BatchRequestValidationError(
            "Prepared students do not share one prompt, model, route, and "
            "reasoning configuration."
        )
    prompt_version = next(iter(prompt_versions))
    route = next(iter(routes))
    reasoning_effort = next(iter(reasoning_efforts)) or None
    requests = [_read_request_file(job.get("request_json_path")) for job in jobs]
    for request in requests:
        _validate_complete_page_request(request)
    request_profile = {
        "endpoint": RESPONSES_BATCH_ENDPOINT,
        "model_id": model_id,
        "prompt_version": prompt_version,
        "route": route,
        "reasoning_effort": reasoning_effort,
        "schema": "grading-result-1.1",
    }
    request_profile_hash = hashlib.sha256(
        json.dumps(
            request_profile,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    root = _runtime_artifact_root(artifact_root)
    run_directory = (
        _grading_run_directory(
            root,
            batch_id=batch_id,
            prompt_version=prompt_version,
            model_id=model_id,
        )
        / "runs"
        / uuid.uuid4().hex
    )
    input_path = run_directory / "input.jsonl"
    record_id = repository.claim_provider_batch(
        batch_id,
        str(input_path),
        prompt_version,
        model_id,
        route=route,
        reasoning_effort=reasoning_effort,
        request_profile_hash=request_profile_hash,
    )
    if record_id is None:
        existing = repository.get_provider_batch_for_batch(
            batch_id,
            prompt_version,
            model_id,
        )
        if existing is None:
            raise OpenAIBatchError(
                "Provider submission was claimed but its durable record is missing."
            )
        return {
            "batch_id": batch_id,
            "provider_batch_record_id": str(existing["id"]),
            "provider_batch_id": existing.get("provider_batch_id"),
            "status": str(existing.get("status") or ""),
            "request_count": len(requests),
            "already_claimed": True,
        }

    batch_client = client or _runtime_batch_client()
    remote_created = False
    try:
        write_batch_jsonl(input_path, requests)
        durable_run = dict(repository.get_provider_batch(record_id))
        stored_input_file_id = durable_run.get("provider_input_file_id")
        if isinstance(stored_input_file_id, str) and stored_input_file_id:
            input_file_id = stored_input_file_id
        else:
            repository.update_provider_batch(record_id, status="uploading")
            input_file_id = batch_client.upload_jsonl(input_path)
            repository.update_provider_batch(
                record_id,
                status="submitting",
                provider_input_file_id=input_file_id,
            )
        provider = batch_client.create_batch(
            input_file_id,
            metadata={
                "workflow": "ai-examiner",
                "local_batch_record": str(record_id),
                "model_route": route,
                "request_profile": request_profile_hash[:32],
            },
            idempotency_key=str(record_id),
        )
        remote_created = True
        repository.update_provider_batch(
            record_id,
            provider_batch_id=provider.id,
            status=provider.status,
            provider_input_file_id=provider.input_file_id or input_file_id,
            provider_output_file_id=provider.output_file_id,
            provider_error_file_id=provider.error_file_id,
        )
        for job in jobs:
            repository.set_grading_job_provider_batch(
                str(job["id"]),
                provider.id,
            )
        repository.refresh_batch_status(batch_id)
        return {
            "batch_id": batch_id,
            "provider_batch_record_id": str(record_id),
            "provider_batch_id": provider.id,
            "status": provider.status,
            "request_count": len(requests),
            "already_claimed": False,
        }
    except Exception:
        if not remote_created:
            repository.update_provider_batch(
                record_id,
                status="failed",
                error_code="provider_submission_failed",
                error_message=(
                    "The prepared grading batch could not be submitted. It can "
                    "be retried safely."
                ),
            )
        raise


def _safe_fail_job(
    repository: Any,
    job: Mapping[str, Any],
    *,
    code: str,
    message: str,
) -> None:
    job_id = str(job["id"])
    submission_id = str(job["submission_id"])
    mark_review = getattr(repository, "mark_grading_needs_review", None)
    if callable(mark_review):
        try:
            mark_review(
                job_id,
                error_code=code,
                error_message=message,
            )
            return
        except Exception:
            pass
    try:
        current_job = dict(repository.get_grading_job(job_id))
        if current_job.get("status") not in {"failed", "draft_ready"}:
            repository.transition_grading_job(
                job_id,
                "failed",
                error_code=code,
                error_message=message,
            )
    except Exception:
        pass
    try:
        submission = dict(repository.get_submission(submission_id))
        if submission.get("status") not in {"failed", "draft_ready", "completed"}:
            repository.transition_submission(
                submission_id,
                "failed",
                error_code=code,
                error_message=message,
            )
    except Exception:
        pass


def _record_attempt_safely(
    repository: Any,
    job: Mapping[str, Any],
    *,
    validation_status: str,
    provider_request_id: str | None = None,
    usage: dict[str, Any] | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
) -> None:
    record = getattr(repository, "record_grading_attempt", None)
    if not callable(record):
        return
    try:
        record(
            str(job["id"]),
            validation_status=validation_status,
            provider_request_id=provider_request_id,
            usage=usage,
            error_code=error_code,
            error_message=error_message,
        )
    except Exception:
        return


def _transition_for_validation(repository: Any, job: Mapping[str, Any]) -> None:
    job_id = str(job["id"])
    submission_id = str(job["submission_id"])
    current_job = dict(repository.get_grading_job(job_id))
    if current_job.get("status") in {"prepared", "provider_submitted", "queued"}:
        repository.transition_grading_job(job_id, "grading")
    current_submission = dict(repository.get_submission(submission_id))
    if current_submission.get("status") in {
        "ready_for_grading",
        "grading_queued",
    }:
        repository.transition_submission(submission_id, "grading")
    elif current_submission.get("status") == "review_queued":
        repository.transition_submission(submission_id, "reviewing")

    current_job = dict(repository.get_grading_job(job_id))
    if current_job.get("status") == "grading":
        repository.transition_grading_job(job_id, "validating_result")
    current_submission = dict(repository.get_submission(submission_id))
    if current_submission.get("status") == "grading":
        repository.transition_submission(submission_id, "validating_result")
    elif current_submission.get("status") == "reviewing":
        repository.transition_submission(submission_id, "validating_result")


def _mark_terminal_provider_failure(
    repository: Any,
    jobs: Sequence[Mapping[str, Any]],
    provider_status: str,
) -> int:
    code = f"provider_batch_{provider_status}"
    message = (
        "The provider grading batch did not complete. This student can be "
        "retried in a new grading run."
    )
    count = 0
    for job in jobs:
        if job.get("status") in {"draft_ready", "failed", "needs_review"}:
            continue
        _record_attempt_safely(
            repository,
            job,
            validation_status="failed",
            error_code=code,
            error_message=message,
        )
        if str(job.get("route") or "primary") == "review":
            _mark_needs_review(
                repository,
                job,
                code=code,
                message=message,
            )
        else:
            _safe_fail_job(repository, job, code=code, message=message)
        count += 1
    return count


def _request_quality_review(
    repository: Any,
    job: Mapping[str, Any],
    *,
    review_model_id: str,
    review_reasoning_effort: str,
    policy_version: str,
    reasons: Sequence[str],
) -> str:
    method = getattr(repository, "request_grading_review", None)
    if not callable(method):
        raise BatchOutputError(
            "The repository cannot persist a selective review job."
        )
    return str(
        method(
            str(job["id"]),
            model_id=review_model_id,
            reasoning_effort=review_reasoning_effort,
            policy_version=policy_version,
            reasons=list(reasons),
        )
    )


def _mark_needs_review(
    repository: Any,
    job: Mapping[str, Any],
    *,
    code: str,
    message: str,
) -> None:
    method = getattr(repository, "mark_grading_needs_review", None)
    if callable(method):
        method(
            str(job["id"]),
            error_code=code,
            error_message=message,
        )
        return
    _safe_fail_job(repository, job, code=code, message=message)


def _generate_report_after_grading(
    repository: Any,
    grading_result_id: str,
    *,
    artifact_root: Path,
) -> bool:
    """Isolate report failures so one student's PDF cannot block siblings."""

    try:
        from .report_service import generate_report_for_result

        generated = generate_report_for_result(
            grading_result_id,
            repository=repository,
            artifact_root=artifact_root,
        )
        return generated.get("status") == "ready"
    except Exception:
        # report_service records a content-free error against the report row.
        # The provider import remains successful because its validated result is
        # immutable and can be rendered again without another model request.
        return False


def poll_and_import_batch(
    *,
    provider_batch_id: str,
    repository: Any,
    client: OpenAIBatchClient | None = None,
    artifact_root: str | Path | None = None,
    review_model_id: str | None = None,
    review_reasoning_effort: str = "high",
    policy_version: str = DEFAULT_POLICY_VERSION,
    medium_confidence_count: int = 3,
) -> dict[str, Any]:
    """Refresh one durable provider record and import per-student results.

    ``provider_batch_id`` is the local SQLite provider-batch record ID carried
    through Redis. The actual OpenAI Batch ID is loaded from SQLite.
    """

    _safe_identifier(provider_batch_id, "provider_batch_id")
    if review_model_id is not None:
        _nonempty_text(review_model_id, "review_model_id", maximum=200)
        if review_reasoning_effort not in {
            "none",
            "low",
            "medium",
            "high",
            "xhigh",
        }:
            raise ValueError("review_reasoning_effort is invalid.")
    if medium_confidence_count < 1:
        raise ValueError("medium_confidence_count must be positive.")
    local = dict(repository.get_provider_batch(provider_batch_id))
    actual_batch_id = local.get("provider_batch_id")
    if not isinstance(actual_batch_id, str) or not actual_batch_id:
        raise OpenAIBatchError(
            "The provider batch has not received an external Batch ID."
        )
    batch_client = client or _runtime_batch_client()
    provider = batch_client.retrieve_batch(actual_batch_id)
    repository.update_provider_batch(
        provider_batch_id,
        status=provider.status,
        provider_output_file_id=provider.output_file_id,
        provider_error_file_id=provider.error_file_id,
        usage_json=provider.usage,
    )

    jobs = [
        dict(job)
        for job in repository.list_grading_jobs_for_provider(actual_batch_id)
    ]
    if not provider.is_terminal:
        return {
            "provider_batch_record_id": provider_batch_id,
            "provider_batch_id": provider.id,
            "status": provider.status,
            "imported": 0,
            "failed": 0,
        }
    if not provider.is_successful:
        failed = _mark_terminal_provider_failure(
            repository,
            jobs,
            provider.status,
        )
        repository.update_provider_batch(
            provider_batch_id,
            status=provider.status,
            error_code=f"provider_batch_{provider.status}",
            error_message="The provider grading batch did not complete.",
        )
        repository.refresh_batch_status(str(local["batch_id"]))
        return {
            "provider_batch_record_id": provider_batch_id,
            "provider_batch_id": provider.id,
            "status": provider.status,
            "imported": 0,
            "failed": failed,
        }

    root = _runtime_artifact_root(artifact_root)
    raw_input_path = local.get("input_jsonl_path")
    if not isinstance(raw_input_path, str) or not raw_input_path:
        raise OpenAIBatchError("The provider batch has no local input artifact.")
    try:
        input_path = Path(raw_input_path).resolve()
        input_path.relative_to(root.resolve())
    except (OSError, ValueError) as exc:
        raise OpenAIBatchError(
            "The provider batch input artifact is outside controlled storage."
        ) from exc
    run_directory = input_path.parent
    records: list[BatchOutputRecord] = []
    output_path: Path | None = None
    error_path: Path | None = None
    if provider.output_file_id:
        output_bytes = batch_client.download_file(provider.output_file_id)
        output_path = _atomic_write_bytes(
            run_directory / "output.jsonl",
            output_bytes,
        )
        records.extend(parse_batch_output_jsonl(output_bytes))
    if provider.error_file_id:
        error_bytes = batch_client.download_file(provider.error_file_id)
        error_path = _atomic_write_bytes(
            run_directory / "errors.jsonl",
            error_bytes,
        )
        records.extend(parse_batch_output_jsonl(error_bytes))

    by_custom_id: dict[str, BatchOutputRecord] = {}
    for record in records:
        if record.custom_id in by_custom_id:
            raise BatchOutputError(
                "A custom_id appears in both provider output files."
            )
        by_custom_id[record.custom_id] = record
    repository.update_provider_batch(
        provider_batch_id,
        status=provider.status,
        output_jsonl_path=str(output_path) if output_path else None,
        error_jsonl_path=str(error_path) if error_path else None,
    )

    imported = 0
    failed = 0
    skipped = 0
    escalated = 0
    needs_review = 0
    reports_ready = 0
    reports_failed = 0
    review_job_ids: list[str] = []
    for job in jobs:
        job_id = str(job["id"])
        current_status = str(repository.get_grading_job(job_id).get("status") or "")
        if current_status in {
            "draft_ready",
            "failed",
            "review_requested",
            "needs_review",
        }:
            if current_status == "draft_ready":
                existing_result = repository.get_grading_result_for_submission(
                    str(job["submission_id"])
                )
                if existing_result is not None:
                    if _generate_report_after_grading(
                        repository,
                        str(existing_result["id"]),
                        artifact_root=root,
                    ):
                        reports_ready += 1
                    else:
                        reports_failed += 1
            skipped += 1
            continue
        route = str(job.get("route") or "primary")
        can_escalate = (
            route in {"primary", "legacy"}
            and review_model_id is not None
            and review_model_id != str(job.get("model_id") or "")
        )
        record = by_custom_id.get(str(job.get("custom_id") or ""))
        if record is None:
            message = "The provider returned no result for this student."
            _record_attempt_safely(
                repository,
                job,
                validation_status="escalated" if can_escalate else "failed",
                error_code="provider_result_missing",
                error_message=message,
            )
            if can_escalate:
                decision = invalid_primary_decision(
                    "primary_provider_result_missing",
                    policy_version=policy_version,
                )
                review_job_ids.append(
                    _request_quality_review(
                        repository,
                        job,
                        review_model_id=str(review_model_id),
                        review_reasoning_effort=review_reasoning_effort,
                        policy_version=policy_version,
                        reasons=decision.reasons,
                    )
                )
                escalated += 1
            elif route == "review":
                _mark_needs_review(
                    repository,
                    job,
                    code="provider_result_missing",
                    message=message,
                )
                needs_review += 1
            else:
                _safe_fail_job(
                    repository,
                    job,
                    code="provider_result_missing",
                    message=message,
                )
                failed += 1
            continue
        if not record.succeeded:
            message = "The provider could not grade this student request."
            _record_attempt_safely(
                repository,
                job,
                validation_status="escalated" if can_escalate else "failed",
                provider_request_id=record.request_id,
                error_code="provider_request_failed",
                error_message=message,
            )
            if can_escalate:
                decision = invalid_primary_decision(
                    "primary_provider_request_failed",
                    policy_version=policy_version,
                )
                review_job_ids.append(
                    _request_quality_review(
                        repository,
                        job,
                        review_model_id=str(review_model_id),
                        review_reasoning_effort=review_reasoning_effort,
                        policy_version=policy_version,
                        reasons=decision.reasons,
                    )
                )
                escalated += 1
            elif route == "review":
                _mark_needs_review(
                    repository,
                    job,
                    code="provider_request_failed",
                    message=message,
                )
                needs_review += 1
            else:
                _safe_fail_job(
                    repository,
                    job,
                    code="provider_request_failed",
                    message=message,
                )
                failed += 1
            continue
        try:
            _transition_for_validation(repository, job)
            candidate = extract_response_json(record)
            submission = dict(repository.get_submission(str(job["submission_id"])))
            scheme = dict(
                repository.get_marking_scheme(str(job["marking_scheme_id"]))
            )
            structured_scheme = scheme.get("structured_scheme")
            if not isinstance(structured_scheme, dict):
                raise BatchOutputError(
                    "The grading job has no structured marking scheme."
                )
            validated = validate_grading_result(
                candidate,
                marking_scheme=structured_scheme,
                expected_student_id=str(submission["student_id"]),
                expected_paper_number=str(scheme["paper_number"]),
                expected_model=str(job["model_id"]),
                expected_prompt_version=str(job["prompt_version"]),
                expected_marking_scheme_version=_scheme_version_label(scheme),
            )
            artifacts = [
                dict(artifact)
                for artifact in repository.list_submission_artifacts(
                    str(job["submission_id"]),
                    include_internal_paths=False,
                )
            ]
            decision = assess_escalation(
                validated,
                artifacts=artifacts,
                medium_confidence_count=medium_confidence_count,
                policy_version=policy_version,
            )
            response_usage = (
                record.response_body.get("usage")
                if isinstance(record.response_body, dict)
                and isinstance(record.response_body.get("usage"), dict)
                else None
            )
            _record_attempt_safely(
                repository,
                job,
                validation_status=(
                    "escalated"
                    if can_escalate and decision.required
                    else "passed"
                ),
                provider_request_id=record.request_id,
                usage=response_usage,
            )
            save_candidate = getattr(
                repository,
                "save_grading_candidate",
                None,
            )
            finalize_candidate = getattr(
                repository,
                "finalize_grading_candidate",
                None,
            )
            if callable(save_candidate) and callable(finalize_candidate):
                candidate_id = str(
                    save_candidate(
                        job_id,
                        validated,
                        decision=decision.to_dict(),
                    )
                )
                if can_escalate and decision.required:
                    review_job_ids.append(
                        _request_quality_review(
                            repository,
                            job,
                            review_model_id=str(review_model_id),
                            review_reasoning_effort=review_reasoning_effort,
                            policy_version=policy_version,
                            reasons=decision.reasons,
                        )
                    )
                    escalated += 1
                    continue
                result_id = str(
                    finalize_candidate(
                        job_id,
                        candidate_id,
                        requires_review=(
                            route == "review" and decision.required
                        ),
                        selection={
                            "decision": (
                                "review_selected"
                                if route == "review"
                                else "primary_selected"
                            ),
                            "policy_version": policy_version,
                            "quality_reasons": list(decision.reasons),
                        },
                    )
                )
            else:
                result_id = str(
                    repository.save_grading_result(job_id, validated)
                )
                current_submission = dict(
                    repository.get_submission(str(job["submission_id"]))
                )
                if current_submission.get("status") == "validating_result":
                    repository.transition_submission(
                        str(job["submission_id"]),
                        "draft_ready",
                    )
            if _generate_report_after_grading(
                repository,
                result_id,
                artifact_root=root,
            ):
                reports_ready += 1
            else:
                reports_failed += 1
            imported += 1
        except (BatchOutputError, GradingResultValidationError):
            can_escalate_now = (
                route in {"primary", "legacy"}
                and review_model_id is not None
                and review_model_id != str(job.get("model_id") or "")
            )
            _record_attempt_safely(
                repository,
                job,
                validation_status=(
                    "escalated" if can_escalate_now else "failed"
                ),
                provider_request_id=record.request_id,
                error_code="grading_result_validation_failed",
                error_message=(
                    "The generated grading result failed schema or mark validation."
                ),
            )
            message = (
                "The generated grading result failed schema or mark "
                "validation and was not stored."
            )
            if can_escalate_now:
                decision = invalid_primary_decision(
                    policy_version=policy_version,
                )
                review_job_ids.append(
                    _request_quality_review(
                        repository,
                        job,
                        review_model_id=str(review_model_id),
                        review_reasoning_effort=review_reasoning_effort,
                        policy_version=policy_version,
                        reasons=decision.reasons,
                    )
                )
                escalated += 1
            elif route == "review":
                _mark_needs_review(
                    repository,
                    job,
                    code="grading_result_validation_failed",
                    message=message,
                )
                needs_review += 1
            else:
                _safe_fail_job(
                    repository,
                    job,
                    code="grading_result_validation_failed",
                    message=message,
                )
                failed += 1
        except Exception:
            _record_attempt_safely(
                repository,
                job,
                validation_status="failed",
                provider_request_id=record.request_id,
                error_code="grading_import_failed",
                error_message="The validated result could not be persisted.",
            )
            if route == "review":
                _mark_needs_review(
                    repository,
                    job,
                    code="grading_import_failed",
                    message=(
                        "The reviewed result could not be safely persisted; "
                        "manual review is required."
                    ),
                )
                needs_review += 1
            else:
                _safe_fail_job(
                    repository,
                    job,
                    code="grading_import_failed",
                    message=(
                        "The grading result could not be safely persisted."
                    ),
                )
                failed += 1

    list_jobs = getattr(repository, "list_grading_jobs", None)
    if callable(list_jobs):
        for pending_review in list_jobs(str(local["batch_id"])):
            if (
                str(pending_review.get("route") or "") == "review"
                and str(pending_review.get("status") or "")
                in {"created", "failed"}
            ):
                review_job_ids.append(str(pending_review["id"]))
    repository.refresh_batch_status(str(local["batch_id"]))
    return {
        "provider_batch_record_id": provider_batch_id,
        "provider_batch_id": provider.id,
        "status": provider.status,
        "imported": imported,
        "failed": failed,
        "skipped": skipped,
        "escalated": escalated,
        "needs_review": needs_review,
        "reports_ready": reports_ready,
        "reports_failed": reports_failed,
        "review_job_ids": sorted(set(review_job_ids)),
    }


__all__ = [
    "BatchImageInput",
    "BatchOutputError",
    "BatchOutputRecord",
    "BatchRequestValidationError",
    "DEFAULT_COMPLETION_WINDOW",
    "OpenAIBatchClient",
    "OpenAIBatchError",
    "OpenAIClientProtocol",
    "GradingRepositoryProtocol",
    "ProviderBatch",
    "RESPONSES_BATCH_ENDPOINT",
    "build_responses_request",
    "extract_response_json",
    "extract_response_text",
    "image_file_to_data_url",
    "parse_batch_output_jsonl",
    "parse_batch_output_line",
    "poll_and_import_batch",
    "prepare_grading_request",
    "submit_prepared_batch",
    "write_batch_jsonl",
]
