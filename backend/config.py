"""Application configuration with safe project-local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_TROCR_CHECKPOINT = (
    PROJECT_ROOT / "backend" / "models" / "checkpoints" / "trocr-small-printed"
)
DEFAULT_TROCR_MODEL = (
    str(LOCAL_TROCR_CHECKPOINT)
    if (LOCAL_TROCR_CHECKPOINT / "model.safetensors").is_file()
    else "microsoft/trocr-small-printed"
)


def _boolean_setting(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value.")


@dataclass(frozen=True, slots=True)
class Settings:
    database_path: Path = Path(
        os.getenv(
            "AI_EXAMINER_DATABASE_PATH",
            PROJECT_ROOT / "database" / "ai_examiner_temp.sqlite3",
        )
    )
    artifact_root: Path = Path(
        os.getenv(
            "AI_EXAMINER_ARTIFACT_ROOT",
            PROJECT_ROOT / "database" / "artifacts",
        )
    )
    trocr_model: str = os.getenv("AI_EXAMINER_TROCR_MODEL", DEFAULT_TROCR_MODEL)
    render_dpi: int = int(os.getenv("AI_EXAMINER_RENDER_DPI", "220"))
    maximum_pdf_pages: int = int(os.getenv("AI_EXAMINER_MAX_PDF_PAGES", "100"))
    maximum_upload_mb: int = int(os.getenv("AI_EXAMINER_MAX_UPLOAD_MB", "50"))
    maximum_batch_size: int = int(os.getenv("AI_EXAMINER_MAX_BATCH_SIZE", "100"))
    redis_url: str = os.getenv("AI_EXAMINER_REDIS_URL", "redis://127.0.0.1:6379/0")
    preprocessing_queue_name: str = os.getenv(
        "AI_EXAMINER_PREPROCESSING_QUEUE", "ai-examiner-preprocessing"
    )
    grading_queue_name: str = os.getenv(
        "AI_EXAMINER_GRADING_QUEUE", "ai-examiner-grading"
    )
    provider_batch_queue_name: str = os.getenv(
        "AI_EXAMINER_PROVIDER_BATCH_QUEUE", "ai-examiner-provider-batches"
    )
    auto_start_workers: bool = _boolean_setting(
        "AI_EXAMINER_AUTO_START_WORKERS",
        True,
    )
    auto_worker_monitor_seconds: int = int(
        os.getenv("AI_EXAMINER_AUTO_WORKER_MONITOR_SECONDS", "5")
    )
    auto_worker_shutdown_timeout_seconds: int = int(
        os.getenv("AI_EXAMINER_AUTO_WORKER_SHUTDOWN_SECONDS", "10")
    )
    openai_primary_model: str = os.getenv(
        "AI_EXAMINER_OPENAI_PRIMARY_MODEL", "gpt-5.6-terra"
    )
    openai_review_model: str = os.getenv(
        "AI_EXAMINER_OPENAI_REVIEW_MODEL", "gpt-5.6-sol"
    )
    openai_primary_reasoning_effort: str = os.getenv(
        "AI_EXAMINER_OPENAI_PRIMARY_REASONING_EFFORT", "medium"
    )
    openai_review_reasoning_effort: str = os.getenv(
        "AI_EXAMINER_OPENAI_REVIEW_REASONING_EFFORT", "high"
    )
    openai_image_detail: str = os.getenv(
        "AI_EXAMINER_OPENAI_IMAGE_DETAIL", "high"
    )
    grading_prompt_version: str = os.getenv(
        "AI_EXAMINER_GRADING_PROMPT_VERSION", "grading-v3"
    )
    escalation_medium_confidence_count: int = int(
        os.getenv("AI_EXAMINER_ESCALATION_MEDIUM_CONFIDENCE_COUNT", "5")
    )
    grading_policy_version: str = os.getenv(
        "AI_EXAMINER_GRADING_POLICY_VERSION", "terra-sol-v1"
    )
    openai_batch_completion_window: str = os.getenv(
        "AI_EXAMINER_OPENAI_BATCH_COMPLETION_WINDOW", "24h"
    )
    openai_batch_max_mb: int = int(
        os.getenv("AI_EXAMINER_OPENAI_BATCH_MAX_MB", "190")
    )
    openai_batch_output_expiry_seconds: int = int(
        os.getenv("AI_EXAMINER_OPENAI_BATCH_OUTPUT_EXPIRY_SECONDS", "86400")
    )
    provider_batch_poll_seconds: int = int(
        os.getenv("AI_EXAMINER_PROVIDER_BATCH_POLL_SECONDS", "60")
    )
    usd_to_pkr: float = float(
        os.getenv("AI_EXAMINER_USD_TO_PKR", "280.00")
    )
    openai_batch_pricing_json: str = os.getenv(
        "AI_EXAMINER_OPENAI_BATCH_PRICING_JSON",
        "",
    )


settings = Settings()


def grading_policy_payload(
    configured: Settings = settings,
) -> dict[str, str | int]:
    """Return the versioned model policy frozen onto every newly created batch."""

    if configured.openai_primary_model == configured.openai_review_model:
        raise ValueError("Primary and review models must be different.")
    if configured.openai_primary_reasoning_effort not in {
        "none",
        "low",
        "medium",
        "high",
        "xhigh",
    }:
        raise ValueError("Primary reasoning effort is invalid.")
    if configured.openai_review_reasoning_effort not in {
        "none",
        "low",
        "medium",
        "high",
        "xhigh",
    }:
        raise ValueError("Review reasoning effort is invalid.")
    if configured.openai_image_detail not in {"low", "high", "original"}:
        raise ValueError("OpenAI image detail must be low, high, or original.")
    if configured.escalation_medium_confidence_count < 1:
        raise ValueError(
            "The medium-confidence escalation count must be positive."
        )
    return {
        "policy_version": configured.grading_policy_version,
        "prompt_version": configured.grading_prompt_version,
        "primary_model": configured.openai_primary_model,
        "primary_reasoning_effort": (
            configured.openai_primary_reasoning_effort
        ),
        "review_model": configured.openai_review_model,
        "review_reasoning_effort": configured.openai_review_reasoning_effort,
        "image_detail": configured.openai_image_detail,
        "medium_confidence_count": (
            configured.escalation_medium_confidence_count
        ),
        "maximum_quality_escalations": 1,
    }
