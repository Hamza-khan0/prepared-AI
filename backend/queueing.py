"""Redis/RQ transport adapters and durable batch queue orchestration.

Only stable database identifiers cross the queue boundary.  Student names,
PDF bytes, filesystem paths, OCR content, and model prompts are always loaded
by workers from the SQLite system of record.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Protocol


PREPROCESSING_TASK = "backend.workers.process_submission_job"
GRADING_DISPATCH_TASK = "backend.workers.enqueue_grading_batch_job"
GRADING_TASK = "backend.workers.prepare_grading_job"
GRADING_BATCH_SUBMIT_TASK = "backend.workers.submit_openai_batch_job"


class QueueTransport(Protocol):
    def enqueue(self, task_name: str, **kwargs: Any) -> Any:
        """Enqueue a task and return either its ID or a job with an ``id``."""


class QueueConfigurationError(RuntimeError):
    """Raised when the optional Redis/RQ runtime is unavailable."""


@dataclass(frozen=True, slots=True)
class RqPolicy:
    job_timeout_seconds: int = 1_800
    result_ttl_seconds: int = 86_400
    failure_ttl_seconds: int = 604_800
    retry_intervals_seconds: tuple[int, ...] = (30, 120, 600)

    def __post_init__(self) -> None:
        if self.job_timeout_seconds <= 0:
            raise ValueError("job_timeout_seconds must be positive")
        if self.result_ttl_seconds < 0 or self.failure_ttl_seconds < 0:
            raise ValueError("RQ TTL values cannot be negative")
        if any(interval <= 0 for interval in self.retry_intervals_seconds):
            raise ValueError("RQ retry intervals must be positive")


class RedisQueueTransport:
    """Small RQ adapter with deterministic, duplicate-safe job identifiers.

    Redis and RQ are imported only by :meth:`from_url`; merely importing the
    application remains safe in offline syntax and logic tests.
    """

    def __init__(self, rq_queue: Any, *, policy: RqPolicy | None = None) -> None:
        self._queue = rq_queue
        self._policy = policy or RqPolicy()

    @classmethod
    def from_url(
        cls,
        redis_url: str,
        *,
        queue_name: str = "ai-examiner",
        policy: RqPolicy | None = None,
    ) -> "RedisQueueTransport":
        if not redis_url or not redis_url.strip():
            raise QueueConfigurationError("A Redis URL is required.")
        try:
            from redis import Redis
            from rq import Queue
        except ImportError as exc:  # pragma: no cover - optional runtime
            raise QueueConfigurationError(
                "Install redis and rq before starting queue workers."
            ) from exc

        try:
            connection = Redis.from_url(
                redis_url,
                decode_responses=False,
                socket_connect_timeout=5,
                socket_timeout=10,
                health_check_interval=30,
            )
            queue = Queue(name=queue_name, connection=connection)
        except Exception as exc:  # pragma: no cover - external service
            raise QueueConfigurationError(
                "The Redis queue could not be configured."
            ) from exc
        return cls(queue, policy=policy)

    def enqueue(self, task_name: str, **kwargs: Any) -> str:
        return self._enqueue(task_name, kwargs=kwargs)

    def enqueue_after(
        self,
        task_name: str,
        *,
        dependency_ids: list[str],
        **kwargs: Any,
    ) -> str:
        """Enqueue a coordinator after all student jobs reach a terminal state."""

        if not dependency_ids:
            raise ValueError("At least one dependency job ID is required.")
        try:
            from rq.job import Dependency, Job
            from rq.exceptions import NoSuchJobError
        except ImportError as exc:  # pragma: no cover - optional runtime
            raise QueueConfigurationError(
                "The installed RQ version does not support dependencies."
            ) from exc

        jobs: list[Any] = []
        for dependency_id in dependency_ids:
            try:
                job = Job.fetch(dependency_id, connection=self._queue.connection)
            except NoSuchJobError:
                job = None
            if job is None:
                raise QueueConfigurationError(
                    "A grading dependency job could not be resolved."
                )
            jobs.append(job)
        dependency = Dependency(jobs=jobs, allow_failure=True)
        return self._enqueue(
            task_name,
            kwargs=kwargs,
            depends_on=dependency,
        )

    def _enqueue(
        self,
        task_name: str,
        *,
        kwargs: dict[str, Any],
        depends_on: Any | None = None,
    ) -> str:
        if not task_name or not isinstance(task_name, str):
            raise ValueError("task_name must be a non-empty import path")
        _validate_identifier_payload(kwargs)
        stable_job_id = _stable_transport_job_id(task_name, kwargs)

        # Returning an already-known job makes API retries idempotent.  Worker
        # state in SQLite remains authoritative, not the RQ result payload.
        fetch_job = getattr(self._queue, "fetch_job", None)
        if callable(fetch_job):
            try:
                existing = fetch_job(stable_job_id)
            except Exception:
                existing = None
            if existing is not None:
                get_status = getattr(existing, "get_status", None)
                try:
                    existing_status = (
                        str(get_status(refresh=True))
                        if callable(get_status)
                        else ""
                    )
                except Exception:
                    existing_status = ""
                normalized_status = existing_status.lower().rsplit(".", 1)[-1]
                if normalized_status in {
                    "finished",
                    "failed",
                    "canceled",
                    "cancelled",
                    "stopped",
                }:
                    delete = getattr(existing, "delete", None)
                    if callable(delete):
                        delete()
                    else:
                        return str(getattr(existing, "id", stable_job_id))
                else:
                    return str(getattr(existing, "id", stable_job_id))

        enqueue_options: dict[str, Any] = {
            "kwargs": dict(kwargs),
            "job_id": stable_job_id,
            "unique": True,
            "job_timeout": self._policy.job_timeout_seconds,
            "result_ttl": self._policy.result_ttl_seconds,
            "failure_ttl": self._policy.failure_ttl_seconds,
        }
        if self._policy.retry_intervals_seconds:
            try:
                from rq import Retry
            except ImportError as exc:  # pragma: no cover - optional runtime
                raise QueueConfigurationError(
                    "Install rq before enqueueing worker jobs."
                ) from exc
            enqueue_options["retry"] = Retry(
                max=len(self._policy.retry_intervals_seconds),
                interval=list(self._policy.retry_intervals_seconds),
            )
        if depends_on is not None:
            enqueue_options["depends_on"] = depends_on

        job = self._queue.enqueue(task_name, **enqueue_options)
        return _transport_id(job)


class BatchQueueOrchestrator:
    """Create durable records, then dispatch one lightweight job per student."""

    def __init__(self, repository: Any, queue: QueueTransport) -> None:
        self.repository = repository
        self.queue = queue

    def enqueue_preprocessing(self, batch_id: str) -> list[str]:
        submissions = _ordered_submissions(
            self.repository.list_submissions(batch_id)
        )
        transport_ids: list[str] = []

        for submission in submissions:
            submission_id = str(submission["id"])
            status = str(submission.get("status", ""))
            if status == "ready_for_grading":
                continue
            if status not in {"uploaded", "failed"}:
                # An active worker or unsupported state must not be duplicated.
                continue
            try:
                queued = self.queue.enqueue(
                    PREPROCESSING_TASK,
                    submission_id=submission_id,
                )
                transport_id = _transport_id(queued)
                transport_ids.append(transport_id)
                _record_submission_transport(
                    self.repository,
                    submission_id,
                    transport_id,
                )
            except Exception:
                _fail_submission_queue_safely(
                    self.repository,
                    submission_id,
                )
                # Queue failure is isolated to this student.
                continue
        return transport_ids

    def enqueue_grading(
        self,
        batch_id: str,
        marking_scheme_id: str,
        prompt_version: str,
        model_id: str,
        *,
        route: str = "primary",
        reasoning_effort: str | None = None,
        policy_version: str | None = None,
    ) -> list[str]:
        if not prompt_version.strip():
            raise ValueError("prompt_version is required")
        if not model_id.strip():
            raise ValueError("model_id is required")
        set_prompt_version = getattr(
            self.repository, "set_batch_prompt_version", None
        )
        if callable(set_prompt_version):
            set_prompt_version(batch_id, prompt_version)

        submissions = _ordered_submissions(
            self.repository.list_submissions(batch_id)
        )
        transport_ids: list[str] = []
        for submission in submissions:
            if submission.get("status") != "ready_for_grading":
                continue
            submission_id = str(submission["id"])
            try:
                grading_job_id = self.repository.create_grading_job(
                    submission_id=submission_id,
                    marking_scheme_id=marking_scheme_id,
                    prompt_version=prompt_version,
                    model_id=model_id,
                    route=route,
                    reasoning_effort=reasoning_effort,
                    policy_version=policy_version,
                )
            except Exception:
                # A duplicate idempotency record may already exist.  Reuse it
                # when the repository exposes a lookup; otherwise isolate this
                # one submission and continue.
                grading_job_id = _find_existing_grading_job_id(
                    self.repository,
                    submission_id=submission_id,
                    marking_scheme_id=marking_scheme_id,
                    prompt_version=prompt_version,
                    model_id=model_id,
                )
                if grading_job_id is None:
                    continue

            try:
                queued = self.queue.enqueue(
                    GRADING_TASK,
                    grading_job_id=str(grading_job_id),
                )
                transport_id = _transport_id(queued)
                _record_grading_transport(
                    self.repository,
                    str(grading_job_id),
                    transport_id,
                )
                transport_ids.append(transport_id)
            except Exception:
                _fail_grading_queue_safely(
                    self.repository,
                    str(grading_job_id),
                )
                # One Redis outage or malformed job never blocks siblings.
                continue

        enqueue_after = getattr(self.queue, "enqueue_after", None)
        if transport_ids and callable(enqueue_after):
            try:
                enqueue_after(
                    GRADING_BATCH_SUBMIT_TASK,
                    dependency_ids=transport_ids,
                    batch_id=batch_id,
                    model_id=model_id,
                )
            except Exception:
                # Student preparation jobs are still valid and durable.  A
                # manual/idempotent coordinator retry can submit them later.
                pass
        return transport_ids

    def enqueue_existing_grading_jobs(
        self,
        grading_job_ids: list[str],
    ) -> list[str]:
        """Queue already-created review jobs and one homogeneous coordinator."""

        transport_ids: list[str] = []
        batch_ids: set[str] = set()
        model_ids: set[str] = set()
        for grading_job_id in grading_job_ids:
            job = dict(self.repository.get_grading_job(grading_job_id))
            if job.get("status") in {
                "queued",
                "preparing",
                "prepared",
                "provider_submitted",
                "grading",
                "validating_result",
                "draft_ready",
            }:
                continue
            if job.get("status") not in {"created", "failed"}:
                continue
            batch_ids.add(str(job["batch_id"]))
            model_ids.add(str(job["model_id"]))
            try:
                queued = self.queue.enqueue(
                    GRADING_TASK,
                    grading_job_id=grading_job_id,
                )
                transport_id = _transport_id(queued)
                _record_grading_transport(
                    self.repository,
                    grading_job_id,
                    transport_id,
                )
                transport_ids.append(transport_id)
            except Exception:
                _fail_grading_queue_safely(
                    self.repository,
                    grading_job_id,
                )
        enqueue_after = getattr(self.queue, "enqueue_after", None)
        if (
            transport_ids
            and callable(enqueue_after)
            and len(batch_ids) == 1
            and len(model_ids) == 1
        ):
            try:
                enqueue_after(
                    GRADING_BATCH_SUBMIT_TASK,
                    dependency_ids=transport_ids,
                    batch_id=next(iter(batch_ids)),
                    model_id=next(iter(model_ids)),
                )
            except Exception:
                pass
        return transport_ids


def _ordered_submissions(rows: Any) -> list[dict[str, Any]]:
    submissions = [dict(row) for row in rows]
    return sorted(
        submissions,
        key=lambda item: (
            str(item.get("created_at", "")),
            str(item.get("id", "")),
        ),
    )


def _transport_id(job_or_id: Any) -> str:
    if isinstance(job_or_id, str) and job_or_id:
        return job_or_id
    candidate = getattr(job_or_id, "id", None)
    if candidate:
        return str(candidate)
    raise RuntimeError("The queue did not return a transport job ID.")


def _stable_transport_job_id(
    task_name: str,
    kwargs: dict[str, Any],
) -> str:
    canonical = json.dumps(
        {"task": task_name, "kwargs": kwargs},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
    task_label = task_name.rsplit(".", 1)[-1].replace("_job", "")
    return f"ai-examiner-{task_label}-{digest}"


def _validate_identifier_payload(kwargs: dict[str, Any]) -> None:
    if not kwargs:
        raise ValueError("A stable database identifier payload is required.")
    for key, value in kwargs.items():
        if not key.endswith("_id"):
            raise ValueError(
                "Only stable database identifiers may cross the Redis queue."
            )
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string.")
        if len(value) > 128:
            raise ValueError(f"{key} is too long.")


def _record_submission_transport(
    repository: Any,
    submission_id: str,
    transport_job_id: str,
) -> None:
    for method_name in (
        "set_submission_transport_id",
        "set_submission_transport_job_id",
    ):
        method = getattr(repository, method_name, None)
        if callable(method):
            method(submission_id, transport_job_id)
            return


def _record_grading_transport(
    repository: Any,
    grading_job_id: str,
    transport_job_id: str,
) -> None:
    for method_name in (
        "set_grading_job_transport_id",
        "set_grading_transport_job_id",
    ):
        method = getattr(repository, method_name, None)
        if callable(method):
            method(grading_job_id, transport_job_id)
            return
    raise RuntimeError(
        "BatchRepository must persist the grading transport job ID."
    )


def _find_existing_grading_job_id(
    repository: Any,
    *,
    submission_id: str,
    marking_scheme_id: str,
    prompt_version: str,
    model_id: str,
) -> str | None:
    method = getattr(repository, "find_grading_job", None)
    if not callable(method):
        return None
    row = method(
        submission_id=submission_id,
        marking_scheme_id=marking_scheme_id,
        prompt_version=prompt_version,
        model_id=model_id,
    )
    if row is None:
        return None
    if isinstance(row, str):
        return row
    return str(row["id"])


def _fail_submission_queue_safely(
    repository: Any,
    submission_id: str,
) -> None:
    try:
        repository.transition_submission(
            submission_id,
            "failed",
            error_code="queue_enqueue_failed",
            error_message=(
                "This student could not be queued for processing. It can be "
                "retried after the queue service is available."
            ),
        )
    except Exception:
        # Never replace the original queue error with a cross-student failure.
        return


def _fail_grading_queue_safely(
    repository: Any,
    grading_job_id: str,
) -> None:
    try:
        repository.transition_grading_job(
            grading_job_id,
            "failed",
            error_code="queue_enqueue_failed",
            error_message=(
                "This student could not be queued for grading. It can be "
                "retried after the queue service is available."
            ),
        )
    except Exception:
        return
