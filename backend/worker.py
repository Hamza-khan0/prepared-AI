"""Command-line entry point for Redis Queue workers.

Example:

    python -m backend.worker --queues ai-examiner

Importing this module is offline-safe; Redis/RQ are loaded only inside
``main``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence


def _load_project_environment() -> None:
    """Load project-local development settings without overriding real env."""

    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise SystemExit(
            "Install python-dotenv before starting AI Examiner workers."
        ) from exc
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env", override=False)


def _windows_timer_worker_class():
    """Return RQ's documented Windows-safe in-process worker variant."""

    from rq import SimpleWorker
    from rq.timeouts import TimerDeathPenalty

    class WindowsTimerWorker(SimpleWorker):
        """Run jobs in-process with thread-based timeouts on Windows."""

        death_penalty_class = TimerDeathPenalty

    return WindowsTimerWorker


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run AI Examiner Redis Queue workers."
    )
    parser.add_argument(
        "--queues",
        default=None,
        help="Comma-separated RQ queue names (defaults to configured queue).",
    )
    parser.add_argument(
        "--without-scheduler",
        action="store_true",
        help="Disable the RQ scheduler loop used for bounded retry intervals.",
    )
    parser.add_argument(
        "--worker-mode",
        choices=("auto", "spawn", "simple"),
        default="auto",
        help=(
            "Worker process model. Auto uses a timer-protected in-process "
            "worker on Windows because RQ SpawnWorker is not reliable there. "
            "Simple mode remains restricted to preprocessing."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    _load_project_environment()
    from .config import settings

    redis_url = str(
        getattr(settings, "redis_url", "redis://localhost:6379/0")
    )
    configured_queue = ",".join(
        [
            str(settings.preprocessing_queue_name),
            str(settings.grading_queue_name),
            str(settings.provider_batch_queue_name),
        ]
    )
    queue_names = [
        item.strip()
        for item in (args.queues or configured_queue).split(",")
        if item.strip()
    ]
    if not queue_names:
        raise SystemExit("At least one RQ queue name is required.")

    try:
        from redis import Redis
        from rq import Queue, SimpleWorker, SpawnWorker, Worker
    except ImportError as exc:
        raise SystemExit(
            "Install the backend Redis dependencies before running workers."
        ) from exc

    connection = Redis.from_url(
        redis_url,
        decode_responses=False,
        socket_connect_timeout=5,
        socket_timeout=10,
        health_check_interval=30,
    )
    queues = [Queue(name, connection=connection) for name in queue_names]
    if args.worker_mode == "simple":
        if queue_names != [str(settings.preprocessing_queue_name)]:
            raise SystemExit(
                "Simple mode is restricted to the dedicated preprocessing "
                "queue."
            )
        worker_class = SimpleWorker
    elif args.worker_mode == "spawn":
        worker_class = SpawnWorker
    else:
        worker_class = (
            _windows_timer_worker_class()
            if os.name == "nt"
            else Worker
        )
    worker = worker_class(queues, connection=connection)
    completed_normally = worker.work(
        with_scheduler=not args.without_scheduler
    )
    return 0 if completed_normally else 1


if __name__ == "__main__":  # pragma: no cover - CLI boundary
    raise SystemExit(main())
