from __future__ import annotations

import os

from rq import SimpleWorker
from rq.timeouts import TimerDeathPenalty

from backend.worker import (
    _load_project_environment,
    _windows_timer_worker_class,
)


def test_windows_timer_worker_uses_documented_timeout_fallback() -> None:
    worker_class = _windows_timer_worker_class()

    assert issubclass(worker_class, SimpleWorker)
    assert worker_class.death_penalty_class is TimerDeathPenalty


def test_project_environment_does_not_override_process_values(
    monkeypatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "process-secret-placeholder")

    _load_project_environment()

    assert os.environ["OPENAI_API_KEY"] == "process-secret-placeholder"
