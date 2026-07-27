from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from backend.runtime_workers import RuntimeWorkerSupervisor


class FakeProcess:
    def __init__(self) -> None:
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        self.returncode = 0
        return 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


class FakePopen:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.processes: list[FakeProcess] = []

    def __call__(self, command: list[str], **kwargs: Any) -> FakeProcess:
        process = FakeProcess()
        self.calls.append((list(command), dict(kwargs)))
        self.processes.append(process)
        return process


def worker_settings(*, enabled: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        auto_start_workers=enabled,
        auto_worker_shutdown_timeout_seconds=2,
        auto_worker_monitor_seconds=60,
        preprocessing_queue_name="preprocess-q",
        grading_queue_name="grading-q",
        provider_batch_queue_name="provider-q",
    )


def test_supervisor_starts_both_queue_roles_without_shell_or_secrets(
    tmp_path: Path,
) -> None:
    popen = FakePopen()
    supervisor = RuntimeWorkerSupervisor(
        worker_settings(),
        popen_factory=popen,
        project_root=tmp_path,
        log_root=tmp_path / "logs",
    )

    status = supervisor.ensure_running()
    supervisor.ensure_running()

    assert status["ready"]
    assert status["running_worker_count"] == 2
    assert len(popen.calls) == 2
    commands = [call[0] for call in popen.calls]
    assert commands == [
        [
            sys.executable,
            "-m",
            "backend.worker",
            "--queues",
            "preprocess-q",
            "--worker-mode",
            "simple",
        ],
        [
            sys.executable,
            "-m",
            "backend.worker",
            "--queues",
            "grading-q,provider-q",
            "--worker-mode",
            "auto",
        ],
    ]
    assert all(call[1]["shell"] is False for call in popen.calls)
    assert all("OPENAI_API_KEY" not in " ".join(call[0]) for call in popen.calls)

    supervisor.stop()
    assert all(process.terminated for process in popen.processes)


def test_supervisor_restarts_only_an_exited_role(tmp_path: Path) -> None:
    popen = FakePopen()
    supervisor = RuntimeWorkerSupervisor(
        worker_settings(),
        popen_factory=popen,
        project_root=tmp_path,
        log_root=tmp_path / "logs",
    )
    supervisor.ensure_running()
    popen.processes[0].returncode = 1

    status = supervisor.ensure_running()

    assert status["ready"]
    assert len(popen.calls) == 3
    assert popen.calls[-1][0][-3:] == [
        "preprocess-q",
        "--worker-mode",
        "simple",
    ]
    supervisor.stop()


def test_disabled_supervisor_never_spawns_processes(tmp_path: Path) -> None:
    popen = FakePopen()
    supervisor = RuntimeWorkerSupervisor(
        worker_settings(enabled=False),
        popen_factory=popen,
        project_root=tmp_path,
        log_root=tmp_path / "logs",
    )

    status = supervisor.start()

    assert status["enabled"] is False
    assert status["ready"] is True
    assert popen.calls == []
