"""Backend-owned lifecycle for the Redis/RQ worker processes.

The UI only enqueues durable identifiers.  These child processes consume the
existing queues so a local operator does not need separate worker terminals.
No provider credentials are placed on command lines or returned by the API.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Callable

from .config import PROJECT_ROOT


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WorkerSpec:
    """One independently supervised worker role."""

    name: str
    queue_names: tuple[str, ...]
    worker_mode: str

    def command(self) -> list[str]:
        return [
            sys.executable,
            "-m",
            "backend.worker",
            "--queues",
            ",".join(self.queue_names),
            "--worker-mode",
            self.worker_mode,
        ]


@dataclass(slots=True)
class _ManagedProcess:
    process: Any
    stdout: BinaryIO
    stderr: BinaryIO


class RuntimeWorkerSupervisor:
    """Start, monitor, and stop the workers owned by one API process."""

    def __init__(
        self,
        configured: Any,
        *,
        popen_factory: Callable[..., Any] = subprocess.Popen,
        project_root: Path = PROJECT_ROOT,
        log_root: Path | None = None,
    ) -> None:
        self.enabled = bool(configured.auto_start_workers)
        self.shutdown_timeout_seconds = max(
            1,
            int(configured.auto_worker_shutdown_timeout_seconds),
        )
        self.monitor_interval_seconds = max(
            1,
            int(configured.auto_worker_monitor_seconds),
        )
        self.project_root = Path(project_root).resolve()
        self.log_root = (
            Path(log_root).resolve()
            if log_root is not None
            else (self.project_root / "tmp" / "worker-runtime").resolve()
        )
        self.specs = (
            WorkerSpec(
                name="preprocessing",
                queue_names=(str(configured.preprocessing_queue_name),),
                worker_mode="simple",
            ),
            WorkerSpec(
                name="grading-provider",
                queue_names=(
                    str(configured.grading_queue_name),
                    str(configured.provider_batch_queue_name),
                ),
                worker_mode="auto",
            ),
        )
        self._popen = popen_factory
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        self._processes: dict[str, _ManagedProcess] = {}
        self._last_start_error: str | None = None

    def start(self) -> dict[str, Any]:
        """Start missing workers and a lightweight self-healing monitor."""

        if not self.enabled:
            return self.status()
        self._stop_event.clear()
        self.ensure_running()
        with self._lock:
            if (
                self._monitor_thread is None
                or not self._monitor_thread.is_alive()
            ):
                self._monitor_thread = threading.Thread(
                    target=self._monitor,
                    name="ai-examiner-worker-supervisor",
                    daemon=True,
                )
                self._monitor_thread.start()
        return self.status()

    def ensure_running(self) -> dict[str, Any]:
        """Idempotently replace only child workers that have exited."""

        if not self.enabled or self._stop_event.is_set():
            return self.status()
        with self._lock:
            start_failed = False
            for spec in self.specs:
                current = self._processes.get(spec.name)
                if current is not None and current.process.poll() is None:
                    continue
                if current is not None:
                    self._close_logs(current)
                    self._processes.pop(spec.name, None)
                try:
                    self._processes[spec.name] = self._spawn(spec)
                except Exception:
                    start_failed = True
                    self._last_start_error = (
                        "One or more automatic queue workers could not be started."
                    )
                    LOGGER.exception(
                        "Could not start the automatic %s worker.",
                        spec.name,
                    )
            if not start_failed and all(
                managed.process.poll() is None
                for managed in self._processes.values()
            ) and len(self._processes) == len(self.specs):
                self._last_start_error = None
        return self.status()

    def stop(self) -> None:
        """Stop owned children without affecting independently-run workers."""

        self._stop_event.set()
        monitor = self._monitor_thread
        if monitor is not None and monitor is not threading.current_thread():
            monitor.join(timeout=min(2, self.shutdown_timeout_seconds))

        with self._lock:
            managed = list(self._processes.values())
        for item in managed:
            if item.process.poll() is None:
                try:
                    item.process.terminate()
                except OSError:
                    pass

        deadline = time.monotonic() + self.shutdown_timeout_seconds
        for item in managed:
            if item.process.poll() is None:
                remaining = max(0.1, deadline - time.monotonic())
                try:
                    item.process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    try:
                        item.process.kill()
                        item.process.wait(timeout=2)
                    except (OSError, subprocess.TimeoutExpired):
                        LOGGER.warning(
                            "An automatic queue worker did not stop cleanly."
                        )
            self._close_logs(item)
        with self._lock:
            self._processes.clear()
            self._monitor_thread = None

    def status(self) -> dict[str, Any]:
        """Return content-free health metadata suitable for the API."""

        with self._lock:
            workers = []
            for spec in self.specs:
                managed = self._processes.get(spec.name)
                running = (
                    managed is not None and managed.process.poll() is None
                )
                workers.append({"name": spec.name, "running": running})
            running_count = sum(item["running"] for item in workers)
            return {
                "enabled": self.enabled,
                "ready": (not self.enabled) or running_count == len(self.specs),
                "running_worker_count": running_count,
                "worker_count": len(self.specs),
                "workers": workers,
                "error_message": self._last_start_error,
            }

    def _monitor(self) -> None:
        while not self._stop_event.wait(self.monitor_interval_seconds):
            self.ensure_running()

    def _spawn(self, spec: WorkerSpec) -> _ManagedProcess:
        self.log_root.mkdir(parents=True, exist_ok=True)
        stdout_path = self.log_root / f"auto-{spec.name}.out.log"
        stderr_path = self.log_root / f"auto-{spec.name}.err.log"
        stdout = stdout_path.open("ab", buffering=0)
        try:
            stderr = stderr_path.open("ab", buffering=0)
        except Exception:
            stdout.close()
            raise

        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        kwargs: dict[str, Any] = {
            "cwd": str(self.project_root),
            "env": environment,
            "stdin": subprocess.DEVNULL,
            "stdout": stdout,
            "stderr": stderr,
            "shell": False,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(
                subprocess,
                "CREATE_NO_WINDOW",
                0,
            )
        else:
            kwargs["start_new_session"] = True
        try:
            process = self._popen(spec.command(), **kwargs)
        except Exception:
            stdout.close()
            stderr.close()
            raise
        LOGGER.info(
            "Started automatic %s queue worker.",
            spec.name,
        )
        return _ManagedProcess(process=process, stdout=stdout, stderr=stderr)

    @staticmethod
    def _close_logs(managed: _ManagedProcess) -> None:
        for stream in (managed.stdout, managed.stderr):
            try:
                stream.close()
            except OSError:
                pass


__all__ = ["RuntimeWorkerSupervisor", "WorkerSpec"]
