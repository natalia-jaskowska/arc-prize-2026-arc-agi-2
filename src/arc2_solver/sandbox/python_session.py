"""Persistent subprocess Python sandbox with per-call timeouts and output truncation.

Both Pass 1 (60 s timeout, 1,000-char output cap, `task` preloaded) and Pass 2
(30 s timeout, 32,000-char output cap, `train_in`/`train_out`/`test_in`/`test_out`
preloaded) share this subprocess execution architecture so variables, helper functions,
and imports persist across turns while memory/infinite loops remain isolated.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import threading
import time
from typing import Any


def truncate_output(text: str, max_chars: int) -> str:
    """Head+tail truncate long tool outputs cleanly to stay within budget."""
    if len(text) <= max_chars:
        return text
    marker = f"\n... [truncated {len(text) - max_chars} chars] ...\n"
    keep = max(0, max_chars - len(marker))
    head = keep // 2
    tail = keep - head
    return text[:head] + marker + (text[-tail:] if tail else "")


@dataclass(frozen=True)
class ExecutionResult:
    """Structured outcome of one persistent Python execution turn."""

    stdout: str
    stderr: str
    ok: bool
    timed_out: bool
    elapsed_seconds: float
    exported_test_out: list[Any] | None = None

    def format_for_model(self, max_chars: int) -> str:
        parts: list[str] = []
        if self.stdout:
            parts.append(self.stdout)
        if self.stderr:
            parts.append(f"[stderr]\n{self.stderr}")
        if self.timed_out:
            parts.append("[error] Python execution timed out; worker restarted.")
        body = "\n".join(parts).strip() or "(no output)"
        return truncate_output(body, max_chars)


_WORKER_SCRIPT = textwrap.dedent(
    """\
    import contextlib, io, json, os, sys, traceback
    from pathlib import Path

    # Pre-imported scientific helpers matching the competition sandbox
    import numpy as np

    _BOOTSTRAP = Path(sys.argv[1])
    _NAMESPACE = {"__name__": "__main__", "np": np, "json": json, "Path": Path}
    if _BOOTSTRAP.is_file():
        _payload = json.loads(_BOOTSTRAP.read_text(encoding="utf-8"))
        for _k, _v in _payload.items():
            _NAMESPACE[_k] = _v

    _REAL_STDOUT = sys.stdout
    _REAL_STDIN = sys.stdin

    def _emit(obj):
        _REAL_STDOUT.write(json.dumps(obj, ensure_ascii=False) + "\\n")
        _REAL_STDOUT.flush()

    def _safe_export_test_out():
        if "test_out" not in _NAMESPACE:
            return None
        raw = _NAMESPACE["test_out"]
        if not isinstance(raw, list):
            return None
        exported = []
        for item in raw:
            if item is None:
                exported.append(None)
            elif hasattr(item, "tolist"):
                exported.append(item.tolist())
            else:
                exported.append(item)
        return exported

    for _line in _REAL_STDIN:
        _line = _line.strip()
        if not _line:
            continue
        _req = json.loads(_line)
        _code = _req["code"]
        _out, _err = io.StringIO(), io.StringIO()
        _ok = True
        with contextlib.redirect_stdout(_out), contextlib.redirect_stderr(_err):
            try:
                exec(compile(_code, "<arc_sandbox>", "exec"), _NAMESPACE)
            except BaseException:
                _ok = False
                traceback.print_exc(file=_err)
        try:
            _test_out = _safe_export_test_out()
            json.dumps(_test_out)
        except Exception:
            _test_out = None
        _emit({
            "ok": _ok,
            "stdout": _out.getvalue(),
            "stderr": _err.getvalue(),
            "test_out": _test_out,
        })
    """
)


class PersistentPythonSession:
    """Long-lived isolated Python worker subprocess with automatic restart on timeout/crash."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        bootstrap_globals: dict[str, Any] | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.timeout_seconds = timeout_seconds
        self._bootstrap_path = self.workspace / ".sandbox_bootstrap.json"
        if bootstrap_globals is not None:
            self._bootstrap_path.write_text(
                json.dumps(bootstrap_globals, ensure_ascii=False), encoding="utf-8"
            )
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._start_worker()

    def _start_worker(self) -> None:
        self._terminate_worker()
        env = {
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        self._proc = subprocess.Popen(
            [sys.executable, "-c", _WORKER_SCRIPT, str(self._bootstrap_path)],
            cwd=str(self.workspace),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )

    def _terminate_worker(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                proc.kill()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def execute(self, code: str, *, timeout: float | None = None) -> ExecutionResult:
        """Execute `code` in the persistent session, restarting the worker if it times out."""
        limit = self.timeout_seconds if timeout is None else timeout
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start_worker()
            proc = self._proc
            assert proc is not None and proc.stdin is not None and proc.stdout is not None
            started = time.monotonic()
            proc.stdin.write(json.dumps({"code": code}) + "\n")
            proc.stdin.flush()

            response_box: list[str] = []

            def _reader() -> None:
                line = proc.stdout.readline()  # type: ignore[union-attr]
                if line:
                    response_box.append(line)

            reader = threading.Thread(target=_reader, daemon=True)
            reader.start()
            reader.join(timeout=limit)
            elapsed = time.monotonic() - started

            if reader.is_alive():
                self._start_worker()
                return ExecutionResult(
                    stdout="",
                    stderr=f"Execution exceeded {limit:.1f}s timeout.",
                    ok=False,
                    timed_out=True,
                    elapsed_seconds=elapsed,
                )

            if not response_box:
                stderr_tail = ""
                if proc.stderr is not None:
                    try:
                        stderr_tail = proc.stderr.read()
                    except OSError:
                        pass
                self._start_worker()
                return ExecutionResult(
                    stdout="",
                    stderr=stderr_tail or "Python worker exited unexpectedly.",
                    ok=False,
                    timed_out=False,
                    elapsed_seconds=elapsed,
                )

            payload = json.loads(response_box[0])
            return ExecutionResult(
                stdout=payload.get("stdout", ""),
                stderr=payload.get("stderr", ""),
                ok=bool(payload.get("ok", False)),
                timed_out=False,
                elapsed_seconds=elapsed,
                exported_test_out=payload.get("test_out"),
            )

    def close(self) -> None:
        with self._lock:
            self._terminate_worker()

    def __enter__(self) -> PersistentPythonSession:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
