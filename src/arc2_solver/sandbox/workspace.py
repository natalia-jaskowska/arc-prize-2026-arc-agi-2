"""Pass 1 (C8) workspace manager: file tools, terminal tool, and automatic transform evaluation.

Manages the per-task directory containing:
- `task.json` (ASCII demonstrations and test queries)
- `attempt1/query{i}.txt` and `attempt2/query{i}.txt` (candidate predictions)
- `transform1.py` / `transform2.py` (automatically evaluated on all train pairs & test queries
  in a fresh subprocess whenever modified, producing `test_results{k}.json` and
  `transform{k}_outputs/`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import textwrap
from typing import Any

from ..grids import AsciiGrid, Grid, diff_grids, to_ascii, to_numeric, validate_ascii_rows
from .python_session import PersistentPythonSession, truncate_output

_TRANSFORM_EVAL_DRIVER = textwrap.dedent(
    """\
    import importlib.util, json, sys
    from pathlib import Path

    program_path = Path(sys.argv[1])
    task_path = Path(sys.argv[2])
    task = json.loads(task_path.read_text(encoding="utf-8"))

    spec = importlib.util.spec_from_file_location("candidate_transform", program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "transform", None)):
        raise ValueError("Program must define a callable `transform(source)` function")

    out = {"examples": [], "queries": []}
    for idx, ex in enumerate(task["examples"]):
        try:
            actual = mod.transform([row for row in ex["source"]])
            out["examples"].append({"example": idx, "actual": actual, "error": None})
        except Exception as exc:
            out["examples"].append({"example": idx, "actual": None, "error": f"{type(exc).__name__}: {exc}"})

    for idx, q in enumerate(task["queries"]):
        try:
            actual = mod.transform([row for row in q])
            out["queries"].append({"query": idx, "actual": actual, "error": None})
        except Exception as exc:
            out["queries"].append({"query": idx, "actual": None, "error": f"{type(exc).__name__}: {exc}"})

    print(json.dumps(out, ensure_ascii=False))
    """
)


class WorkspaceManager:
    """Provides Pass 1 tools (`read`, `write`, `edit`, `terminal`, `python`) + auto train-pair checks."""

    def __init__(
        self,
        workspace: str | Path,
        task_ascii: dict[str, Any],
        *,
        tool_timeout_seconds: float = 60.0,
        validation_timeout_seconds: float = 60.0,
        tool_output_chars: int = 1_000,
    ) -> None:
        self.root = Path(workspace).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.task = task_ascii
        self.query_count = len(task_ascii["queries"])
        self.tool_timeout_seconds = tool_timeout_seconds
        self.validation_timeout_seconds = validation_timeout_seconds
        self.tool_output_chars = tool_output_chars

        (self.root / "task.json").write_text(
            json.dumps(task_ascii, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (self.root / "attempt1").mkdir(exist_ok=True)
        (self.root / "attempt2").mkdir(exist_ok=True)
        self.python = PersistentPythonSession(
            self.root,
            bootstrap_globals={"task": task_ascii},
            timeout_seconds=tool_timeout_seconds,
        )
        self._transform_mtimes: dict[int, float] = {}

    @classmethod
    def from_numeric_task(
        cls,
        workspace: str | Path,
        raw_task: dict[str, Any],
        **kwargs: Any,
    ) -> WorkspaceManager:
        """Create a Pass 1 workspace from a standard Kaggle numeric ARC task dict."""
        task_ascii = {
            "examples": [
                {"source": to_ascii(pair["input"]), "target": to_ascii(pair["output"])}
                for pair in raw_task["train"]
            ],
            "queries": [to_ascii(pair["input"]) for pair in raw_task["test"]],
        }
        return cls(workspace, task_ascii, **kwargs)

    def _resolve_safe(self, rel_path: str) -> Path:
        target = (self.root / rel_path).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError(f"Path escapes workspace: {rel_path}")
        return target

    def read_file(self, path: str) -> str:
        target = self._resolve_safe(path)
        if not target.is_file():
            return f"Error: file not found: {path}"
        return truncate_output(target.read_text(encoding="utf-8", errors="replace"), self.tool_output_chars)

    def write_file(self, path: str, content: str) -> str:
        target = self._resolve_safe(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        auto_note = self.evaluate_modified_transforms()
        msg = f"Wrote {len(content)} chars to {path}."
        return truncate_output(f"{msg}\n{auto_note}".strip(), self.tool_output_chars)

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        target = self._resolve_safe(path)
        if not target.is_file():
            return f"Error: file not found: {path}"
        current = target.read_text(encoding="utf-8")
        if old_text not in current:
            return f"Error: target snippet not found in {path}"
        updated = current.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        auto_note = self.evaluate_modified_transforms()
        msg = f"Edited {path}."
        return truncate_output(f"{msg}\n{auto_note}".strip(), self.tool_output_chars)

    def run_terminal(self, command: str) -> str:
        try:
            completed = subprocess.run(
                ["bash", "-lc", command],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=self.tool_timeout_seconds,
            )
            combined = (completed.stdout + ("\n[stderr]\n" + completed.stderr if completed.stderr else "")).strip()
            auto_note = self.evaluate_modified_transforms()
            output = f"[exit {completed.returncode}]\n{combined}\n{auto_note}".strip()
            return truncate_output(output, self.tool_output_chars)
        except subprocess.TimeoutExpired:
            return f"Error: terminal command timed out after {self.tool_timeout_seconds:.0f}s"

    def run_python(self, code: str) -> str:
        result = self.python.execute(code)
        auto_note = self.evaluate_modified_transforms()
        body = result.format_for_model(self.tool_output_chars)
        if auto_note:
            return truncate_output(f"{body}\n{auto_note}", self.tool_output_chars)
        return body

    def evaluate_transform(self, slot: int) -> dict[str, Any]:
        """Run `transform{slot}.py` in a fresh process against all demonstrations & queries."""
        program = self.root / f"transform{slot}.py"
        if not program.is_file():
            raise FileNotFoundError(f"transform{slot}.py not found")
        report_path = self.root / f"test_results{slot}.json"
        out_dir = self.root / f"transform{slot}_outputs"
        out_dir.mkdir(exist_ok=True)

        try:
            proc = subprocess.run(
                [sys.executable, "-c", _TRANSFORM_EVAL_DRIVER, str(program), str(self.root / "task.json")],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=self.validation_timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            report = {"passed": False, "error": f"Timeout after {self.validation_timeout_seconds}s", "examples": [], "queries": []}
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return report

        if proc.returncode != 0:
            report = {"passed": False, "error": proc.stderr.strip() or f"Exit code {proc.returncode}", "examples": [], "queries": []}
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return report

        raw = json.loads(proc.stdout)
        examples_report: list[dict[str, Any]] = []
        all_passed = True

        for item, ex in zip(raw["examples"], self.task["examples"], strict=True):
            expected: AsciiGrid = ex["target"]
            err = item["error"]
            actual_valid: AsciiGrid | None = None
            if err is None:
                try:
                    actual_valid = validate_ascii_rows(item["actual"])
                except ValueError as exc:
                    err = str(exc)
            passed = err is None and actual_valid == expected
            if not passed:
                all_passed = False
            diffs = diff_grids(actual_valid, expected) if actual_valid is not None else None
            if actual_valid is not None:
                (out_dir / f"demo{item['example']}.txt").write_text("\n".join(actual_valid) + "\n", encoding="utf-8")
            examples_report.append(
                {
                    "example": item["example"],
                    "passed": passed,
                    "actual_shape": [len(actual_valid), len(actual_valid[0])] if actual_valid else None,
                    "expected_shape": [len(expected), len(expected[0])],
                    "differences": diffs[:50] if diffs is not None else None,
                    "error": err,
                }
            )

        queries_report: list[dict[str, Any]] = []
        for item in raw["queries"]:
            err = item["error"]
            actual_valid = None
            if err is None:
                try:
                    actual_valid = validate_ascii_rows(item["actual"])
                    (out_dir / f"query{item['query']}.txt").write_text("\n".join(actual_valid) + "\n", encoding="utf-8")
                except ValueError as exc:
                    err = str(exc)
            queries_report.append({"query": item["query"], "error": err})

        report = {"passed": all_passed, "error": None, "examples": examples_report, "queries": queries_report}
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    def evaluate_modified_transforms(self) -> str:
        """Automatically re-evaluate `transform1.py` / `transform2.py` whenever modified."""
        notes: list[str] = []
        for slot in (1, 2):
            program = self.root / f"transform{slot}.py"
            if not program.is_file():
                continue
            mtime = program.stat().st_mtime
            if self._transform_mtimes.get(slot) != mtime:
                self._transform_mtimes[slot] = mtime
                report = self.evaluate_transform(slot)
                passed = sum(1 for e in report["examples"] if e.get("passed"))
                total = len(self.task["examples"])
                notes.append(
                    f"[auto-eval transform{slot}.py] passed={report['passed']} ({passed}/{total} train pairs; details in test_results{slot}.json)"
                )
        return "\n".join(notes)

    @staticmethod
    def _read_candidate_file(path: Path) -> dict[str, Any]:
        """Safely read a regular ASCII prediction file without following symlinks."""
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("Not a regular file")
                raw = stream.read(4097)
            if len(raw) > 4096:
                raise ValueError("File exceeds maximum grid text size")
            rows = raw.decode("ascii").splitlines()
            grid: Grid = to_numeric(rows)
            return {"status": "valid", "grid": grid, "rows": len(grid), "columns": len(grid[0])}
        except FileNotFoundError:
            return {"status": "missing", "grid": None}
        except (OSError, UnicodeError, ValueError) as exc:
            return {"status": "invalid", "grid": None, "error": str(exc)}

    def collect_candidates(self) -> list[dict[str, Any]]:
        """Collect all currently saved valid attempt files across every test query."""
        results: list[dict[str, Any]] = []
        for i in range(self.query_count):
            candidates: dict[str, Any] = {}
            for slot in (1, 2):
                # Support both `attempt{slot}/query{i}.txt` and legacy `query{i}_attempt{slot}.txt`
                primary = self.root / f"attempt{slot}" / f"query{i}.txt"
                legacy = self.root / f"query{i}_attempt{slot}.txt"
                target = primary if primary.exists() else legacy
                candidates[f"attempt_{slot}"] = self._read_candidate_file(target)
            results.append({"test_index": i, "candidates": candidates})
        return results

    def status_summary(self) -> str:
        lines: list[str] = []
        for query in self.collect_candidates():
            idx = query["test_index"]
            for slot in (1, 2):
                entry = query["candidates"][f"attempt_{slot}"]
                detail = f", {entry['rows']}x{entry['columns']}" if entry["status"] == "valid" else ""
                lines.append(f"attempt{slot}/query{idx}.txt: {entry['status']}{detail}")
        return "\n".join(lines)

    def close(self) -> None:
        self.python.close()
