"""Atomic JSON persistence, strict ARC-AGI-2 submission validation, and SubmissionGuard."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
import traceback
from typing import Any
from collections.abc import Callable

from .grids import Grid, valid_grid


def atomic_write_json(path: str | Path, value: Any, *, indent: int | None = None) -> None:
    """Atomically write JSON with flush + fsync before rename to prevent torn files."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=indent)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(target)


def validate_submission(payload: Any, query_counts: dict[str, int]) -> None:
    """Raise ValueError unless `payload` conforms strictly to Kaggle ARC-AGI-2 schema."""
    if not isinstance(payload, dict) or set(payload) != set(query_counts):
        raise ValueError("Submission task IDs differ from selected challenges")

    for task_id, expected_count in query_counts.items():
        queries = payload[task_id]
        if not isinstance(queries, list) or len(queries) != expected_count:
            raise ValueError(f"Task {task_id}: expected {expected_count} queries, got {len(queries) if isinstance(queries, list) else type(queries)}")
        for query in queries:
            if not isinstance(query, dict) or set(query) != {"attempt_1", "attempt_2"}:
                raise ValueError(f"Task {task_id}: each query must have exactly attempt_1 and attempt_2")
            for slot_name, grid in query.items():
                if grid == []:
                    continue  # Empty list denotes an unanswered slot.
                if not valid_grid(grid):
                    raise ValueError(f"Task {task_id} ({slot_name}): invalid ARC grid")


def write_submission(path: str | Path, query_counts: dict[str, int], payload: dict[str, Any]) -> None:
    """Validate `payload` and atomically write it to `path`."""
    validate_submission(payload, query_counts)
    atomic_write_json(path, payload)


def compute_coverage(
    query_counts: dict[str, int],
    payload: dict[str, list[dict[str, Grid]]],
) -> dict[str, Any]:
    """Summarize answer coverage (distinct from correctness) across all tasks & test inputs."""
    total_tasks = len(query_counts)
    total_inputs = sum(query_counts.values())
    answered_inputs = 0
    fully_answered_tasks = 0
    dual_distinct_inputs = 0

    for task_id, count in query_counts.items():
        queries = payload.get(task_id, [])
        task_answered = 0
        for q in queries:
            a1, a2 = q.get("attempt_1", []), q.get("attempt_2", [])
            if valid_grid(a1) or valid_grid(a2):
                task_answered += 1
            if valid_grid(a1) and valid_grid(a2) and a1 != a2:
                dual_distinct_inputs += 1
        answered_inputs += task_answered
        if task_answered == count:
            fully_answered_tasks += 1

    return {
        "tasks": total_tasks,
        "fully_answered_tasks": fully_answered_tasks,
        "test_inputs": total_inputs,
        "answered_test_inputs": answered_inputs,
        "unanswered_test_inputs": total_inputs - answered_inputs,
        "dual_distinct_inputs": dual_distinct_inputs,
        "coverage_ratio": answered_inputs / total_inputs if total_inputs else 1.0,
    }


def score_submission(
    payload: dict[str, list[dict[str, Grid]]],
    solutions: dict[str, list[Grid]],
) -> dict[str, Any]:
    """Compute official ARC pass@2 score (mean over tasks of mean per-query pass@2)."""
    task_scores: dict[str, float] = {}
    for task_id, expected_list in solutions.items():
        preds = payload.get(task_id, [])
        if len(preds) != len(expected_list):
            task_scores[task_id] = 0.0
            continue
        hits = sum(
            1
            for pred, expected in zip(preds, expected_list, strict=True)
            if pred.get("attempt_1") == expected or pred.get("attempt_2") == expected
        )
        task_scores[task_id] = hits / len(expected_list) if expected_list else 0.0
    total = len(task_scores)
    mean_score = sum(task_scores.values()) / total if total else 0.0
    return {
        "tasks": total,
        "score": mean_score,
        "score_percent": round(mean_score * 100.0, 2),
        "exact_solved_tasks": sum(1 for v in task_scores.values() if v == 1.0),
        "per_task": task_scores,
    }


class SubmissionGuard:
    """Bootstraps a schema-valid submission.json before startup and preserves it on failure."""

    def __init__(self, working_dir: str | Path, *, competition_rerun: bool | None = None) -> None:
        self.working_dir = Path(working_dir)
        self.submission_path = self.working_dir / "submission.json"
        if competition_rerun is None:
            flag = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower()
            competition_rerun = flag not in ("", "0", "false")
        self.is_competition_rerun = competition_rerun
        self.query_counts: dict[str, int] = {}

    def initialize(self, challenges: dict[str, Any]) -> dict[str, int]:
        """Write an empty schema-valid submission.json before GPU/model initialization."""
        self.query_counts = {task_id: len(task["test"]) for task_id, task in challenges.items()}
        empty_payload = {
            task_id: [{"attempt_1": [], "attempt_2": []} for _ in range(count)]
            for task_id, count in self.query_counts.items()
        }
        write_submission(self.submission_path, self.query_counts, empty_payload)
        atomic_write_json(
            self.working_dir / "submission_bootstrap.json",
            {
                "status": "initialized",
                "competition_rerun": self.is_competition_rerun,
                "tasks": len(self.query_counts),
                "queries": sum(self.query_counts.values()),
                "created_at": time.time(),
            },
            indent=2,
        )
        return self.query_counts

    def run(self, callback: Callable[[], Any]) -> Any:
        """Execute `callback`; during competition reruns, log errors and keep last valid submission."""
        try:
            return callback()
        except Exception as error:
            atomic_write_json(
                self.working_dir / "submission_execution_error.json",
                {
                    "type": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                    "time": time.time(),
                },
                indent=2,
            )
            if not self.is_competition_rerun:
                raise
            return None
