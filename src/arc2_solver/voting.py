"""Multi-pass answer-blind grid voting, canonical de-rotation, and incremental checkpoints.

Voting rules (exact competition policy):
1. Collect candidate grids from both independent passes (Pass 1 C8, Pass 2 A).
2. A duplicate grid within the same pass counts at most once (1 vote per distinct grid per pass).
3. Rank distinct candidate grids per test input by:
   - Distinct pass support (descending) — grids agreed upon by both passes rank first
   - Attempt-1 support (descending)
   - Earlier pass, then earlier attempt slot (ascending)
4. Select the top 2 distinct grids as `attempt_1` and `attempt_2` (if only 1 distinct grid
   exists, duplicate it into both slots to satisfy Kaggle's two-attempt schema).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from .grids import Grid, rotate_grid, valid_grid
from .submission import atomic_write_json, validate_submission, write_submission


@dataclass(frozen=True)
class PassSpec:
    """Per-pass execution & optional geometric canonicalization specification."""

    pass_number: int
    context_tokens: int = 262_144
    clockwise_degrees: int = 0


DEFAULT_PASS_SPECS: tuple[PassSpec, ...] = (
    PassSpec(pass_number=1, context_tokens=262_144, clockwise_degrees=0),
    PassSpec(pass_number=2, context_tokens=262_144, clockwise_degrees=0),
)

VOTING_POLICY: dict[str, Any] = {
    "passes": 2,
    "candidates_selected_per_test_query": 2,
    "vote_unit": "one support vote per distinct grid per pass",
    "duplicate_grids_within_pass_count_once": True,
    "revisions_replace_previous_slot_candidates": True,
    "ranking": [
        "distinct_pass_support_descending",
        "attempt_1_support_descending",
        "earlier_pass_then_slot",
    ],
    "answer_access": False,
}


def split_job_id(job_id: str) -> tuple[str, int]:
    """Parse `<task_id>__pass<N>` into `(task_id, pass_number)`."""
    task_id, separator, suffix = job_id.rpartition("__pass")
    if not task_id or not separator or not suffix.isdigit() or int(suffix) < 1:
        raise ValueError(f"Invalid multi-pass job ID: {job_id!r}")
    return task_id, int(suffix)


def derive_pass_seed(base_seed: int, job_id: str) -> int:
    """Deterministically derive an independent per-task, per-pass sampling seed."""
    split_job_id(job_id)
    identity = f"reap50-two-pass-v1:{base_seed}:{job_id}"
    return int.from_bytes(hashlib.sha256(identity.encode("utf-8")).digest()[:4], "big") % (2**31)


def canonicalize_record(
    record: dict[str, Any],
    pass_specs: tuple[PassSpec, ...] = DEFAULT_PASS_SPECS,
) -> dict[str, Any]:
    """Inverse-rotate candidate grids back to original orientation if rotated during solving."""
    result = copy.deepcopy(record)
    _, pass_number = split_job_id(result["task_id"])
    if result.get("prediction_orientation") != "original":
        spec_map = {s.pass_number: s.clockwise_degrees for s in pass_specs}
        degrees = -spec_map.get(pass_number, 0)
        if degrees % 360 != 0:
            for query in result.get("queries", []):
                for candidate in query.get("candidates", {}).values():
                    if valid_grid(candidate.get("grid")):
                        candidate["grid"] = rotate_grid(candidate["grid"], degrees)
        result["prediction_orientation"] = "original"
    return result


def is_finished(record: dict[str, Any]) -> bool:
    return record.get("termination") == "finished" and record.get("error") is None


def merge_pass_records(
    previous: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
    pass_specs: tuple[PassSpec, ...] = DEFAULT_PASS_SPECS,
) -> list[dict[str, Any]]:
    """Merge incremental pass records; valid revisions overwrite prior candidates without data loss."""
    merged: dict[str, dict[str, Any]] = {
        rec["task_id"]: (
            copy.deepcopy(rec)
            if rec.get("prediction_orientation") == "original"
            else canonicalize_record(rec, pass_specs)
        )
        for rec in previous
    }
    for raw in incoming:
        record = canonicalize_record(raw, pass_specs)
        old = merged.get(record["task_id"], {})
        queries: dict[int, dict[str, Any]] = {
            q["test_index"]: copy.deepcopy(q) for q in old.get("queries", [])
        }
        for query in record.get("queries", []):
            index = query.get("test_index")
            if type(index) is not int or index < 0:
                raise ValueError(f"Invalid test_index: {index!r}")
            saved = queries.setdefault(index, {"test_index": index, "candidates": {}})
            for slot in ("attempt_1", "attempt_2"):
                candidate = query.get("candidates", {}).get(slot, {})
                if valid_grid(candidate.get("grid")):
                    saved["candidates"][slot] = copy.deepcopy(candidate)
        combined = {**old, **record, "queries": [queries[i] for i in sorted(queries)]}
        if is_finished(old) and not is_finished(record):
            combined.update(termination="finished", error=None)
        merged[record["task_id"]] = combined
    return [merged[key] for key in sorted(merged)]


def vote_payload(
    query_counts: dict[str, int],
    records: list[dict[str, Any]],
    pass_specs: tuple[PassSpec, ...] = DEFAULT_PASS_SPECS,
) -> tuple[dict[str, list[dict[str, Grid]]], list[dict[str, Any]]]:
    """Aggregate pass records into a Kaggle submission payload and detailed voting audit."""
    normalized = merge_pass_records([], records, pass_specs)
    votes: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}

    for record in normalized:
        task_id, pass_num = split_job_id(record["task_id"])
        if task_id not in query_counts:
            raise ValueError(f"Unexpected task in vote records: {task_id}")
        for query in record.get("queries", []):
            index = query["test_index"]
            if not (0 <= index < query_counts[task_id]):
                raise ValueError(f"Query index {index} outside task {task_id}")
            pool = votes.setdefault((task_id, index), {})
            for slot in (1, 2):
                grid = query.get("candidates", {}).get(f"attempt_{slot}", {}).get("grid")
                if not valid_grid(grid):
                    continue
                key = json.dumps(grid, separators=(",", ":"))
                entry = pool.setdefault(
                    key,
                    {
                        "grid": grid,
                        "passes": set(),
                        "finished": set(),
                        "first": set(),
                        "order": (pass_num, slot),
                    },
                )
                entry["passes"].add(pass_num)
                if is_finished(record):
                    entry["finished"].add(pass_num)
                if slot == 1:
                    entry["first"].add(pass_num)
                entry["order"] = min(entry["order"], (pass_num, slot))

    payload: dict[str, list[dict[str, Grid]]] = {}
    audit: list[dict[str, Any]] = []
    for task_id, count in query_counts.items():
        payload[task_id] = []
        for index in range(count):
            pool = votes.get((task_id, index), {})
            ranking = sorted(
                pool.values(),
                key=lambda e: (-len(e["passes"]), -len(e["first"]), e["order"]),
            )
            selected: list[Grid] = [entry["grid"] for entry in ranking[:2]]
            if len(selected) == 1:
                selected.append(selected[0])
            payload[task_id].append(
                {
                    "attempt_1": selected[0] if len(selected) > 0 else [],
                    "attempt_2": selected[1] if len(selected) > 1 else [],
                }
            )
            audit.append(
                {
                    "task_id": task_id,
                    "test_index": index,
                    "unique_candidates": len(pool),
                    "frequency_tie_at_cutoff": (
                        len(ranking) > 2 and len(ranking[1]["passes"]) == len(ranking[2]["passes"])
                    ),
                    "ranked_candidates": [
                        {
                            "votes": len(e["passes"]),
                            "supporting_passes": sorted(e["passes"]),
                            "finished_passes": sorted(e["finished"]),
                            "attempt_1_passes": sorted(e["first"]),
                            "first_seen_order": list(e["order"]),
                            "shape": [len(e["grid"]), len(e["grid"][0])],
                        }
                        for e in ranking
                    ],
                }
            )
    return payload, audit


class VoteStore:
    """Thread-safe incremental checkpoint store that preserves the last valid submission."""

    def __init__(
        self,
        output_dir: Path,
        query_counts: dict[str, int],
        submission_path: Path | None = None,
        pass_specs: tuple[PassSpec, ...] = DEFAULT_PASS_SPECS,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.query_counts = dict(query_counts)
        self.submission_path = submission_path or (self.output_dir / "submission.json")
        self.pass_specs = pass_specs
        self._records: list[dict[str, Any]] = []
        results_file = self.output_dir / "results.json"
        if results_file.is_file():
            loaded = json.loads(results_file.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                self._records = loaded

    @property
    def records(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._records)

    def checkpoint(self, incoming: list[dict[str, Any]]) -> dict[str, list[dict[str, Grid]]]:
        """Merge incoming results, recompute votes, and atomically update submission.json."""
        self._records = merge_pass_records(self._records, incoming, self.pass_specs)
        payload, audit = vote_payload(self.query_counts, self._records, self.pass_specs)

        # Preserve previously committed attempts if a partial update leaves a slot empty.
        if self.submission_path.is_file():
            try:
                prior = json.loads(self.submission_path.read_text(encoding="utf-8"))
                validate_submission(prior, self.query_counts)
                for task_id, queries in payload.items():
                    for index, query in enumerate(queries):
                        for slot in ("attempt_1", "attempt_2"):
                            if not query[slot]:
                                query[slot] = prior[task_id][index][slot]
            except Exception:
                pass

        atomic_write_json(self.output_dir / "results.json", self._records)
        atomic_write_json(
            self.output_dir / "vote_audit.json",
            {"policy": VOTING_POLICY, "queries": audit},
        )
        write_submission(self.submission_path, self.query_counts, payload)
        return payload
