"""Tests for multi-pass answer-blind voting, canonical de-rotation, and incremental VoteStore."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from arc2_solver.grids import rotate_grid
from arc2_solver.voting import (
    PassSpec,
    VoteStore,
    canonicalize_record,
    derive_pass_seed,
    merge_pass_records,
    split_job_id,
    vote_payload,
)


class TestVoting(unittest.TestCase):
    def test_consensus_grid_beats_single_pass_attempt1(self) -> None:
        counts = {"taskA": 1}
        grid_p1_a1 = [[1, 1], [1, 1]]
        grid_consensus = [[2, 2], [2, 2]]
        records = [
            {
                "task_id": "taskA__pass1",
                "prediction_orientation": "original",
                "termination": "finished",
                "error": None,
                "queries": [
                    {
                        "test_index": 0,
                        "candidates": {
                            "attempt_1": {"grid": grid_p1_a1},
                            "attempt_2": {"grid": grid_consensus},
                        },
                    }
                ],
            },
            {
                "task_id": "taskA__pass2",
                "prediction_orientation": "original",
                "termination": "finished",
                "error": None,
                "queries": [
                    {
                        "test_index": 0,
                        "candidates": {
                            "attempt_1": {"grid": grid_consensus},
                        },
                    }
                ],
            },
        ]
        payload, audit = vote_payload(counts, records)
        self.assertEqual(payload["taskA"][0]["attempt_1"], grid_consensus)
        self.assertEqual(payload["taskA"][0]["attempt_2"], grid_p1_a1)
        self.assertEqual(audit[0]["unique_candidates"], 2)
        self.assertEqual(audit[0]["ranked_candidates"][0]["votes"], 2)

    def test_duplicate_grid_within_same_pass_counts_once(self) -> None:
        counts = {"taskB": 1}
        g1 = [[1]]
        g2 = [[2]]
        records = [
            {
                "task_id": "taskB__pass1",
                "prediction_orientation": "original",
                "termination": "finished",
                "error": None,
                "queries": [
                    {
                        "test_index": 0,
                        "candidates": {
                            "attempt_1": {"grid": g1},
                            "attempt_2": {"grid": g1},
                        },
                    }
                ],
            },
            {
                "task_id": "taskB__pass2",
                "prediction_orientation": "original",
                "termination": "finished",
                "error": None,
                "queries": [
                    {
                        "test_index": 0,
                        "candidates": {
                            "attempt_1": {"grid": g2},
                        },
                    }
                ],
            },
        ]
        payload, audit = vote_payload(counts, records)
        # Both have 1 pass vote and 1 attempt_1 vote; pass1 breaks tie before pass2.
        self.assertEqual(payload["taskB"][0]["attempt_1"], g1)
        self.assertEqual(payload["taskB"][0]["attempt_2"], g2)
        self.assertEqual(audit[0]["ranked_candidates"][0]["votes"], 1)
        self.assertEqual(audit[0]["ranked_candidates"][1]["votes"], 1)

    def test_single_candidate_duplicated_into_both_attempts(self) -> None:
        counts = {"taskC": 1}
        only_grid = [[7, 8]]
        records = [
            {
                "task_id": "taskC__pass1",
                "prediction_orientation": "original",
                "termination": "in_progress",
                "error": None,
                "queries": [{"test_index": 0, "candidates": {"attempt_1": {"grid": only_grid}}}],
            }
        ]
        payload, _ = vote_payload(counts, records)
        self.assertEqual(payload["taskC"][0]["attempt_1"], only_grid)
        self.assertEqual(payload["taskC"][0]["attempt_2"], only_grid)

    def test_canonical_derotation(self) -> None:
        orig = [[1, 2, 3], [4, 5, 6]]
        specs = (PassSpec(1, 262144, 0), PassSpec(2, 262144, 90))
        rec = {
            "task_id": "taskR__pass2",
            "prediction_orientation": "rotated",
            "queries": [{"test_index": 0, "candidates": {"attempt_1": {"grid": rotate_grid(orig, 90)}}}],
        }
        canon = canonicalize_record(rec, specs)
        self.assertEqual(canon["prediction_orientation"], "original")
        self.assertEqual(canon["queries"][0]["candidates"]["attempt_1"]["grid"], orig)

    def test_vote_store_incremental_persistence_preserves_prior_answers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            store = VoteStore(out, {"t1": 1, "t2": 1})
            store.checkpoint(
                [
                    {
                        "task_id": "t1__pass1",
                        "prediction_orientation": "original",
                        "termination": "finished",
                        "error": None,
                        "queries": [{"test_index": 0, "candidates": {"attempt_1": {"grid": [[3]]}}}],
                    }
                ]
            )
            store.checkpoint(
                [
                    {
                        "task_id": "t2__pass1",
                        "prediction_orientation": "original",
                        "termination": "finished",
                        "error": None,
                        "queries": [{"test_index": 0, "candidates": {"attempt_1": {"grid": [[9]]}}}],
                    }
                ]
            )
            sub = json.loads((out / "submission.json").read_text(encoding="utf-8"))
            self.assertEqual(sub["t1"][0]["attempt_1"], [[3]])
            self.assertEqual(sub["t2"][0]["attempt_1"], [[9]])

    def test_split_and_seed_helpers(self) -> None:
        self.assertEqual(split_job_id("abc123__pass2"), ("abc123", 2))
        s1 = derive_pass_seed(314, "abc123__pass1")
        s2 = derive_pass_seed(314, "abc123__pass2")
        self.assertNotEqual(s1, s2)
        self.assertEqual(s1, derive_pass_seed(314, "abc123__pass1"))
        merged = merge_pass_records([], [])
        self.assertEqual(merged, [])


if __name__ == "__main__":
    unittest.main()
