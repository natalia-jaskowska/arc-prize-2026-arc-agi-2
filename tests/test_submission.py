"""Tests for atomic submission writes, schema validation, scoring, and SubmissionGuard."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from arc2_solver.submission import (
    SubmissionGuard,
    compute_coverage,
    score_submission,
    validate_submission,
)


class TestSubmission(unittest.TestCase):
    def test_submission_guard_bootstraps_and_preserves_on_rerun_error(self) -> None:
        challenges = {
            "t1": {"train": [], "test": [{"input": [[0]]}, {"input": [[1]]}]},
            "t2": {"train": [], "test": [{"input": [[2]]}]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            guard = SubmissionGuard(tmp, competition_rerun=True)
            counts = guard.initialize(challenges)
            self.assertEqual(counts, {"t1": 2, "t2": 1})
            self.assertTrue(guard.submission_path.is_file())

            def _boom() -> None:
                raise RuntimeError("simulated runtime outage")

            # Competition reruns swallow errors and preserve the last valid submission.json
            guard.run(_boom)
            self.assertTrue((Path(tmp) / "submission_execution_error.json").is_file())
            saved = json.loads(guard.submission_path.read_text(encoding="utf-8"))
            validate_submission(saved, counts)

    def test_submission_guard_raises_in_local_mode(self) -> None:
        challenges = {"t1": {"train": [], "test": [{"input": [[0]]}]}}
        with tempfile.TemporaryDirectory() as tmp:
            guard = SubmissionGuard(tmp, competition_rerun=False)
            guard.initialize(challenges)
            with self.assertRaises(ValueError):
                guard.run(lambda: (_ for _ in ()).throw(ValueError("local failure")))

    def test_coverage_and_scoring(self) -> None:
        counts = {"t1": 2, "t2": 1}
        payload = {
            "t1": [
                {"attempt_1": [[1]], "attempt_2": [[2]]},
                {"attempt_1": [[3]], "attempt_2": [[3]]},
            ],
            "t2": [{"attempt_1": [[9]], "attempt_2": [[9]]}],
        }
        validate_submission(payload, counts)
        cov = compute_coverage(counts, payload)
        self.assertEqual(cov["fully_answered_tasks"], 2)
        self.assertEqual(cov["dual_distinct_inputs"], 1)

        solutions = {"t1": [[[2]], [[4]]], "t2": [[[9]]]}
        scored = score_submission(payload, solutions)
        # t1 = 0.5 (attempt_2 hit on query 0), t2 = 1.0 -> mean = 0.75 (75.0%)
        self.assertAlmostEqual(scored["score"], 0.75)
        self.assertEqual(scored["score_percent"], 75.0)
        self.assertEqual(scored["exact_solved_tasks"], 1)


if __name__ == "__main__":
    unittest.main()
