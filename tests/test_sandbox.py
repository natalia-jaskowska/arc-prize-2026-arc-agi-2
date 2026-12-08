"""Tests for the persistent Python sandbox and Pass 1 multi-tool workspace."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from arc2_solver.sandbox.python_session import PersistentPythonSession
from arc2_solver.sandbox.workspace import WorkspaceManager


class TestSandboxAndWorkspace(unittest.TestCase):
    def test_persistent_python_state_and_test_out_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with PersistentPythonSession(
                tmp,
                bootstrap_globals={"test_out": [None]},
                timeout_seconds=5.0,
            ) as session:
                r1 = session.execute("x = 41")
                self.assertTrue(r1.ok)
                r2 = session.execute("x += 1\nprint(x)\ntest_out[0] = [[1, 2], [3, 4]]")
                self.assertTrue(r2.ok)
                self.assertEqual(r2.stdout.strip(), "42")
                self.assertEqual(r2.exported_test_out, [[[1, 2], [3, 4]]])

    def test_persistent_python_timeout_restarts_worker_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with PersistentPythonSession(tmp, timeout_seconds=0.4) as session:
                r_timeout = session.execute("import time; time.sleep(2.0)")
                self.assertTrue(r_timeout.timed_out)
                self.assertFalse(r_timeout.ok)
                # Worker is healthy again immediately after restart
                r_after = session.execute("print('recovered')")
                self.assertTrue(r_after.ok)
                self.assertEqual(r_after.stdout.strip(), "recovered")

    def test_workspace_auto_evaluates_transform_programs(self) -> None:
        raw_task = {
            "train": [
                {"input": [[0, 1], [1, 0]], "output": [[1, 0], [0, 1]]},
                {"input": [[1, 1], [0, 0]], "output": [[0, 0], [1, 1]]},
            ],
            "test": [{"input": [[0, 0], [1, 0]]}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            ws = WorkspaceManager.from_numeric_task(tmp, raw_task)
            try:
                code = (
                    "def transform(source):\n"
                    "    swap = {'B': 'b', 'b': 'B'}\n"
                    "    return [''.join(swap[c] for c in row) for row in source]\n"
                )
                msg = ws.write_file("transform1.py", code)
                self.assertIn("passed=True", msg)
                report = json.loads((Path(tmp) / "test_results1.json").read_text(encoding="utf-8"))
                self.assertTrue(report["passed"])
                self.assertEqual(
                    (Path(tmp) / "transform1_outputs/query0.txt").read_text(encoding="utf-8").strip(),
                    "bb\nBb",
                )
                # Copy output to attempt1/query0.txt and verify collection
                ws.write_file("attempt1/query0.txt", "bb\nBb\n")
                collected = ws.collect_candidates()
                self.assertEqual(collected[0]["candidates"]["attempt_1"]["grid"], [[1, 1], [0, 1]])
            finally:
                ws.close()


if __name__ == "__main__":
    unittest.main()
