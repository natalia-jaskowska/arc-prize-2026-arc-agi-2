"""End-to-end test exercising Pass 1 (C8) + Pass 2 (A) -> Voting -> Validated submission.json."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
from typing import Any
import unittest

from arc2_solver.harnesses.base import ARCTask, ChatResponse, ToolCall
from arc2_solver.harnesses.pass1_vision import solve_pass1_vision
from arc2_solver.harnesses.pass2_text import solve_pass2_text
from arc2_solver.submission import score_submission, validate_submission
from arc2_solver.voting import VoteStore


class _MockDualPassClient:
    """Deterministic mock LLM returning tool calls for Pass 1 (C8) and Pass 2 (A)."""

    def __init__(self, script: list[ChatResponse]) -> None:
        self._script = list(script)
        self.calls = 0

    async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> ChatResponse:
        resp = self._script[self.calls]
        self.calls += 1
        return resp


class TestHarnessesEndToEnd(unittest.TestCase):
    def test_pass1_and_pass2_consensus_produces_exact_scored_submission(self) -> None:
        task = ARCTask(
            task_id="demo001",
            train=[
                {"input": [[0, 1], [1, 0]], "output": [[1, 0], [0, 1]]},
            ],
            test_inputs=[[[0, 0], [1, 0]]],
        )
        expected = [[1, 1], [0, 1]]

        # Pass 1 (C8): writes transform1.py, saves attempt1 & attempt2, then finishes
        p1_client = _MockDualPassClient(
            [
                ChatResponse(
                    content="",
                    reasoning="Invert black/blue colors via transform1.py.",
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="write",
                            arguments={
                                "path": "transform1.py",
                                "content": (
                                    "def transform(source):\n"
                                    "    m = {'B': 'b', 'b': 'B'}\n"
                                    "    return [''.join(m[c] for c in r) for r in source]\n"
                                ),
                            },
                        )
                    ],
                    prompt_tokens=200,
                    completion_tokens=40,
                ),
                ChatResponse(
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="c2",
                            name="python",
                            arguments={
                                "code": (
                                    "Path('attempt1/query0.txt').write_text("
                                    "Path('transform1_outputs/query0.txt').read_text())\n"
                                    "Path('attempt2/query0.txt').write_text('BB\\nBB\\n')\n"
                                )
                            },
                        )
                    ],
                    prompt_tokens=300,
                    completion_tokens=30,
                ),
                ChatResponse(content="Predictions saved and verified.", prompt_tokens=350, completion_tokens=10),
            ]
        )

        # Pass 2 (A): computes exact rule in Python and writes test_out[0]
        p2_client = _MockDualPassClient(
            [
                ChatResponse(
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="a1",
                            name="python",
                            arguments={
                                "code": (
                                    "solve = lambda g: [[1 - c for c in row] for row in g]\n"
                                    "assert solve(train_in[0]) == train_out[0]\n"
                                    "test_out[0] = solve(test_in[0])\n"
                                    "print('missing:', [i for i, g in enumerate(test_out) if g is None])\n"
                                )
                            },
                        )
                    ],
                    prompt_tokens=150,
                    completion_tokens=35,
                ),
                ChatResponse(content="Done.", prompt_tokens=200, completion_tokens=5),
            ]
        )

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                store = VoteStore(out, {"demo001": 1})
                r1 = await solve_pass1_vision(
                    task, p1_client, out / "p1", on_checkpoint=lambda rec: store.checkpoint([rec])
                )
                r2 = await solve_pass2_text(
                    task, p2_client, out / "p2", on_checkpoint=lambda rec: store.checkpoint([rec])
                )
                self.assertEqual(r1["termination"], "finished")
                self.assertEqual(r2["termination"], "finished")

                sub = json.loads((out / "submission.json").read_text(encoding="utf-8"))
                validate_submission(sub, {"demo001": 1})
                self.assertEqual(sub["demo001"][0]["attempt_1"], expected)
                scored = score_submission(sub, {"demo001": [expected]})
                self.assertEqual(scored["score_percent"], 100.0)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
