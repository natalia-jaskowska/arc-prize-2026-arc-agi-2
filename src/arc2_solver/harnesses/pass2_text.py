"""Pass 2 (A) coding-agent harness: text prompt (<=4 train pairs), persistent Python tool only.

Key competition design choices (independent of Pass 1):
- Prompt shows up to 4 training pairs in compact digit text; remaining train pairs and all
  test inputs are accessed via Python arrays (`train_in`, `train_out`, `test_in`).
- Effort: `medium`, T=0.7, top_p=1.0, top_k off, uncapped thinking per turn, 64-turn limit,
  262,144 context window, no token-budget countdown shown.
- Single persistent Python tool (30 s per call, 32,000-char output cap).
- Predictions saved via `test_out[i] = grid` (1 candidate per test input), persisted after
  every tool turn so partial progress is never lost at the wall-clock limit.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any
from collections.abc import Callable

from ..config import Pass2Config
from ..grids import Grid, to_digit_lines, valid_grid
from ..sandbox.python_session import PersistentPythonSession
from ..voting import derive_pass_seed
from .base import ARCTask, ChatClient

PASS2_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": (
                "Execute Python code in a persistent session where `train_in`, `train_out`, "
                "`test_in`, and `test_out` (list initialized to None) are preloaded. Assign "
                "`test_out[i] = grid` (2D list of ints 0..9) to submit predictions."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    }
]

DEFAULT_PASS2_PREAMBLE = (
    "Solve this ARC task by inferring one transformation that explains every training pair "
    "and applying it to every test input. Use the Python tool to investigate and submit predictions.\n\n"
    "All training pairs and test inputs are available in Python as `train_in`, `train_out`, and "
    "`test_in` (all zero-based). Submit by assigning `test_out[i] = prediction`, a 2D integer grid "
    "with colors 0..9 and 1..30 rows/columns. Save provisional predictions early and replace them "
    "as you refine your rule. Before finishing, verify `[i for i, g in enumerate(test_out) if g is None]` "
    "is empty. The input grids below use one digit per cell and one line per row."
)


def build_pass2_user_prompt(task: ARCTask, config: Pass2Config, preamble: str | None = None) -> str:
    sections: list[str] = [preamble or DEFAULT_PASS2_PREAMBLE]
    shown = min(len(task.train), config.prompt_train_pairs)
    sections.append(
        f"Task `{task.task_id}`: {len(task.train)} training pairs ({shown} shown below), "
        f"{len(task.test_inputs)} test inputs (available in `test_in`)."
    )
    for idx in range(shown):
        pair = task.train[idx]
        sections.append(
            f"### Train {idx} Input\n{to_digit_lines(pair['input'])}\n\n"
            f"### Train {idx} Output\n{to_digit_lines(pair['output'])}"
        )
    return "\n\n".join(sections)


async def solve_pass2_text(
    task: ARCTask,
    client: ChatClient,
    workspace_dir: str | Path,
    config: Pass2Config | None = None,
    *,
    preamble: str | None = None,
    on_checkpoint: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run Pass 2 (A) coding-agent loop on `task` and return a standardized pass record."""
    config = config or Pass2Config()
    job_id = f"{task.task_id}__pass2"
    seed = derive_pass_seed(config.seed, job_id)
    run_dir = Path(workspace_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_in = [pair["input"] for pair in task.train]
    train_out = [pair["output"] for pair in task.train]
    test_in = list(task.test_inputs)
    saved_predictions: list[Grid | None] = [None] * len(test_in)

    session = PersistentPythonSession(
        run_dir / "workspace",
        bootstrap_globals={
            "train_in": train_in,
            "train_out": train_out,
            "test_in": test_in,
            "test_out": [None] * len(test_in),
        },
        timeout_seconds=config.tool_timeout_seconds,
    )
    started = time.monotonic()
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": build_pass2_user_prompt(task, config, preamble=preamble)},
    ]

    termination = "finished"
    error: str | None = None
    total_completion = 0
    turns = 0

    def _snapshot(status: str) -> dict[str, Any]:
        queries: list[dict[str, Any]] = []
        for idx, grid in enumerate(saved_predictions):
            candidates: dict[str, Any] = {}
            if grid is not None:
                candidates["attempt_1"] = {"status": "valid", "grid": grid}
            queries.append({"test_index": idx, "candidates": candidates})
        return {
            "task_id": job_id,
            "harness": "A",
            "prediction_orientation": "original",
            "termination": status,
            "error": error,
            "turns": turns,
            "generated_tokens": total_completion,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "queries": queries,
        }

    try:
        while turns < config.max_turns:
            response = await client.complete(
                messages,
                tools=PASS2_TOOLS,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                seed=seed,
                reasoning_effort=config.reasoning_effort,
                max_tokens=None,
                thinking_token_budget=config.thinking_token_budget,
            )
            total_completion += response.completion_tokens

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": response.content}
            if response.reasoning is not None:
                assistant_msg["reasoning_content"] = response.reasoning
            if response.tool_calls:
                assistant_msg["tool_calls"] = [
                    {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments}}
                    for tc in response.tool_calls
                ]
            messages.append(assistant_msg)
            turns += 1

            if response.finish_reason == "length":
                termination = "context_limit"
                break
            if not response.tool_calls:
                termination = "finished"
                break

            for call in response.tool_calls:
                code = call.arguments.get("code")
                if call.name != "python" or not isinstance(code, str):
                    tool_out = "Tool call rejected: only `python(code=...)` is available."
                else:
                    result = session.execute(code)
                    if result.exported_test_out is not None:
                        for i, cand in enumerate(result.exported_test_out[: len(saved_predictions)]):
                            if valid_grid(cand):
                                saved_predictions[i] = cand
                    tool_out = result.format_for_model(config.tool_output_chars)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": tool_out})

            if on_checkpoint is not None:
                on_checkpoint(_snapshot("in_progress"))
        else:
            termination = "turn_limit"
    except Exception as exc:
        termination = "error"
        error = f"{type(exc).__name__}: {exc}"
    finally:
        session.close()

    final_record = _snapshot(termination)
    if on_checkpoint is not None:
        on_checkpoint(final_record)
    return final_record
