"""Pass 1 (C8) coding-agent harness: PNG-only observations, multi-tool workspace, auto train checks.

Key competition design choices:
- Train pairs and test inputs are shown in the prompt as fixed 65,536px PNG images (~64 visual
  tokens each) rather than text grids; full grids remain in `task.json` for Python inspection.
- Effort: `xhigh`, T=1.0, top_p=0.95, top_k=20, thinking cap 8,192 tokens/turn, 262,144 total context.
- Tools: persistent `python` (60 s), `read`, `write`, `edit`, `terminal`, with 1,000-char output cap.
- Automatic evaluation of `transform1.py` / `transform2.py` on all train pairs after edits.
- Up to 2 candidate predictions per test input, persisted incrementally on every tool call.
"""

from __future__ import annotations

import base64
from pathlib import Path
import time
from typing import Any
from collections.abc import Callable

from ..config import Pass1Config
from ..grids import LEGEND
from ..images import render_grid_png
from ..sandbox.workspace import WorkspaceManager
from ..voting import derive_pass_seed
from .base import ARCTask, ChatClient

PASS1_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Execute Python code in a persistent session with `task`, `np`, `json`, and `Path` preloaded.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file inside the task workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a workspace file (triggers auto-evaluation for transform1.py / transform2.py).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace a snippet in an existing workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "Run a shell command in the workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


def build_pass1_system_prompt(config: Pass1Config) -> str:
    return (
        "Solve this ARC-AGI-2 task. Each demonstration pairs a source grid with a target grid "
        "produced by the same underlying transformation, often expressible as code. Infer that "
        "transformation and construct the exact output for EVERY query.\n\n"
        f"Grids are loaded in `task.json` and preloaded as `task` in Python. Colors: {LEGEND}.\n"
        f"Tools: `python`, `read`, `write`, `edit`, `terminal` ({config.tool_timeout_seconds}s timeout, "
        f"{config.tool_output_chars}-char output limit). Call one tool per response.\n\n"
        "Write up to TWO candidate ASCII predictions per query to `attempt1/query{i}.txt` and "
        "optionally `attempt2/query{i}.txt` (one ASCII row per line, no spaces or markdown). "
        "You may also write `transform1.py` / `transform2.py` defining `def transform(source): ...`; "
        "each edit triggers automatic evaluation on all training pairs."
    )


def _build_visual_user_content(task: ARCTask, workspace_dir: Path, config: Pass1Config) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Task `{task.task_id}` has {len(task.train)} training demonstration pairs and "
                f"{len(task.test_inputs)} test queries. Full grids are stored in `task.json`."
            ),
        }
    ]
    img_dir = workspace_dir / "rendered_pngs"
    if config.include_png_observations:
        for idx, pair in enumerate(task.train):
            for role, grid in (("input", pair["input"]), ("output", pair["output"])):
                raw, layout = render_grid_png(grid, img_dir / f"train_{idx}_{role}.png")
                b64 = base64.b64encode(raw).decode("ascii")
                content.append({"type": "text", "text": layout.caption(f"Train {idx} {role}")})
                content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        for idx, grid in enumerate(task.test_inputs):
            raw, layout = render_grid_png(grid, img_dir / f"test_{idx}_input.png")
            b64 = base64.b64encode(raw).decode("ascii")
            content.append({"type": "text", "text": layout.caption(f"Test query {idx} input")})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    return content


def _dispatch_tool(ws: WorkspaceManager, name: str, args: dict[str, Any]) -> str:
    if name == "python" and isinstance(args.get("code"), str):
        return ws.run_python(args["code"])
    if name == "read" and isinstance(args.get("path"), str):
        return ws.read_file(args["path"])
    if name == "write" and isinstance(args.get("path"), str) and isinstance(args.get("content"), str):
        return ws.write_file(args["path"], args["content"])
    if (
        name == "edit"
        and isinstance(args.get("path"), str)
        and isinstance(args.get("old_text"), str)
        and isinstance(args.get("new_text"), str)
    ):
        return ws.edit_file(args["path"], args["old_text"], args["new_text"])
    if name == "terminal" and isinstance(args.get("command"), str):
        return ws.run_terminal(args["command"])
    return f"Tool call rejected: unsupported tool `{name}` or invalid arguments."


async def solve_pass1_vision(
    task: ARCTask,
    client: ChatClient,
    workspace_dir: str | Path,
    config: Pass1Config | None = None,
    *,
    on_checkpoint: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run Pass 1 (C8) coding-agent loop on `task` and return a standardized pass record."""
    config = config or Pass1Config()
    job_id = f"{task.task_id}__pass1"
    seed = derive_pass_seed(config.seed, job_id)
    run_dir = Path(workspace_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_task = {"train": task.train, "test": [{"input": g} for g in task.test_inputs]}

    ws = WorkspaceManager.from_numeric_task(
        run_dir / "workspace",
        raw_task,
        tool_timeout_seconds=config.tool_timeout_seconds,
        validation_timeout_seconds=config.validation_timeout_seconds,
        tool_output_chars=config.tool_output_chars,
    )
    started = time.monotonic()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_pass1_system_prompt(config)},
        {"role": "user", "content": _build_visual_user_content(task, run_dir, config)},
    ]

    termination = "finished"
    error: str | None = None
    total_prompt = 0
    total_completion = 0
    turns = 0

    def _snapshot(status: str) -> dict[str, Any]:
        return {
            "task_id": job_id,
            "harness": "C8",
            "prediction_orientation": "original",
            "termination": status,
            "error": error,
            "turns": turns,
            "generated_tokens": total_completion,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "queries": ws.collect_candidates(),
        }

    try:
        while config.max_turns is None or turns < config.max_turns:
            remaining = max(0, config.total_tokens - total_prompt - total_completion)
            if remaining <= 0:
                termination = "context_limit"
                break

            if config.show_remaining_tokens:
                notice = f"Token budget remaining: ~{remaining:,} / {config.total_tokens:,}\n{ws.status_summary()}"
                if turns == 0:
                    messages[-1]["content"].append({"type": "text", "text": notice})
                else:
                    messages[-1]["content"] = f"{messages[-1]['content']}\n\nHarness status:\n{notice}"

            response = await client.complete(
                messages,
                tools=PASS1_TOOLS,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                seed=seed,
                reasoning_effort=config.reasoning_effort,
                max_tokens=remaining,
                thinking_token_budget=config.thinking_token_budget,
            )
            total_prompt = response.prompt_tokens or total_prompt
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
                termination = "finished" if response.content.strip() else "empty_response"
                break

            # Execute one tool call per turn (reject multi-call batches cleanly).
            if len(response.tool_calls) != 1:
                tool_out = "Tool call rejected: call exactly one tool per response."
            else:
                call = response.tool_calls[0]
                tool_out = _dispatch_tool(ws, call.name, call.arguments)

            for call in response.tool_calls:
                messages.append({"role": "tool", "tool_call_id": call.id, "content": tool_out})

            if on_checkpoint is not None:
                on_checkpoint(_snapshot("in_progress"))
    except Exception as exc:
        termination = "error"
        error = f"{type(exc).__name__}: {exc}"
    finally:
        ws.close()

    final_record = _snapshot(termination)
    if on_checkpoint is not None:
        on_checkpoint(final_record)
    return final_record
