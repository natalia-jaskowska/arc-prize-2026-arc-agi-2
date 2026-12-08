"""Command-line interface for running ARC-AGI-2 dual-pass solving, voting, and verification."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import time
from typing import Any

from .config import CompetitionConfig
from .harnesses.base import ARCTask
from .harnesses.openai_client import OpenAICompatibleClient
from .harnesses.pass1_vision import solve_pass1_vision
from .harnesses.pass2_text import solve_pass2_text
from .images import render_grid_png
from .scheduler import TaskAdmission, TwoPassScheduler
from .serving.vllm_launch import build_vllm_serve_command
from .submission import compute_coverage, score_submission, validate_submission
from .voting import VoteStore, vote_payload


async def _run_dual_pass(args: argparse.Namespace) -> int:
    challenges = json.loads(Path(args.challenges).read_text(encoding="utf-8"))
    if args.limit is not None:
        task_ids = sorted(challenges)[: args.limit]
        challenges = {k: challenges[k] for k in task_ids}
    else:
        task_ids = sorted(challenges)

    cfg = (
        CompetitionConfig.from_json(args.config)
        if args.config
        else CompetitionConfig()
    )
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    query_counts = {tid: len(challenges[tid]["test"]) for tid in task_ids}
    vote_store = VoteStore(out_dir, query_counts)
    scheduler = TwoPassScheduler(task_ids, shuffle_seed=cfg.admission.shuffle_seed)
    admission = TaskAdmission(time.time(), cfg.admission)

    preamble = Path(args.pass2_prompt).read_text(encoding="utf-8") if args.pass2_prompt else None
    client = OpenAICompatibleClient(args.endpoint, args.model, api_key=args.api_key)

    try:
        sem = asyncio.Semaphore(args.concurrency)

        async def _worker() -> None:
            while admission.can_admit():
                job = scheduler.next_job()
                if job is None:
                    return
                async with sem:
                    task = ARCTask.from_kaggle_dict(job.task_id, challenges[job.task_id])
                    work_dir = out_dir / "runs" / job.job_id
                    if job.pass_number == 1:
                        record = await solve_pass1_vision(
                            task,
                            client,
                            work_dir,
                            cfg.pass1,
                            on_checkpoint=lambda r: vote_store.checkpoint([r]),
                        )
                    else:
                        record = await solve_pass2_text(
                            task,
                            client,
                            work_dir,
                            cfg.pass2,
                            preamble=preamble,
                            on_checkpoint=lambda r: vote_store.checkpoint([r]),
                        )
                    vote_store.checkpoint([record])
                    scheduler.mark_complete(job.job_id)

        workers = [asyncio.create_task(_worker()) for _ in range(args.concurrency)]
        await asyncio.gather(*workers)
    finally:
        await client.aclose()

    submission = json.loads((out_dir / "submission.json").read_text(encoding="utf-8"))
    cov = compute_coverage(query_counts, submission)
    print(json.dumps({"status": "completed", "coverage": cov}, indent=2))
    return 0


def _cmd_vote(args: argparse.Namespace) -> int:
    challenges = json.loads(Path(args.challenges).read_text(encoding="utf-8"))
    records = json.loads(Path(args.results).read_text(encoding="utf-8"))
    query_counts = {tid: len(task["test"]) for tid, task in challenges.items()}
    payload, audit = vote_payload(query_counts, records)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.audit:
        Path(args.audit).write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(compute_coverage(query_counts, payload), indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    challenges = json.loads(Path(args.challenges).read_text(encoding="utf-8"))
    payload = json.loads(Path(args.submission).read_text(encoding="utf-8"))
    query_counts = {tid: len(task["test"]) for tid, task in challenges.items()}
    validate_submission(payload, query_counts)
    report: dict[str, Any] = {"valid": True, "coverage": compute_coverage(query_counts, payload)}
    if args.solutions:
        solutions = json.loads(Path(args.solutions).read_text(encoding="utf-8"))
        report["score"] = score_submission(payload, solutions)
    print(json.dumps(report, indent=2))
    return 0


def _cmd_serve_cmd(args: argparse.Namespace) -> int:
    cfg = CompetitionConfig.from_json(args.config) if args.config else CompetitionConfig()
    cmd = build_vllm_serve_command(
        args.model_path,
        cfg.serving,
        chat_template=args.chat_template,
    )
    print(" \\\n  ".join(cmd))
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    challenges = json.loads(Path(args.challenges).read_text(encoding="utf-8"))
    task = challenges[args.task_id]
    out_dir = Path(args.output)
    rendered = []
    for idx, pair in enumerate(task["train"]):
        for role in ("input", "output"):
            _, layout = render_grid_png(pair[role], out_dir / f"{args.task_id}_train{idx}_{role}.png")
            rendered.append({"file": f"{args.task_id}_train{idx}_{role}.png", **layout.metadata()})
    for idx, pair in enumerate(task["test"]):
        _, layout = render_grid_png(pair["input"], out_dir / f"{args.task_id}_test{idx}_input.png")
        rendered.append({"file": f"{args.task_id}_test{idx}_input.png", **layout.metadata()})
    print(json.dumps(rendered, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arc2-solver",
        description="ARC Prize 2026 (ARC-AGI-2) — 9th Place Gold Medal dual-harness solver CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_solve = sub.add_parser("solve", help="Run Pass 1 (vision) + Pass 2 (text) + voting against an OpenAI/vLLM endpoint.")
    p_solve.add_argument("--challenges", required=True, help="Path to ARC challenges JSON.")
    p_solve.add_argument("--endpoint", default="http://127.0.0.1:8018", help="Base URL of vLLM/OpenAI server.")
    p_solve.add_argument("--model", default="reap50-w3a16", help="Served model name.")
    p_solve.add_argument("--api-key", default=None, help="Optional Bearer API key.")
    p_solve.add_argument("--output", default="outputs/run", help="Output directory for submission.json and traces.")
    p_solve.add_argument("--config", default=None, help="Optional competition JSON config path.")
    p_solve.add_argument("--pass2-prompt", default=None, help="Optional Pass 2 system prompt markdown file.")
    p_solve.add_argument("--concurrency", type=int, default=8, help="Max concurrent conversations.")
    p_solve.add_argument("--limit", type=int, default=None, help="Optional limit on number of tasks to solve.")

    p_vote = sub.add_parser("vote", help="Aggregate pass results JSON into a voted submission.json.")
    p_vote.add_argument("--challenges", required=True)
    p_vote.add_argument("--results", required=True)
    p_vote.add_argument("--output", required=True)
    p_vote.add_argument("--audit", default=None)

    p_verify = sub.add_parser("verify", help="Validate submission.json schema, coverage, and optional ground-truth score.")
    p_verify.add_argument("--challenges", required=True)
    p_verify.add_argument("--submission", required=True)
    p_verify.add_argument("--solutions", default=None)

    p_serve = sub.add_parser("serve-cmd", help="Print the competition 4x L4 vLLM launch command.")
    p_serve.add_argument("--model-path", required=True)
    p_serve.add_argument("--config", default=None)
    p_serve.add_argument("--chat-template", default="configs/chat_template.jinja")

    p_render = sub.add_parser("render", help="Render a task's grids as fixed 65,536px PNGs (64 visual tokens each).")
    p_render.add_argument("--challenges", required=True)
    p_render.add_argument("--task-id", required=True)
    p_render.add_argument("--output", default="outputs/pngs")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "solve":
        return asyncio.run(_run_dual_pass(args))
    if args.command == "vote":
        return _cmd_vote(args)
    if args.command == "verify":
        return _cmd_verify(args)
    if args.command == "serve-cmd":
        return _cmd_serve_cmd(args)
    if args.command == "render":
        return _cmd_render(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
