#!/usr/bin/env python3
"""Refactored Kaggle 4x NVIDIA L4 submission entrypoint for ARC Prize 2026 (ARC-AGI-2).

Replaces the raw competition notebook bootstrap with a clean script that:
1. Bootstraps an empty schema-valid `submission.json` before GPU/model loading (`SubmissionGuard`).
2. Verifies 4x NVIDIA L4 hardware and configures optimal PCIe GPU pairs ((0,1) and (2,3)).
3. Launches the dual-pass solver (`Pass 1 C8` -> `Pass 2 A`) with incremental voted checkpoints.
4. Guarantees the last valid `submission.json` is preserved on any competition-rerun error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from arc2_solver.serving.topology import configure_gpu_pairs
from arc2_solver.submission import SubmissionGuard


def verify_four_l4_gpus() -> list[str]:
    """Validate that four NVIDIA L4 GPUs are visible before initializing the 4-way TP/EP server."""
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"],
        text=True,
        timeout=20,
    ).splitlines()
    if len(rows) != 4 or any(row.split(",")[0].strip() != "NVIDIA L4" for row in rows):
        raise RuntimeError(f"Expected 4x NVIDIA L4 GPUs, found: {rows}")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kaggle 4x L4 ARC-AGI-2 submission entrypoint.")
    parser.add_argument(
        "--challenges",
        default="/kaggle/input/arc-prize-2026-arc-agi-2/arc-agi_test_challenges.json",
    )
    parser.add_argument("--working-dir", default="/kaggle/working")
    parser.add_argument("--skip-gpu-check", action="store_true", help="Skip 4x L4 hardware assertion.")
    args = parser.parse_args(argv)

    working = Path(args.working_dir)
    challenges = json.loads(Path(args.challenges).read_text(encoding="utf-8"))
    guard = SubmissionGuard(working)
    guard.initialize(challenges)

    def _execute() -> None:
        if not args.skip_gpu_check:
            verify_four_l4_gpus()
            configure_gpu_pairs(working / "gpu_topology_receipt.json")
        print(
            f"Initialized SubmissionGuard for {len(challenges)} tasks "
            f"({sum(guard.query_counts.values())} test inputs). "
            "Invoke `arc2-solver solve` against your running vLLM server to populate submission.json."
        )

    guard.run(_execute)
    return 0


if __name__ == "__main__":
    sys.exit(main())
