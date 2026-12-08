"""ARC Prize 2026 (ARC-AGI-2) — 9th Place Gold Medal dual-harness coding-agent solver.

Public LB: 77.36 (9th) | Private LB: 82.50 (9th / 3,543 teams, Gold Medal)
"""

from .config import CompetitionConfig, Pass1Config, Pass2Config, ServingConfig
from .grids import LEGEND, NAMES, RGB, SYMBOLS, rotate_grid, to_ascii, to_numeric, valid_grid
from .images import Layout, choose_layout, render_grid_png
from .submission import SubmissionGuard, atomic_write_json, validate_submission, write_submission
from .voting import VOTING_POLICY, VoteStore, merge_pass_records, vote_payload

__all__ = [
    "CompetitionConfig",
    "Pass1Config",
    "Pass2Config",
    "ServingConfig",
    "LEGEND",
    "NAMES",
    "RGB",
    "SYMBOLS",
    "Layout",
    "SubmissionGuard",
    "VOTING_POLICY",
    "VoteStore",
    "atomic_write_json",
    "choose_layout",
    "merge_pass_records",
    "render_grid_png",
    "rotate_grid",
    "to_ascii",
    "to_numeric",
    "valid_grid",
    "validate_submission",
    "vote_payload",
    "write_submission",
]

__version__ = "1.0.0"
