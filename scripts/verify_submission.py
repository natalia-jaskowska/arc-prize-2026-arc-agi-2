#!/usr/bin/env python3
"""Standalone CLI helper to validate an ARC-AGI-2 submission.json and optionally score it."""

from __future__ import annotations

import sys

from arc2_solver.cli import main

if __name__ == "__main__":
    sys.exit(main(["verify", *sys.argv[1:]]))
