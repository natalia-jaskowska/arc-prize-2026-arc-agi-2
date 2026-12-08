"""ARC-AGI-2 grid palette, strict validation, ASCII/numeric conversion, and 90-degree rotations.

Palette RGB values follow fchollet/ARC-AGI/apps/css/common.css.
ASCII symbols are single-character case-sensitive codes used in Pass 1 (C8) workspaces.
"""

from __future__ import annotations

import copy
from typing import Any

SYMBOLS: str = "BbRNYgMOSr"
NAMES: tuple[str, ...] = (
    "black",
    "blue",
    "red",
    "green",
    "yellow",
    "gray",
    "magenta",
    "orange",
    "azure",
    "maroon",
)
RGB: tuple[str, ...] = (
    "#000000",
    "#0074D9",
    "#FF4136",
    "#2ECC40",
    "#FFDC00",
    "#AAAAAA",
    "#F012BE",
    "#FF851B",
    "#7FDBFF",
    "#870C25",
)
LEGEND: str = ", ".join(f"{symbol}={name}" for symbol, name in zip(SYMBOLS, NAMES, strict=True))

Grid = list[list[int]]
AsciiGrid = list[str]


def valid_grid(grid: Any) -> bool:
    """Return True iff `grid` is a valid rectangular 1..30 x 1..30 ARC grid of ints 0..9."""
    if not isinstance(grid, list) or not (1 <= len(grid) <= 30):
        return False
    if not isinstance(grid[0], list) or not (1 <= len(grid[0]) <= 30):
        return False
    width = len(grid[0])
    return all(
        isinstance(row, list)
        and len(row) == width
        and all(type(cell) is int and 0 <= cell <= 9 for cell in row)
        for row in grid
    )


def validate_ascii_rows(rows: Any) -> AsciiGrid:
    """Validate an ASCII grid representation and return it unchanged."""
    if not isinstance(rows, list) or not (1 <= len(rows) <= 30):
        raise ValueError("Grid must have 1-30 rows")
    if not all(isinstance(row, str) for row in rows):
        raise ValueError("Grid must be a list of row strings")
    width = len(rows[0])
    if not (1 <= width <= 30) or any(len(row) != width for row in rows):
        raise ValueError("Grid must be rectangular with 1-30 columns")
    if any(ch not in SYMBOLS for row in rows for ch in row):
        raise ValueError(f"Allowed symbols: {SYMBOLS}; no whitespace or padding")
    return rows


def to_ascii(grid: Grid) -> AsciiGrid:
    """Convert a 2D integer ARC grid (0..9) into case-sensitive ASCII row strings."""
    if not valid_grid(grid):
        raise ValueError("Numeric grid must be rectangular 1..30 x 1..30 with integer colors 0..9")
    return validate_ascii_rows(["".join(SYMBOLS[cell] for cell in row) for row in grid])


def to_numeric(rows: AsciiGrid) -> Grid:
    """Convert case-sensitive ASCII row strings back into a 2D integer ARC grid (0..9)."""
    return [[SYMBOLS.index(ch) for ch in row] for row in validate_ascii_rows(rows)]


def to_digit_lines(grid: Grid) -> str:
    """Render a numeric grid as compact digit rows (used by Pass 2 text prompts)."""
    if not valid_grid(grid):
        raise ValueError("Invalid numeric grid")
    return "\n".join("".join(str(cell) for cell in row) for row in grid)


def rotate_grid(grid: list[Any], clockwise_degrees: int) -> list[list[Any]]:
    """Rotate a rectangular 2D grid (numeric or sequence of chars) by a multiple of 90 degrees."""
    if clockwise_degrees % 90 != 0:
        raise ValueError("Rotation must be a multiple of 90 degrees")
    if not grid or not grid[0] or any(len(row) != len(grid[0]) for row in grid):
        raise ValueError("Non-rectangular grid")
    result = [list(row) for row in copy.deepcopy(grid)]
    steps = (clockwise_degrees // 90) % 4
    for _ in range(steps):
        result = [list(row) for row in zip(*result[::-1], strict=True)]
    return result


def rotate_ascii(rows: AsciiGrid, clockwise_degrees: int) -> AsciiGrid:
    """Rotate an ASCII grid clockwise by a multiple of 90 degrees."""
    return ["".join(row) for row in rotate_grid(validate_ascii_rows(rows), clockwise_degrees)]


def diff_grids(actual: AsciiGrid, expected: AsciiGrid) -> list[dict[str, Any]] | None:
    """Return cell-level mismatches when shapes agree, or None on shape mismatch."""
    if len(actual) != len(expected) or (actual and len(actual[0]) != len(expected[0])):
        return None
    diffs: list[dict[str, Any]] = []
    for r, (row_a, row_e) in enumerate(zip(actual, expected, strict=True)):
        for c, (ca, ce) in enumerate(zip(row_a, row_e, strict=True)):
            if ca != ce:
                diffs.append({"row": r, "column": c, "actual": ca, "expected": ce})
    return diffs
