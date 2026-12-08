"""Tests for ARC-AGI-2 grid validation, palette conversions, rotations, and 65,536px PNG rendering."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from PIL import Image

from arc2_solver.grids import (
    diff_grids,
    rotate_ascii,
    rotate_grid,
    to_ascii,
    to_numeric,
    valid_grid,
)
from arc2_solver.images import FACTOR, MIN_PIXELS, choose_layout, render_grid_png


class TestGridsAndImages(unittest.TestCase):
    def test_valid_grid_and_palette_roundtrip(self) -> None:
        grid = [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
        self.assertTrue(valid_grid(grid))
        ascii_rows = to_ascii(grid)
        self.assertEqual(ascii_rows, ["BbRNY", "gMOSr"])
        self.assertEqual(to_numeric(ascii_rows), grid)

    def test_invalid_grids_rejected(self) -> None:
        self.assertFalse(valid_grid([]))
        self.assertFalse(valid_grid([[0, 1], [0]]))  # ragged
        self.assertFalse(valid_grid([[0, 10]]))  # out-of-range color
        self.assertFalse(valid_grid([[True]]))  # bool is not int
        self.assertFalse(valid_grid([[0] * 31]))  # exceeds 30 cols

    def test_rotations_preserve_four_step_identity(self) -> None:
        grid = [[1, 2, 3], [4, 5, 6]]
        r90 = rotate_grid(grid, 90)
        self.assertEqual(r90, [[4, 1], [5, 2], [6, 3]])
        self.assertEqual(rotate_grid(r90, -90), grid)
        self.assertEqual(rotate_grid(grid, 360), grid)

        ascii_rows = to_ascii(grid)
        self.assertEqual(rotate_ascii(rotate_ascii(ascii_rows, 90), 270), ascii_rows)

    def test_diff_grids(self) -> None:
        self.assertEqual(diff_grids(["Bb", "RN"], ["Bb", "RN"]), [])
        self.assertEqual(
            diff_grids(["Bb", "RN"], ["Bb", "RY"]),
            [{"row": 1, "column": 1, "actual": "N", "expected": "Y"}],
        )
        self.assertIsNone(diff_grids(["Bb"], ["Bb", "RN"]))

    def test_fixed_65536_pixel_png_layout_for_extreme_shapes(self) -> None:
        for rows, cols in ((1, 1), (3, 3), (1, 30), (30, 1), (30, 30), (13, 21)):
            layout = choose_layout(rows, cols)
            self.assertEqual(layout.width * layout.height, MIN_PIXELS)
            self.assertEqual(layout.width % FACTOR, 0)
            self.assertEqual(layout.height % FACTOR, 0)
            self.assertEqual(layout.visual_tokens, 64)
            self.assertGreaterEqual(layout.scale, 1)
            self.assertGreaterEqual(layout.left, 0)
            self.assertGreaterEqual(layout.right, 0)
            self.assertGreaterEqual(layout.top, 0)
            self.assertGreaterEqual(layout.bottom, 0)

    def test_render_grid_png_creates_exact_pixel_dimensions(self) -> None:
        grid = [[0, 1, 2], [3, 4, 5]]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sample.png"
            raw, layout = render_grid_png(grid, out)
            self.assertGreater(len(raw), 100)
            self.assertTrue(out.is_file())
            with Image.open(out) as img:
                self.assertEqual(img.size, (layout.width, layout.height))
                self.assertEqual(img.mode, "RGB")


if __name__ == "__main__":
    unittest.main()
