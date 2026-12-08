"""Fixed 65,536-pixel (64 visual tokens), integer-scaled PNG rendering for ARC-AGI-2.

Every rendered grid occupies an exact 65,536-pixel canvas whose width and height are
multiples of the Qwen3.8 vision patch-merge factor (32 px), maximizing integer cell size
with crisp white padding and zero resampling/interpolation artifacts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
from pathlib import Path

from PIL import Image, ImageDraw

from .grids import AsciiGrid, Grid, RGB, SYMBOLS, to_ascii, validate_ascii_rows

MIN_PIXELS: int = 65_536
FACTOR: int = 32  # patch_size (16) * merge_size (2)


@dataclass(frozen=True)
class Layout:
    """Exact pixel geometry of an integer-scaled ARC grid PNG."""

    rows: int
    columns: int
    width: int
    height: int
    scale: int
    left: int
    top: int

    @property
    def right(self) -> int:
        return self.width - self.left - self.columns * self.scale

    @property
    def bottom(self) -> int:
        return self.height - self.top - self.rows * self.scale

    @property
    def visual_tokens(self) -> int:
        return (self.width * self.height) // (FACTOR * FACTOR)

    def metadata(self) -> dict[str, int]:
        return {
            **asdict(self),
            "right": self.right,
            "bottom": self.bottom,
            "image_tokens": self.visual_tokens,
        }

    def caption(self, label: str) -> str:
        return (
            f"{label} — {self.rows} rows x {self.columns} columns.\n"
            f"Integer enlargement: {self.scale}x; each cell is "
            f"{self.scale}x{self.scale} pixels. PNG: {self.width}x{self.height} pixels.\n"
            f"Grid pixel bounds (inclusive): x={self.left}-"
            f"{self.width - self.right - 1}, y={self.top}-"
            f"{self.height - self.bottom - 1}.\n"
            f"White padding: left={self.left}, top={self.top}, right={self.right}, "
            f"bottom={self.bottom} pixels. Padding is outside the puzzle."
        )


def choose_layout(rows: int, columns: int) -> Layout:
    """Select the factor-aligned 65,536-pixel canvas maximizing integer cell scale."""
    if not (1 <= rows <= 30 and 1 <= columns <= 30):
        raise ValueError("ARC grids must be between 1x1 and 30x30")
    candidates: list[tuple[tuple[int, int, int, int], int, int, int]] = []
    for width in range(FACTOR, MIN_PIXELS // FACTOR + 1, FACTOR):
        if MIN_PIXELS % width != 0:
            continue
        height = MIN_PIXELS // width
        if height % FACTOR != 0:
            continue
        scale = min(width // columns, height // rows)
        if scale > 0:
            key = (-scale, abs(width * rows - height * columns), max(width, height), width)
            candidates.append((key, width, height, scale))
    _, width, height, scale = min(candidates)
    left = (width - columns * scale) // 2
    top = (height - rows * scale) // 2
    return Layout(rows=rows, columns=columns, width=width, height=height, scale=scale, left=left, top=top)


def _normalize_ascii(grid: Grid | AsciiGrid) -> AsciiGrid:
    if grid and isinstance(grid[0], list):
        return to_ascii(grid)  # type: ignore[arg-type]
    return validate_ascii_rows(grid)


def render_grid_image(grid: Grid | AsciiGrid) -> tuple[Image.Image, Layout]:
    """Render an ARC grid (numeric or ASCII) to a PIL RGB Image and its Layout."""
    rows = _normalize_ascii(grid)
    layout = choose_layout(len(rows), len(rows[0]))
    image = Image.new("RGB", (layout.width, layout.height), "white")
    draw = ImageDraw.Draw(image)
    for y, row in enumerate(rows):
        for x, symbol in enumerate(row):
            x0 = layout.left + x * layout.scale
            y0 = layout.top + y * layout.scale
            draw.rectangle(
                (x0, y0, x0 + layout.scale - 1, y0 + layout.scale - 1),
                fill=RGB[SYMBOLS.index(symbol)],
            )
    return image, layout


def render_grid_png(grid: Grid | AsciiGrid, path: Path | None = None) -> tuple[bytes, Layout]:
    """Render an ARC grid to PNG bytes and optionally save to `path`."""
    image, layout = render_grid_image(grid)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    raw = buf.getvalue()
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return raw, layout
