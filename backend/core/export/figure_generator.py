"""
Publication figures of the app's charts (PNG, PDF, SVG, TIFF).

A figure is drawn at the size it's printed at: exactly a venue's column or text width, in the
venue's typeface and type sizes, so `\\includegraphics` places it unscaled and its text matches
the paper's. Fonts are embedded as outlines a publisher's checks accept (never Type 3), text
in an SVG stays text, and series colours are Okabe and Ito's colour-blind-safe set, told apart
by marker and dash as well.

Everything here draws with the style in force (`render` puts it there), so no chart names a
font or a size of its own.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from dataclasses import dataclass
from io import BytesIO
from typing import Callable, Literal, Optional, Sequence

import numpy as np

import matplotlib
from cycler import cycler
from matplotlib import colors as mcolors
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .fonts import TYPEFACES, Typeface, font_stack, register_fonts
from .presets import VENUES, Venue

Format = Literal["png", "pdf", "svg", "tiff"]

MEDIA_TYPES: dict[str, str] = {
    "png": "image/png",
    "pdf": "application/pdf",
    "svg": "image/svg+xml",
    "tiff": "image/tiff",
}

INK = "#111111"
MUTED = "#7a7a7a"     # reference lines, error nodes
FAINT = "#d4d4d4"     # grids and zero lines
MISSING = "#b8b8b8"   # a heatmap cell with no value (well away from a diverging map's white middle)
# Okabe and Ito's colour-blind-safe set, in the order series take them (yellow last: it's weak on white)
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#000000", "#F0E442")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
DASHES = ("-", (0, (5, 1.5)), (0, (1, 1)), (0, (4, 1.2, 1, 1.2)))
# The ends of the diverging map (RdBu), for marks that mean "raises" and "lowers"
RAISES, LOWERS = "#B2182B", "#2166AC"

# What a custom size may be: a figure is a part of a page or a slide, not a wall
MIN_INCHES, MAX_INCHES = 1.0, 48.0
MIN_DPI, MAX_DPI = 72, 1200
# The most pixels a raster figure may have (RGBA at this size is 240 MB while it's drawn)
MAX_PIXELS = 60_000_000

# rcParams are process-wide, so one figure is drawn at a time
_drawing = threading.Lock()


class FigureSizeError(ValueError):
    """A figure too large (or too small) to draw."""


@dataclass(frozen=True)
class FigureStyle:
    """How one figure is set: the venue, the size it's drawn at, and whether it carries its title."""
    venue: Venue
    width: float                 # inches, exact in the file
    height: Optional[float]      # inches; None leaves it to the chart
    dpi: int
    titled: bool
    transparent: bool = False

    @property
    def typeface(self) -> Typeface:
        return TYPEFACES[self.venue.typeface]

    @property
    def scale(self) -> float:
        """How much larger than a paper's this figure's marks are (1 at 7 pt ticks)."""
        return self.venue.tick_size / 7.0

    def figsize(self, proportion: float, least: float = 1.2) -> tuple[float, float]:
        """The figure's size: its width, and its height by the chart's proportion within the page."""
        if self.height is not None:
            return self.width, self.height
        # Past a column's width a figure gains height slowly: a full-width chart isn't a square
        knee = 3.6 * self.scale
        wide = self.width if self.width <= knee else knee + 0.4 * (self.width - knee)
        return self.width, min(max(wide * proportion, least * self.scale), self.venue.max_height)

    def sized(self, tall: float, least: float = 1.2) -> tuple[float, float]:
        """The figure's size when the chart knows its height in inches (so many bars, so many named rows)."""
        if self.height is not None:
            return self.width, self.height
        return self.width, min(max(tall, least * self.scale), self.venue.max_height)

    def stroke(self, points: float) -> float:
        """A line's width within what the venue prints (some set a thinnest line, Nature a thickest too)."""
        width = max(points, self.venue.min_line)
        return min(width, self.venue.max_line) if self.venue.max_line else width

    def title(self, text: Optional[str]) -> Optional[str]:
        """The title as drawn, or None when the figure carries none (a paper's caption does that)."""
        return plain(text) if self.titled and text else None

    def rc(self) -> dict:
        venue, face, line, k = self.venue, self.typeface, self.venue.linewidth, self.scale
        return {
            "font.family": font_stack(face),
            "font.size": venue.tick_size,
            "axes.titlesize": venue.title_size,
            "figure.titlesize": venue.title_size,
            "axes.labelsize": venue.label_size,
            "xtick.labelsize": venue.tick_size,
            "ytick.labelsize": venue.tick_size,
            "legend.fontsize": venue.tick_size,
            "legend.title_fontsize": venue.tick_size,
            "mathtext.fontset": face.mathtext,
            "axes.unicode_minus": True,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.prop_cycle": cycler(color=PALETTE),
            "axes.linewidth": line,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlepad": 4.0 * k,
            "axes.labelpad": 2.5 * k,
            "axes.axisbelow": True,
            "lines.linewidth": self.stroke(2.0 * line),
            "lines.markersize": 3.2 * k,
            "lines.markeredgewidth": 0.0,
            "patch.linewidth": line,
            "grid.linewidth": self.stroke(0.6 * line),
            "grid.color": FAINT,
            "xtick.major.width": line,
            "ytick.major.width": line,
            "xtick.minor.width": self.stroke(0.75 * line),
            "ytick.minor.width": self.stroke(0.75 * line),
            "xtick.major.size": 2.6 * k,
            "ytick.major.size": 2.6 * k,
            "xtick.minor.size": 1.5 * k,
            "ytick.minor.size": 1.5 * k,
            "xtick.major.pad": 2.2 * k,
            "ytick.major.pad": 2.2 * k,
            "legend.frameon": False,
            "legend.handlelength": 2.2,
            "legend.handletextpad": 0.5,
            "legend.columnspacing": 1.2,
            "legend.labelspacing": 0.3,
            "legend.borderaxespad": 0.3,
            "errorbar.capsize": 1.6 * k,
            "image.interpolation": "nearest",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "figure.constrained_layout.w_pad": 2.0 / 72.0,
            "figure.constrained_layout.h_pad": 2.0 / 72.0,
            "savefig.dpi": self.dpi,
            # TrueType and CFF outlines, embedded: Type 3 fonts fail ICML's and IEEE's checks
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            # Text stays text, to edit in a vector editor
            "svg.fonttype": "none",
            "svg.hashsalt": "ozera",
        }


def figure_style(
    preset: str = "default",
    span: Optional[str] = None,
    width: Optional[float] = None,
    height: Optional[float] = None,
    dpi: Optional[int] = None,
    titled: Optional[bool] = None,
    transparent: bool = False,
    format: Format = "png",
) -> FigureStyle:
    """
    A figure's style from a venue preset and what the request overrides.

    Args:
        preset: Venue key (KeyError if there's none by that name)
        span: Which of the venue's widths (its first when None; KeyError if it has none by that name)
        width, height: Custom size in inches (the height defaults to the chart's own proportion)
        dpi: Custom resolution
        titled: Whether the figure carries its title (the venue's habit when None)
        format: The output format (a raster one bounds the pixels)

    Raises:
        FigureSizeError: The size or resolution is outside what's drawn
    """
    venue = VENUES[preset]
    chosen = width if width is not None else venue.span(span).inches
    resolution = int(dpi) if dpi is not None else venue.dpi
    for name, value in (("width", chosen), ("height", height)):
        if value is not None and not (MIN_INCHES <= value <= MAX_INCHES):
            raise FigureSizeError(f"A figure's {name} is from {MIN_INCHES:g} to {MAX_INCHES:g} inches")
    if not (MIN_DPI <= resolution <= MAX_DPI):
        raise FigureSizeError(f"A figure's resolution is from {MIN_DPI} to {MAX_DPI} DPI")
    if format in ("png", "tiff"):
        tall = height if height is not None else min(chosen * 1.5, venue.max_height)
        if chosen * tall * resolution * resolution > MAX_PIXELS:
            most = int(math.sqrt(MAX_PIXELS / (chosen * tall)))
            raise FigureSizeError(f"That's too many pixels: at this size, up to {most} DPI (or export PDF or SVG)")
    return FigureStyle(
        venue=venue,
        width=float(chosen),
        height=float(height) if height is not None else None,
        dpi=resolution,
        titled=venue.titled if titled is None else bool(titled),
        transparent=transparent,
    )


def render(style: FigureStyle, format: Format, draw: Callable[[], Figure]) -> bytes:
    """
    Draw a figure in a style and return its file.

    Args:
        style: The figure's style
        format: Output format
        draw: Builds the figure (called with the style in force)

    Returns:
        The file's bytes
    """
    register_fonts()
    with _drawing, matplotlib.rc_context():
        matplotlib.rcdefaults()
        matplotlib.rcParams.update(style.rc())
        # A token may hold a character no font here has, which matplotlib reports once per glyph,
        # and embedding a font logs each table the subsetter drops
        logs = [logging.getLogger(name) for name in ("matplotlib.font_manager", "fontTools.subset")]
        levels = [log.level for log in logs]
        for log in logs:
            log.setLevel(logging.ERROR)
        try:
            return _save(draw(), style, format)
        finally:
            for log, level in zip(logs, levels):
                log.setLevel(level)


def _save(fig: Figure, style: FigureStyle, format: Format) -> bytes:
    buffer = BytesIO()
    if format in ("png", "tiff"):
        see_through = style.transparent and format == "png"
        fig.savefig(buffer, format="png", dpi=style.dpi, transparent=see_through,
                    facecolor="none" if see_through else "white", edgecolor="none")
        if see_through:
            return buffer.getvalue()
        # No alpha channel: arXiv re-encodes a PNG that has one, and the journals that take TIFF
        # want it flattened, RGB and LZW-compressed
        from PIL import Image

        flattened = BytesIO()
        image = Image.open(BytesIO(buffer.getvalue())).convert("RGB")
        if format == "tiff":
            image.save(flattened, format="TIFF", compression="tiff_lzw", dpi=(style.dpi, style.dpi))
        else:
            image.save(flattened, format="PNG", dpi=(style.dpi, style.dpi))
        return flattened.getvalue()
    fig.savefig(
        buffer, format=format, dpi=style.dpi, transparent=style.transparent,
        facecolor="none" if style.transparent else "white", edgecolor="none", metadata={"Creator": "Ozera"},
    )
    data = buffer.getvalue()
    if format == "svg":
        # Name what a reader without the figure's font has, after it
        stack = ", ".join(f"'{family}'" for family in font_stack(style.typeface))
        data = data.replace(stack.encode(), f"'{style.typeface.family}', {style.typeface.css}".encode())
    return data


# ============= Text =============

# How whitespace and cut text are shown
DOT = "\N{MIDDLE DOT}"
RETURN = "\N{DOWNWARDS ARROW WITH CORNER LEFTWARDS}"
ARROW = "\N{RIGHTWARDS ARROW}"
ELLIPSIS = "\N{HORIZONTAL ELLIPSIS}"
HARD_SPACE = "\N{NO-BREAK SPACE}"
MARK = "\N{BLACK DOWN-POINTING TRIANGLE}"

def plain(text: Optional[str]) -> str:
    """Text as figure text: nothing in it is read as math."""
    return (text or "").replace("$", r"\$")


def figure_text(token: str, limit: int = 8) -> str:
    """
    A token or a name as figure text: a token's leading and trailing whitespace made visible (a
    name's inner spaces stay spaces), cut to limit characters, and no mathtext.
    """
    text = str(token).replace("\n", RETURN).replace("\t", ARROW)
    if not text:
        return ""
    inner = text.strip(" ")
    if not inner:
        text = DOT * max(len(text), 1)
    else:
        lead = len(text) - len(text.lstrip(" "))
        text = DOT * lead + inner + DOT * (len(text) - lead - len(inner))
    if len(text) > limit:
        text = text[:max(limit - 1, 1)] + ELLIPSIS
    return plain(text)


_measuring = None


def _text_width(text: str, size: float) -> float:
    """How wide a line of figure text is, in points, in the style in force."""
    global _measuring
    if _measuring is None:
        _measuring = FigureCanvasAgg(Figure(dpi=72)).get_renderer()
    return _measuring.get_text_width_height_descent(text.replace(r"\$", "$"), FontProperties(size=size), ismath=False)[0]


# ============= Layout helpers =============

def _figure(style: FigureStyle, proportion: float, least: float = 1.2, tall: Optional[float] = None, **subplots) -> tuple[Figure, object]:
    """A figure at the style's size with its axes (the chart's proportion sets the height, or `tall` gives it in inches)."""
    fig = Figure(figsize=style.sized(tall, least) if tall is not None else style.figsize(proportion, least), layout="constrained")
    FigureCanvasAgg(fig)
    return fig, fig.subplots(**subplots)


def _wrapped(text: str, room: float, size: float, most: int = 3) -> list[str]:
    """A line of text broken at spaces to fit `room` points (at most `most` lines, the last cut short)."""
    lines: list[str] = []
    line = ""
    for word in text.split(" "):
        trial = f"{line} {word}".strip()
        if line and _text_width(trial, size) > room:
            lines.append(line)
            line = word
        else:
            line = trial
    lines.append(line)
    if len(lines) > most:
        lines = lines[:most - 1] + [lines[most - 1] + ELLIPSIS]
    return lines


def _title(style: FigureStyle, fig: Figure, ax, title: Optional[str]) -> None:
    """
    Draw the figure's title, if it carries one, centered over the whole figure (axes pushed
    aside by long row names would carry a title of their own off the edge), on up to three lines.
    """
    text = style.title(title)
    if not text:
        return
    size = float(matplotlib.rcParams["figure.titlesize"])
    width, height = fig.get_size_inches()
    lines = _wrapped(text, 0.94 * width * 72.0, size)
    if style.height is None:
        fig.set_size_inches(width, min(height + (len(lines) - 1) * 1.25 * size / 72.0, style.venue.max_height))
    fig.suptitle("\n".join(lines))


def _fitted(text: Optional[str], room: float, size: float) -> str:
    """An axis title broken over two lines when one doesn't fit `room` points."""
    return "\n".join(_wrapped(plain(text), room, size, most=2)) if text else ""


def _labels(fig: Figure, ax, xlabel: Optional[str], ylabel: Optional[str]) -> None:
    """Title the axes, breaking a title longer than its axis."""
    size = float(matplotlib.rcParams["axes.labelsize"])
    width, height = fig.get_size_inches()
    ax.set_xlabel(_fitted(xlabel, 0.8 * width * 72.0, size))
    ax.set_ylabel(_fitted(ylabel, 0.8 * height * 72.0, size))


def _room(fig: Figure, share_x: float = 0.76, share_y: float = 0.74) -> tuple[float, float]:
    """About how many points wide and tall the axes are (the rest is labels and a colorbar)."""
    width, height = fig.get_size_inches()
    return width * 72.0 * share_x, height * 72.0 * share_y


def _every(count: int, room: float, each: float) -> int:
    """The step between labels so they fit: each needs `each` points of `room`."""
    need = count * each / max(room, 1.0)
    for step in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500):
        if step >= need:
            return step
    return 1000


def _tick_size() -> float:
    return float(matplotlib.rcParams["xtick.labelsize"])


def _cut_to(labels: Sequence[str], spare: float, size: float, longest: int = 28, shortest: int = 8) -> list[str]:
    """Labels as figure text, cut to the most characters whose widest fits `spare` points."""
    texts = [figure_text(label, longest) for label in labels]
    for limit in range(longest, shortest - 1, -2):
        texts = [figure_text(label, limit) for label in labels]
        if max((_text_width(text, size) for text in texts), default=0.0) <= spare:
            break
    return texts


def _column_ticks(ax, labels: Sequence[str], room: float, limit: int = 28, spare: Optional[float] = None) -> None:
    """
    Label an axis's columns: flat when they fit, else turned, and thinned when even that's too
    tight. A turned label may be as long as `spare` points (a third of the axis unless given).
    """
    size = _tick_size()
    count = len(labels)
    per = room / max(count, 1)
    texts = [figure_text(label, limit) for label in labels]
    widest = max((_text_width(text, size) for text in texts), default=0.0)
    if per >= widest + 0.6 * size:
        ax.set_xticks(range(count))
        ax.set_xticklabels(texts)
        return
    # Numbers (positions, heads, layers) read better flat and thinned than turned
    if all(text.lstrip("-").isdigit() for text in texts):
        step = _every(count, room, widest + size)
        ticks = list(range(0, count, step))
        ax.set_xticks(ticks)
        ax.set_xticklabels([texts[i] for i in ticks])
        return
    texts = _cut_to(labels, spare if spare is not None else 0.34 * room, size, longest=limit)
    step = _every(count, room, 1.25 * size)
    ticks = list(range(0, count, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([texts[i] for i in ticks], rotation=45, ha="right", rotation_mode="anchor")


def _row_ticks(ax, labels: Sequence[str], room: float, limit: int = 28, spare: Optional[float] = None) -> None:
    """
    Label an axis's rows, thinned to what fits. A name longer than `spare` points goes on two
    lines when the rows are tall enough for that, and is cut otherwise.
    """
    size = _tick_size()
    count = len(labels)
    step = _every(count, room, 1.2 * size)
    ticks = list(range(0, count, step))
    spare = spare if spare is not None else 8.0 * size
    whole = [figure_text(label, 60) for label in labels]
    if step == 1 and room / max(count, 1) >= 2.5 * size and any(_text_width(text, size) > spare for text in whole):
        texts = ["\n".join(_wrapped(text, spare, size, most=2)) for text in whole]
    else:
        texts = _cut_to(labels, spare, size, longest=limit)
    ax.set_yticks(ticks)
    ax.set_yticklabels([texts[i] for i in ticks], linespacing=1.0)


def _boxed(ax) -> None:
    """A heatmap's frame: all four sides, and no tick marks pointing at cells."""
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.tick_params(length=0)


def _colorbar(fig: Figure, image, ax, label: str):
    """A colorbar beside the axes and exactly their height (square cells leave the axes shorter than their box)."""
    bar = fig.colorbar(image, cax=ax.inset_axes([1.03, 0.0, 0.05, 1.0]))
    bar.set_label(_fitted(label, 0.8 * fig.get_size_inches()[1] * 72.0, float(matplotlib.rcParams["axes.labelsize"])))
    bar.outline.set_linewidth(matplotlib.rcParams["axes.linewidth"])
    bar.ax.tick_params(length=matplotlib.rcParams["ytick.major.size"])
    return bar


def _squared(style: FigureStyle, fig: Figure, ax, shape: float = 1.0) -> None:
    """
    Give the axes the shape of their grid (as tall as wide for a square one) by changing the
    figure's height, once everything around them is in place. Fixing the axes' aspect instead
    leaves the layout working from a box the axes no longer fill, and labels end up clipped. With
    a height the user set, or a page too short, the cells are as near square as the height allows.
    """
    if style.height is not None:
        return
    for _ in range(3):
        fig.draw_without_rendering()
        box = ax.get_window_extent()
        change = (box.width * shape - box.height) / fig.dpi
        if abs(change) < 0.01:
            return
        width, height = fig.get_size_inches()
        target = min(max(height + change, 1.0), style.venue.max_height)
        if abs(target - height) < 0.01:
            return
        fig.set_size_inches(width, target)


def _ink_on(rgba: Sequence[float]) -> str:
    """Black or white, whichever reads on a cell of this color."""
    r, g, b = rgba[:3]
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else "black"


def _cell_text(ax, image, texts: Sequence[Sequence[str]], room: tuple[float, float], letters: int = 6, whole: bool = False) -> bool:
    """
    Write a line in each cell of a heatmap, cut and sized so the widest leaves air either side.
    Nothing is written when even three letters at the smallest legible size don't fit, or, for
    text that must stay whole (a number isn't cut), when it doesn't fit as it is.

    Returns:
        Whether the cells were written in
    """
    rows, cols = len(texts), len(texts[0]) if texts else 0
    if not rows or not cols:
        return False
    cell_w, cell_h = room[0] / cols, room[1] / rows
    ceiling = min(_tick_size() - 1.0, cell_h / 1.4)
    chosen = None
    for fit in ((None,) if whole else range(letters, 2, -1)):
        cut = [[(plain(text) if fit is None else figure_text(text, fit)) if text else "" for text in row] for row in texts]
        widest = max((_text_width(text, 10.0) / 10.0 for row in cut for text in row if text), default=0.0)
        size = min(ceiling, 0.84 * cell_w / widest) if widest else ceiling
        if size >= 5.0 or (fit in (None, 3) and size >= 4.5):
            chosen = (cut, size)
            break
    if chosen is None:
        return False
    cut, size = chosen
    values = image.get_array()
    for i in range(rows):
        for j in range(cols):
            if not cut[i][j]:
                continue
            ink = INK if np.ma.is_masked(values[i, j]) else _ink_on(image.cmap(image.norm(values[i, j])))
            ax.text(j, i, cut[i][j], ha="center", va="center", fontsize=size, color=ink)
    return True


def _number(value: float, digits: int) -> str:
    """A number as figure text, with a true minus and no negative zero."""
    text = f"{value:.{digits}f}"
    if float(text) == 0:
        text = f"{0:.{digits}f}"
    return text.replace("-", "\N{MINUS SIGN}")


def _digits(largest: float) -> int:
    """Decimal places for numbers up to this size, the same for every number in a figure."""
    return 0 if largest >= 100 else 1 if largest >= 10 else 2


NUMBER_LIKE = re.compile(r"[-+\u2212]?[\d.,]+\D{0,2}")


def _legend(style: FigureStyle, fig: Figure, ax, handles=None, labels=None, inside: bool = True) -> None:
    """
    A legend inside the axes when it's short, else under the figure in as many columns as fit
    (the figure grows by its lines, so the chart keeps its proportion).
    """
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    count = len(handles)
    if count == 0:
        return
    size = _tick_size()
    width = fig.get_size_inches()[0] * 72.0
    rc = matplotlib.rcParams
    entry = max(_text_width(label, size) for label in labels) + (
        rc["legend.handlelength"] + rc["legend.handletextpad"] + rc["legend.columnspacing"]) * size
    if inside and count <= 3 and entry <= 0.5 * width:
        ax.legend(handles, labels, loc="best")
        return
    columns = max(1, min(count, int((width - size) / entry)))
    lines_under = math.ceil(count / columns)
    if style.height is None:
        height = fig.get_size_inches()[1] + (lines_under * (1.0 + rc["legend.labelspacing"]) + 0.8) * size / 72.0
        fig.set_size_inches(fig.get_size_inches()[0], min(height, style.venue.max_height))
    # matplotlib fills a legend column by column: reorder so it reads across, then down
    across = [range(start, min(start + columns, count)) for start in range(0, count, columns)]
    order = [row[column] for column in range(columns) for row in across if column < len(row)]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside lower center", ncols=columns)


# ============= Heatmaps =============

def heatmap(
    style: FigureStyle,
    values: np.ndarray,
    row_labels: Optional[Sequence[str]] = None,
    column_labels: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
    xlabel: str = "",
    ylabel: str = "",
    value_label: str = "",
    diverging: bool = True,
    colormap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    annotations: Optional[Sequence[Sequence[str]]] = None,
    show_values: bool = False,
    square: bool = False,
    show_colorbar: bool = True,
    center: float = 0.0,
    outlined: Optional[Sequence[Sequence[int]]] = None,
    marked_columns: Optional[Sequence[int]] = None,
    references: Optional[Sequence[dict]] = None,
) -> Figure:
    """
    A grid of values as colored cells (effects by layer and position, a similarity matrix).

    Args:
        values: [rows, columns]; a NaN cell is left gray
        row_labels, column_labels: A label per row and column (thinned to what fits)
        diverging: Color around the center (red above, blue below) rather than from low to high
        colormap: Matplotlib colormap (RdBu_r when diverging, else viridis)
        vmin, vmax: The color scale's ends (the data's when None; a diverging scale is symmetric
            about its center)
        annotations: [rows][columns] a line written in each cell, when the cells are large enough
        show_values: Write each cell's value instead
        square: Square cells (a matrix over the same things both ways)
        center: What a diverging scale turns about (0; or chance, for a score)
        outlined: [row, column] cells drawn with an outline (a row's largest, the diagonal)
        marked_columns: Columns marked above the grid (the positions where two prompts differ)
        references: {"label", "value", "axis"} lines between cells: before row `value` (axis "y")
            or column `value` (axis "x")

    Returns:
        Matplotlib figure
    """
    values = np.asarray(values, dtype=float)
    rows, cols = values.shape
    proportion = 0.9 if square else min(max(0.26 + 0.6 * rows / cols, 0.42), 1.25)
    # A square matrix keeps its shape at any width; other grids gain height slowly past a column
    tall = 0.9 * style.width if square else style.figsize(proportion)[1]
    named = row_labels is not None and not all(str(label).lstrip("-").isdigit() for label in row_labels)
    if named and rows <= 48 and not square:
        # Layers can be thinned to every other; names (features, datasets) can't
        tall = max(tall, rows * 1.3 * style.venue.tick_size / 0.6 / 72.0)
    fig, ax = _figure(style, proportion, tall=tall)
    room = _room(fig)

    cmap = matplotlib.colormaps[colormap or ("RdBu_r" if diverging else "viridis")].copy()
    cmap.set_bad(MISSING)
    finite = values[np.isfinite(values)]
    if diverging:
        limit = max(abs((vmin if vmin is not None else center) - center), abs((vmax if vmax is not None else center) - center))
        limit = limit or (float(np.abs(finite - center).max()) if finite.size else 0.0) or 1.0
        norm = mcolors.Normalize(vmin=center - limit, vmax=center + limit)
    else:
        low = vmin if vmin is not None else (min(0.0, float(finite.min())) if finite.size else 0.0)
        high = vmax if vmax is not None else (float(finite.max()) if finite.size else 1.0)
        norm = mcolors.Normalize(vmin=low, vmax=high if high > low else low + 1.0)
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, aspect="auto")
    if show_colorbar:
        _colorbar(fig, image, ax, value_label)

    if show_values:
        # As many decimals as fit, the same in every cell; none at all rather than a cut number
        for digits in range(_digits(max(abs(norm.vmin), abs(norm.vmax))), -1, -1):
            numbers = [["" if not np.isfinite(v) else _number(v, digits) for v in row] for row in values]
            if _cell_text(ax, image, numbers, room, whole=True):
                break
    elif annotations is not None:
        numeric = all(NUMBER_LIKE.fullmatch(text) for row in annotations for text in row if text)
        _cell_text(ax, image, annotations, room, whole=numeric)

    line = matplotlib.rcParams["axes.linewidth"]
    for row, column in outlined or []:
        ax.add_patch(Rectangle((column - 0.5, row - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=1.3 * line, zorder=3))
    for reference in references or []:
        along_x = reference.get("axis") == "x"
        at = float(reference["value"]) - 0.5
        (ax.axvline if along_x else ax.axhline)(at, color=INK, linestyle=DASHES[1], linewidth=line, zorder=3)
        if reference.get("label"):
            where = dict(xy=(at, 0), xycoords=("data", "axes fraction"), xytext=(2, -2), va="top", ha="left") if along_x else dict(
                xy=(1, at), xycoords=("axes fraction", "data"), xytext=(-2, -2), va="top", ha="right")
            ax.annotate(plain(reference["label"]), textcoords="offset points", fontsize=max(_tick_size() - 1.0, 5.0), **where)
    if marked_columns:
        # Tick labels of an axis along the top, so the layout (and a title) keeps clear of them
        top = ax.secondary_xaxis("top")
        top.set_xticks(sorted(set(marked_columns)))
        top.set_xticklabels([MARK] * len(set(marked_columns)), fontsize=0.75 * _tick_size())
        top.tick_params(length=0, pad=1.0)
        for spine in top.spines.values():
            spine.set_visible(False)

    width, height = fig.get_size_inches()
    if column_labels is not None:
        _column_ticks(ax, column_labels, room[0], spare=0.4 * height * 72.0)
    if row_labels is not None:
        _row_ticks(ax, row_labels, room[1], spare=0.32 * width * 72.0)
    _labels(fig, ax, xlabel, ylabel)
    _boxed(ax)
    _title(style, fig, ax, title)
    if square:
        _squared(style, fig, ax, rows / cols)
    return fig


def attention_grid(
    style: FigureStyle,
    matrices: np.ndarray,
    heads: Sequence[int],
    tokens: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
    colormap: str = "inferno",
    columns: int = 4,
) -> Figure:
    """
    A layer's heads as small attention maps on one color scale, within the figure's width.

    Args:
        matrices: [heads, seq, seq] attention weights
        heads: The heads shown, in order
        tokens: Token labels (drawn on the outer panels when they fit)
        columns: Panels per row

    Returns:
        Matplotlib figure
    """
    matrices = np.asarray(matrices, dtype=float)
    count = len(heads)
    columns = max(1, min(columns, count))
    rows = math.ceil(count / columns)
    width = style.width
    panel = width * 0.93 / columns
    height = style.height or min(rows * panel * 1.12 + 0.35, style.venue.max_height)
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    axes = np.atleast_2d(fig.subplots(rows, columns, squeeze=False))

    seq = matrices.shape[-1]
    size = _tick_size()
    labelled = tokens is not None and panel * 72.0 * 0.8 / seq >= 1.1 * (size - 1.0)
    peak = float(matrices[list(heads)].max()) or 1.0
    image = None
    for index, head in enumerate(heads):
        ax = axes[index // columns, index % columns]
        image = ax.imshow(matrices[head], cmap=colormap, vmin=0.0, vmax=peak, aspect="equal")
        ax.set_title(f"Head {head}", fontsize=matplotlib.rcParams["axes.labelsize"], pad=2.0 * style.scale)
        _boxed(ax)
        ax.set_xticks([])
        ax.set_yticks([])
        if labelled and index % columns == 0:
            ax.set_yticks(range(seq))
            ax.set_yticklabels([figure_text(t, 6) for t in tokens], fontsize=size - 1.0)
        if labelled and index // columns == rows - 1:
            ax.set_xticks(range(seq))
            ax.set_xticklabels([figure_text(t, 6) for t in tokens], fontsize=size - 1.0, rotation=90)
    for index in range(count, rows * columns):
        axes[index // columns, index % columns].axis("off")
    bar = fig.colorbar(image, ax=axes, pad=0.015, fraction=0.03, aspect=30)
    bar.set_label("Attention weight")
    bar.outline.set_linewidth(matplotlib.rcParams["axes.linewidth"])
    _title(style, fig, None, title)
    return fig


def logit_lens(
    style: FigureStyle,
    probabilities: np.ndarray,
    top_tokens: Optional[Sequence[Sequence[str]]] = None,
    row_labels: Optional[Sequence[str]] = None,
    position_labels: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
    colorbar_label: str = "Probability",
    colormap: str = "inferno",
    show_colorbar: bool = True,
) -> Figure:
    """
    The logit lens: layers by positions, each cell colored by a token's probability.

    Args:
        probabilities: [rows, positions] the probability each cell is colored by
        top_tokens: [rows][positions] each cell's top token, written in it when the cells are large enough
        row_labels: A label per row (the embeddings, then each layer)
        position_labels: A label per position

    Returns:
        Matplotlib figure
    """
    probabilities = np.asarray(probabilities, dtype=float)
    rows, positions = probabilities.shape
    fig, ax = _figure(style, min(max(0.2 + 0.07 * rows, 0.5), 1.3))
    room = _room(fig)
    image = ax.imshow(probabilities, cmap=colormap, vmin=0.0, vmax=1.0, aspect="auto")
    if show_colorbar:
        _colorbar(fig, image, ax, colorbar_label)
    if top_tokens is not None:
        _cell_text(ax, image, top_tokens, room)
    if row_labels:
        _row_ticks(ax, row_labels, room[1])
    if position_labels:
        _column_ticks(ax, position_labels, room[0], limit=10)
    ax.set_xlabel("Position")
    ax.set_ylabel("Residual stream after")
    _boxed(ax)
    _title(style, fig, ax, title)
    return fig


def logit_attribution(
    style: FigureStyle,
    embed: float,
    attn: np.ndarray,
    mlp: np.ndarray,
    heads: np.ndarray,
    title: Optional[str] = None,
) -> Figure:
    """
    One position's logit attribution: each layer's attention and MLP as bars, and every head as a grid.

    Args:
        embed: The embeddings' share of the logit
        attn, mlp: [layers] each layer's attention and MLP share
        heads: [layers, heads] each head's share

    Returns:
        Matplotlib figure
    """
    attn, mlp, heads = np.asarray(attn, dtype=float), np.asarray(mlp, dtype=float), np.asarray(heads, dtype=float)
    layers, head_count = heads.shape
    fig, (bars_ax, grid) = _figure(style, 1.05, 2.4, nrows=2, ncols=1, gridspec_kw={"height_ratios": [1, 1.25]})
    room = _room(fig, share_y=0.36)
    size = _tick_size()

    x = np.arange(layers)
    bars_ax.bar([-1], [embed], width=0.8, color=MUTED, label="Embeddings")
    bars_ax.bar(x - 0.2, attn, width=0.4, color=PALETTE[0], label="Attention")
    bars_ax.bar(x + 0.2, mlp, width=0.4, color=PALETTE[1], label="MLP", hatch="////", edgecolor="white", linewidth=0)
    bars_ax.axhline(0, color=INK, linewidth=matplotlib.rcParams["axes.linewidth"])
    step = _every(layers, room[0], 2.2 * size)
    # When layers are thinned, the first one named stands clear of "Emb"
    ticks = list(range(0 if step == 1 else 1, layers, step))
    bars_ax.set_xticks([-1] + ticks)
    bars_ax.set_xticklabels(["Emb"] + [str(i) for i in ticks])
    bars_ax.set_xlim(-1.8, layers - 0.2)
    bars_ax.set_xlabel("Layer")
    bars_ax.set_ylabel("Logit contribution")
    # Just above the bars and part of their axes, so the layout stacks a title over it
    bars_ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
    _title(style, fig, None, title)

    limit = float(np.abs(heads).max()) or 1.0
    image = grid.imshow(heads, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    _colorbar(fig, image, grid, "Logit contribution")
    head_step = _every(head_count, room[0], 2.2 * size)
    grid.set_xticks(range(0, head_count, head_step))
    grid.set_xticklabels([str(i) for i in range(0, head_count, head_step)])
    row_step = _every(layers, room[1], 1.2 * size)
    grid.set_yticks(range(0, layers, row_step))
    grid.set_yticklabels([str(i) for i in range(0, layers, row_step)])
    grid.set_xlabel("Head")
    grid.set_ylabel("Layer")
    _boxed(grid)
    return fig


# ============= Points, bars and lines =============

def scatter(
    style: FigureStyle,
    groups: Sequence[dict],
    title: Optional[str] = None,
    xlabel: str = "",
    ylabel: str = "",
    zlabel: str = "",
    identity: bool = False,
    zero_lines: bool = False,
    equal: bool = False,
    note: Optional[str] = None,
    value_label: str = "",
    colormap: str = "viridis",
    segments: Optional[Sequence[Sequence[float]]] = None,
    elev: float = 22.0,
    azim: float = -58.0,
    show_colorbar: bool = True,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> Figure:
    """
    Points in the plane (or in space, when they have a z), in groups told apart by color and marker.

    Args:
        groups: per group, {"label", "x", "y", "z", "errors" (each y's standard error), "labels"
            (a name written by each point), "values" (a number per point, shown as its color),
            "slot" (which color and marker; the next unless given, so two groups can share one),
            "hollow" (rings), "faint" (small and pale: the examples behind their means), "muted"
            (gray: a control or a background set), "points" (False draws no markers: a curve),
            "connect" (join the points in order), "closed" (and back to the first), "dash" (the
            joining line's: "dashed" or "dotted")}
        identity: Draw the line where x equals y, on square axes with the same range both ways
        zero_lines: Draw the axes through zero
        equal: One unit is as long along x as along y (a projection)
        note: A line written in the corner (a rank correlation, say)
        value_label: The colorbar's title when points carry values
        segments: [x1, y1, x2, y2] gray lines between points (each value in one run and the other)
        elev, azim: The view of points in space, in degrees
        show_colorbar: Draw the scale of the points' values (off when the points are named instead)
        vmin, vmax: The ends of that scale (the values' own unless given; a cycle of k values runs
            from 0 to k, so its last doesn't take its first's color)

    Returns:
        Matplotlib figure
    """
    spatial = any(group.get("z") is not None for group in groups)
    if spatial:
        fig = Figure(figsize=style.figsize(0.86, 2.2), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(projection="3d")
        ax.view_init(elev=elev, azim=azim)
        # Axis titles in space sit well outside the box: draw it small enough to keep them on the page
        zoom = min(max(0.6 + 0.04 * style.width / style.scale, 0.7), 0.84)
        ax.set_box_aspect(None, zoom=zoom)
        ax.locator_params(nbins=4)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.labelpad = -1.0 * style.scale
        if abs(elev) > 65:
            # Seen from above (or below), the upright axis is a point and its numbers a pile
            ax.set_zticklabels([])
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color("white")
            axis.pane.set_edgecolor(FAINT)
            axis._axinfo["grid"]["color"] = FAINT
            axis._axinfo["grid"]["linewidth"] = matplotlib.rcParams["grid.linewidth"]
    else:
        fig, ax = _figure(style, 0.9 if (identity or equal) else 0.72)
    line = matplotlib.rcParams["axes.linewidth"]
    side = matplotlib.rcParams["lines.markersize"]
    every_x = np.concatenate([np.asarray(g["x"], dtype=float) for g in groups])
    every_y = np.concatenate([np.asarray(g["y"], dtype=float) for g in groups])
    total = sum(len(g["x"]) for g in groups)
    vector_heavy = total > 3000
    # A crowd is drawn smaller, however its points are grouped
    crowd = min(1.0, max(400.0 / max(total, 1), 0.06)) ** 0.75
    labelled = [g for g in groups if g.get("labels") is not None and len(g["x"]) <= 60]
    center = None
    if labelled:
        center = (float(np.mean(np.concatenate([np.asarray(g["x"], dtype=float) for g in labelled]))),
                  float(np.mean(np.concatenate([np.asarray(g["y"], dtype=float) for g in labelled]))))
    handles: list = []
    entries: list[str] = []

    if identity and not spatial:
        low = float(min(np.nanmin(every_x), np.nanmin(every_y), 0.0))
        high = float(max(np.nanmax(every_x), np.nanmax(every_y), 0.0))
        pad = 0.06 * ((high - low) or 1.0)
        ax.plot([low - pad, high + pad], [low - pad, high + pad], color=MUTED, linestyle=DASHES[1], linewidth=line, zorder=1)
        ax.set_xlim(low - pad, high + pad)
        ax.set_ylim(low - pad, high + pad)
        ax.set_box_aspect(1)
    if (zero_lines or identity) and not spatial:
        ax.axhline(0, color=FAINT, linewidth=line, zorder=0)
        ax.axvline(0, color=FAINT, linewidth=line, zorder=0)
    if equal and not spatial:
        ax.set_aspect("equal", adjustable="datalim")
    for x1, y1, x2, y2 in ([] if spatial else segments or []):
        ax.plot([x1, x2], [y1, y2], color=FAINT, linewidth=line, zorder=1)

    valued = [np.asarray(g["values"], dtype=float) for g in groups if g.get("values") is not None]
    norm = None
    if valued:
        every = np.concatenate(valued)
        every = every[np.isfinite(every)]
        low, high = (float(every.min()), float(every.max())) if every.size else (0.0, 1.0)
        low, high = (vmin if vmin is not None else low), (vmax if vmax is not None else high)
        norm = mcolors.Normalize(vmin=low, vmax=high if high > low else low + 1.0)

    colored = None
    auto = 0
    named = 0
    for group in groups:
        where = [np.asarray(group["x"], dtype=float), np.asarray(group["y"], dtype=float)]
        if spatial:
            z = group.get("z")
            where.append(np.asarray(z, dtype=float) if z is not None else np.zeros(len(where[0])))
        count = len(where[0])
        muted, faint, hollow = bool(group.get("muted")), bool(group.get("faint")), bool(group.get("hollow"))
        slot = group.get("slot")
        if slot is None and not muted:
            slot, auto = auto, auto + 1
        color = MUTED if muted else PALETTE[int(slot) % len(PALETTE)]
        marker = "o" if (muted or faint) else MARKERS[int(slot) % len(MARKERS)]
        dense = total > 400
        label = plain(group.get("label")) or None
        named += label is not None
        drawn = group.get("points", True)
        joined = bool(group.get("connect")) and count > 1
        dash = {"dashed": DASHES[1], "dotted": DASHES[2]}.get(group.get("dash"), "-")
        valued = group.get("values") is not None
        if label is not None:
            # The entry shows what was drawn: the line with its dash, the marker (in ink when its color is a value's)
            shade = INK if (valued and not muted) else color
            handles.append(Line2D(
                [], [], color=color, linestyle=dash if joined else "none", linewidth=(2.0 if not drawn else 1.2) * line,
                marker=marker if drawn else None, markersize=side * (0.75 if faint else 1.0),
                markerfacecolor="none" if hollow else shade, markeredgecolor=shade,
                markeredgewidth=1.1 * line if hollow else 0.0, alpha=0.55 if (faint and not valued) else 1.0,
            ))
            entries.append(label)

        if joined:
            path = [np.append(axis, axis[0]) for axis in where] if group.get("closed") else where
            ax.plot(*path, color=color, linewidth=(2.0 if not drawn else 1.2) * line, linestyle=dash,
                    alpha=1.0 if not drawn else 0.75, zorder=2)
        if group.get("errors") is not None and not spatial:
            ax.errorbar(where[0], where[1], yerr=np.asarray(group["errors"], dtype=float), fmt="none", ecolor=color,
                        alpha=0.5, linewidth=line, capsize=0, zorder=2)
        if drawn:
            area = side * side * (0.3 if faint else 1.0) * (crowd if count > 60 else 1.0)
            if valued:
                colored = ax.scatter(*where, s=area, c=np.asarray(group["values"], dtype=float), cmap=colormap, norm=norm,
                                     marker=marker, linewidths=0, alpha=0.5 if faint else 1.0, zorder=3,
                                     rasterized=vector_heavy)
            elif hollow:
                ax.scatter(*where, s=area, facecolors="none", edgecolors=color, marker=marker, linewidths=1.1 * line,
                           zorder=3, rasterized=vector_heavy)
            else:
                pale = muted or faint or (dense and count > 60)
                ax.scatter(*where, s=area, color=color, marker=marker, alpha=0.28 if faint else 0.6 if pale else 1.0,
                           edgecolors="none" if pale else "white", linewidths=0 if pale else 0.3 * style.scale,
                           zorder=2 if pale else 3, rasterized=vector_heavy)
        names = group.get("labels")
        if names is not None and count <= 60:
            size = max(_tick_size() - 1.0, 5.0)
            offset = 0.55 * side + 1.0
            for index, name in enumerate(names):
                if not name:
                    continue
                if spatial:
                    ax.text(where[0][index], where[1][index], where[2][index], " " + figure_text(str(name), 12), fontsize=size, zorder=4)
                else:
                    # Away from the middle of the named points, so a ring's names stand outside it
                    right = where[0][index] >= center[0]
                    above = where[1][index] >= center[1]
                    ax.annotate(figure_text(str(name), 12), (where[0][index], where[1][index]),
                                xytext=(offset if right else -offset, offset if above else -offset), textcoords="offset points",
                                ha="left" if right else "right", va="bottom" if above else "top", fontsize=size, zorder=4)

    if colored is not None and show_colorbar:
        if spatial:
            bar = fig.colorbar(colored, ax=ax, pad=0.12, fraction=0.05, shrink=0.7, aspect=22)
            bar.set_label(plain(value_label))
            bar.outline.set_linewidth(line)
        else:
            _colorbar(fig, colored, ax, value_label)
    if note:
        if spatial:
            ax.text2D(0.03, 0.97, plain(note), transform=ax.transAxes, ha="left", va="top")
        else:
            ax.text(0.03, 0.97, plain(note), transform=ax.transAxes, ha="left", va="top")
    _labels(fig, ax, xlabel, ylabel)
    if spatial:
        ax.set_zlabel(plain(zlabel))
        ax.tick_params(pad=0.5 * style.scale)
    if labelled and not spatial and not identity:
        # Room inside the axes for the names that stand outside their points
        ax.margins(0.12)
    if spatial and equal:
        # Equal units along the three axes; setting that draws the box at full size again, so shrink it back
        ax.set_aspect("equal")
        ax.set_box_aspect(ax._box_aspect, zoom=zoom)
    if named and (named > 1 or len(groups) > 1):
        _legend(style, fig, ax, handles, entries)
    _title(style, fig, ax, title)
    return fig


def bars(
    style: FigureStyle,
    bars: Sequence[dict],
    title: Optional[str] = None,
    xlabel: str = "",
    ylabel: str = "",
    baseline: Optional[float] = None,
    baseline_label: str = "Baseline",
    horizontal: bool = False,
    show_values: bool = False,
    value_min: Optional[float] = None,
    value_max: Optional[float] = None,
) -> Figure:
    """
    Bars with their errors, in one or several series.

    Args:
        bars: {"label", "value", "error" (standard error), "marks" (values drawn as ticks over the
            bar: each random set's, say), "series" (bars with the same label and different series
            stand side by side, a color and a legend entry per series), "muted" (gray: a control)}
        baseline: A value drawn as a dashed line across the bars
        horizontal: Bars run left to right, the first at the top (ranked features, long labels).
            xlabel then titles the values; ylabel titles the bars (given alone, it titles the values)
        show_values: Write each bar's value at its end
        value_min, value_max: The value axis's ends (the data's unless given)

    Returns:
        Matplotlib figure
    """
    series = list(dict.fromkeys(bar.get("series") for bar in bars))
    grouped = series != [None]
    # Grouped bars share a place by label; otherwise each bar has its own, same label or not
    labels = list(dict.fromkeys(str(bar["label"]) for bar in bars)) if grouped else [str(bar["label"]) for bar in bars]
    count = len(labels)
    # Ranked bars are as tall as there are bars, whatever the width
    tall = (count * 1.75 + 5.5) * style.venue.tick_size / 72.0 if horizontal else None
    fig, ax = _figure(style, 0.66, tall=tall)
    digits = _digits(max((abs(float(bar["value"])) for bar in bars), default=0.0))
    room = _room(fig)
    line = matplotlib.rcParams["axes.linewidth"]
    width = 0.8 / len(series)

    for s, name in enumerate(series):
        for place, bar in enumerate(bars):
            if bar.get("series") != name:
                continue
            at = (labels.index(str(bar["label"])) if grouped else place) + (s - (len(series) - 1) / 2) * width
            color = MUTED if bar.get("muted") else PALETTE[s % len(PALETTE)]
            value, error = float(bar["value"]), bar.get("error")
            if horizontal:
                ax.barh(at, value, height=width, color=color, edgecolor="white", linewidth=0.4 * line)
                if error:
                    ax.errorbar(value, at, xerr=error, fmt="none", ecolor=INK, linewidth=line)
            else:
                ax.bar(at, value, width=width, color=color, edgecolor="white", linewidth=0.4 * line)
                if error:
                    ax.errorbar(at, value, yerr=error, fmt="none", ecolor=INK, linewidth=line)
            marks = bar.get("marks") or []
            if marks:
                reach = 0.36 * width
                segments = ([[m, m], [at - reach, at + reach]] for m in marks) if horizontal else ([[at - reach, at + reach], [m, m]] for m in marks)
                for xs, ys in segments:
                    ax.plot(xs, ys, color=INK, linewidth=line, zorder=3)
            if show_values:
                text = _number(value, digits)
                away = 1.5 * style.scale * (1 if value >= 0 else -1)
                small = max(_tick_size() - 1.0, 5.0)
                if horizontal:
                    ax.annotate(text, (value, at), xytext=(away, 0), textcoords="offset points", fontsize=small,
                                va="center", ha="left" if value >= 0 else "right")
                else:
                    ax.annotate(text, (at, value), xytext=(0, away), textcoords="offset points", fontsize=small,
                                ha="center", va="bottom" if value >= 0 else "top")

    (ax.axvline if horizontal else ax.axhline)(0, color=INK, linewidth=line)
    if show_values:
        # The numbers stand past the bars' ends: keep them inside the axes, clear of the tick labels
        ax.margins(**({"x": 0.16} if horizontal else {"y": 0.12}))
    handles = [Rectangle((0, 0), 1, 1, color=PALETTE[s % len(PALETTE)]) for s in range(len(series))] if grouped else []
    names = [plain(str(name)) for name in series] if grouped else []
    if baseline is not None:
        (ax.axvline if horizontal else ax.axhline)(baseline, color=MUTED, linestyle=DASHES[1], linewidth=line)
        handles.append(Line2D([], [], color=MUTED, linestyle=DASHES[1], linewidth=line))
        names.append(plain(baseline_label))
    if handles:
        _legend(style, fig, ax, handles, names)

    texts = [figure_text(label, 28 if horizontal else 18) for label in labels]
    if horizontal:
        ax.set_yticks(range(count))
        ax.set_yticklabels(texts)
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0)
        _labels(fig, ax, xlabel or ylabel, ylabel if xlabel else "")
        if value_min is not None or value_max is not None:
            ax.set_xlim(left=value_min, right=value_max)
    else:
        ax.set_xticks(range(count))
        longest = max((len(text) for text in texts), default=1)
        if room[0] / max(count, 1) >= (0.5 * longest + 0.8) * _tick_size():
            ax.set_xticklabels(texts)
        else:
            ax.set_xticklabels(texts, rotation=30, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=0)
        _labels(fig, ax, xlabel, ylabel)
        if value_min is not None or value_max is not None:
            ax.set_ylim(bottom=value_min, top=value_max)
    _title(style, fig, ax, title)
    return fig


def _log_axis(axis, low: float, high: float) -> None:
    """A logarithmic axis: numbers written plainly while they're of a readable size, with 1, 2 and 5 of each decade ticked when it spans under three."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    if not (low > 0 and high > low):
        return
    if high / low < 1000:
        axis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
        axis.set_minor_formatter(NullFormatter())
    if low >= 1e-3 and high <= 1e5:
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))


# Dashes of the lines drawn across a chart (at a y) and down it (at an x), in the order they're given
ACROSS = ((0, (1, 1)), (0, (1, 2.6)), (0, (3, 1.2, 1, 1.2, 1, 1.2)))
DOWN = ((0, (4, 1.2, 1, 1.2)), (0, (7, 1.6, 1, 1.6)))


def _reference_lines(ax, references: Optional[Sequence[dict]], line: float) -> None:
    """Values drawn as lines across a chart (along y unless a reference names the x axis), each with a dash of its own."""
    across = down = 0
    for reference in references or []:
        if reference.get("axis") == "x":
            draw, dash, down = ax.axvline, DOWN[down % len(DOWN)], down + 1
        else:
            draw, dash, across = ax.axhline, ACROSS[across % len(ACROSS)], across + 1
        draw(float(reference["value"]), color=MUTED, linestyle=dash, linewidth=line,
             label=plain(reference.get("label")) or None, zorder=1)


def _reference_lines(ax, references: Optional[Sequence[dict]], line: float) -> None:
    """Values drawn as lines across a chart: along y unless a reference names the x axis."""
    for reference in references or []:
        down = reference.get("axis") == "x"
        (ax.axvline if down else ax.axhline)(float(reference["value"]), color=MUTED, linestyle=DASHES[3 if down else 2],
                                             linewidth=line, label=plain(reference.get("label")) or None, zorder=1)


def lines(
    style: FigureStyle,
    series: Sequence[dict],
    x: Optional[Sequence[float]] = None,
    x_labels: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
    xlabel: str = "",
    ylabel: str = "",
    references: Optional[Sequence[dict]] = None,
    log_x: bool = False,
    log_y: bool = False,
    y_min: Optional[float] = None,
    y_max: Optional[float] = None,
) -> Figure:
    """
    Lines over the same points (layers, usually; or steps, or a steering strength).

    Args:
        series: per line, {"label", "values" (None leaves a gap), "style", "slot" (which color and
            marker; the next unless given, so two lines can share one), "dash" ("dashed" or
            "dotted": the same thing measured another way, with open markers), "lower" and "upper"
            (a band around the line), "errors" (a band of that much either side)}: a "solid"
            line is a series of its own; a "faint" one takes the last solid line's color, thinner
            (a part of it, such as one half of the data); a "dashed" one is a gray reference
        x: The points' positions along x (0, 1, 2… unless given)
        x_labels: Labels of the points (their positions unless given)
        references: {"label", "value", "axis"} drawn as gray dotted lines: across at a y (chance,
            a clean run), or down at an x when axis is "x" (the selected layer)
        log_x, log_y: Logarithmic axes
        y_min, y_max: The y axis's ends (the data's unless given)

    Returns:
        Matplotlib figure
    """
    fig, ax = _figure(style, 0.62)
    room = _room(fig, 0.8)
    line = matplotlib.rcParams["lines.linewidth"]
    count = len(series[0]["values"])
    at = np.asarray(x, dtype=float) if x is not None else np.arange(count, dtype=float)
    marked = count <= 40

    def numbers(values) -> np.ndarray:
        return np.array([np.nan if v is None else v for v in values], dtype=float)

    auto = 0
    last = 0
    for entry in series:
        values = numbers(entry["values"])
        kind = entry.get("style", "solid")
        label = plain(entry.get("label")) or None
        if kind == "dashed":
            ax.plot(at, values, color=MUTED, linestyle=DASHES[1], linewidth=0.5 * line, label=label, zorder=1)
            continue
        if kind == "faint":
            ax.plot(at, values, color=PALETTE[last % len(PALETTE)], alpha=0.5, linewidth=0.5 * line, label=label, zorder=2)
            continue
        slot = entry.get("slot")
        if slot is None:
            slot, auto = auto, auto + 1
        last = int(slot)
        color = PALETTE[last % len(PALETTE)]
        low, high = entry.get("lower"), entry.get("upper")
        if entry.get("errors") is not None:
            spread = numbers(entry["errors"])
            low, high = values - spread, values + spread
        if low is not None and high is not None:
            ax.fill_between(at, numbers(low), numbers(high), color=color, alpha=0.18, linewidth=0, zorder=1)
        dash = {"dashed": DASHES[1], "dotted": DASHES[2]}.get(entry.get("dash"))
        open_marker = dash is not None
        # Without markers to tell them apart (too many points), lines differ by dash as well as color
        style_of = dash or ("-" if marked else DASHES[last % len(DASHES)])
        ax.plot(at, values, color=color, linestyle=style_of, label=label, zorder=3,
                marker=MARKERS[last % len(MARKERS)] if marked else None,
                markerfacecolor="white" if open_marker else color,
                markeredgecolor=color, markeredgewidth=0.5 * line if open_marker else 0.0)
    _reference_lines(ax, references, 0.5 * line)

    if log_x:
        ax.set_xscale("log")
        _log_axis(ax.xaxis, float(np.nanmin(at)), float(np.nanmax(at)))
    if log_y:
        ax.set_yscale("log")
        drawn = np.concatenate([numbers(entry["values"]) for entry in series])
        drawn = drawn[np.isfinite(drawn) & (drawn > 0)]
        if drawn.size:
            _log_axis(ax.yaxis, float(drawn.min()), float(drawn.max()))
    if x_labels is not None:
        size = _tick_size()
        texts = [figure_text(label, 10) for label in x_labels]
        shown = [index for index, text in enumerate(texts) if text]
        longest = max((_text_width(texts[index], size) for index in shown), default=size)
        if x is None:
            ticks = shown[::_every(len(shown), room[0], longest + size)]
        else:
            # Points aren't evenly spaced: label one only when it's clear of the last one labelled
            scale = np.log10 if log_x else (lambda v: v)
            span = float(scale(np.nanmax(at)) - scale(np.nanmin(at))) or 1.0
            ticks, last = [], None
            for index in shown:
                place = float(scale(at[index]) - scale(np.nanmin(at))) / span * room[0]
                if last is None or place - last >= longest + 0.6 * size:
                    ticks.append(index)
                    last = place
        ax.set_xticks(at[ticks])
        ax.set_xticklabels([texts[i] for i in ticks])
        ax.minorticks_off()
    elif x is None:
        step = _every(count, room[0], 2.4 * _tick_size())
        ax.set_xticks(range(0, count, step))
    if y_min is not None or y_max is not None:
        ax.set_ylim(bottom=y_min, top=y_max)
    _labels(fig, ax, xlabel, ylabel)
    ax.grid(axis="y")
    if ax.get_legend_handles_labels()[0] and (len(series) > 1 or references):
        _legend(style, fig, ax)
    _title(style, fig, ax, title)
    return fig


def histogram(
    style: FigureStyle,
    edges: Sequence[float],
    series: Sequence[dict],
    title: Optional[str] = None,
    xlabel: str = "",
    ylabel: str = "Count",
    log_x: bool = False,
    log_y: bool = False,
    references: Optional[Sequence[dict]] = None,
) -> Figure:
    """
    Counts in bins, for one set or several laid over each other.

    Args:
        edges: The bins' edges (one more than there are bins)
        series: {"label", "counts"} per set
        references: {"label", "value", "axis"} drawn as dotted lines: down at an x when axis is
            "x" (a threshold, chance), else across at a count

    Returns:
        Matplotlib figure
    """
    fig, ax = _figure(style, 0.62)
    line = matplotlib.rcParams["axes.linewidth"]
    edges = np.asarray(edges, dtype=float)
    single = len(series) == 1
    for index, entry in enumerate(series):
        counts = np.asarray(entry["counts"], dtype=float)
        color = PALETTE[index % len(PALETTE)]
        ax.stairs(counts, edges, fill=True, color=color, alpha=1.0 if single else 0.35, linewidth=0)
        if not single:
            ax.stairs(np.where(counts > 0, counts, np.nan), edges, color=color, linewidth=1.5 * line,
                      linestyle=DASHES[index % len(DASHES)], label=plain(entry.get("label")) or None)
    _reference_lines(ax, references, line)
    if log_x:
        ax.set_xscale("log")
        _log_axis(ax.xaxis, float(edges[0]), float(edges[-1]))
    if log_y:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)
    _labels(fig, ax, xlabel, ylabel)
    if ax.get_legend_handles_labels()[0]:
        _legend(style, fig, ax)
    _title(style, fig, ax, title)
    return fig


# ============= Text colored by a value =============

def token_strip(
    style: FigureStyle,
    rows: Sequence[dict],
    title: Optional[str] = None,
    value_label: str = "",
    diverging: bool = False,
    colormap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> Figure:
    """
    Text set as running tokens, each on a ground colored by its value (a probe's score, a
    feature's activation), wrapped to the figure's width, with the scale underneath.

    Args:
        rows: {"label" (written before the text), "tokens", "values" (None leaves a token bare),
            "marked" (indices of tokens drawn with an outline)} per text
        diverging: Color around zero rather than from zero up
        colormap: Matplotlib colormap (RdBu_r when diverging, else Oranges)
        vmin, vmax: The color scale's ends (the data's when None; a diverging scale is symmetric)

    Returns:
        Matplotlib figure
    """
    from matplotlib.cm import ScalarMappable

    size = float(matplotlib.rcParams["axes.labelsize"])
    small = _tick_size()

    def shown(token: str) -> str:
        text = str(token).replace("\n", RETURN).replace("\t", ARROW).replace(" ", HARD_SPACE)
        return plain(text if text.strip(HARD_SPACE) else DOT * max(len(text), 1))

    def wide(text: str, at: float = size) -> float:
        return _text_width(text, at)

    finite = [float(v) for row in rows for v in row["values"] if v is not None and math.isfinite(v)]
    if diverging:
        limit = max(abs(vmin or 0.0), abs(vmax or 0.0)) or max((abs(v) for v in finite), default=0.0) or 1.0
        norm = mcolors.Normalize(vmin=-limit, vmax=limit)
    else:
        low = vmin if vmin is not None else min(0.0, min(finite, default=0.0))
        high = vmax if vmax is not None else max(finite, default=1.0)
        norm = mcolors.Normalize(vmin=low, vmax=high if high > low else low + 1.0)
    cmap = matplotlib.colormaps[colormap or ("RdBu_r" if diverging else "Oranges")]

    margin = 3.0
    total = style.width * 72.0
    labels = [plain(str(row["label"])) if row.get("label") else "" for row in rows]
    gutter = min(max((wide(label, small) for label in labels), default=0.0), 0.3 * total)
    left = margin + (gutter + 0.8 * size if gutter else 0.0)
    inner = 0.22 * size
    line_height = 1.72 * size
    row_gap = 0.6 * size
    title_size = float(matplotlib.rcParams["axes.titlesize"])
    title_lines = _wrapped(style.title(title), total - 2 * margin, title_size) if style.title(title) else []
    head = (len(title_lines) * 1.25 + 0.45) * title_size if title_lines else margin
    foot = 4.6 * small + margin

    # Lay the tokens out as (x, line, text, value, marked), and note each text's first line
    placed: list[tuple[float, int, str, Optional[float], bool]] = []
    starts: list[int] = []
    line = 0
    for row in rows:
        starts.append(line)
        x = left
        marks = set(row.get("marked") or [])
        for index, (token, value) in enumerate(zip(row["tokens"], row["values"])):
            text = shown(token)
            width = wide(text) + 2 * inner
            if x > left and x + width > total - margin:
                line, x = line + 1, left
            placed.append((x, line, text, None if value is None or not math.isfinite(value) else float(value), index in marks))
            x += width
            if "\n" in str(token):
                line, x = line + 1, left
        line += 1
    def gaps_before(text_line: int) -> float:
        """The space between texts above a line."""
        return row_gap * max(index for index, first in enumerate(starts) if first <= text_line)

    most = (style.height or style.venue.max_height) * 72.0
    content = line * line_height + gaps_before(line - 1)
    fits = line
    if style.height is not None or head + content + foot > most:
        # As many lines as the page holds, the last of them kept for the mark that says there's more
        room = (style.height * 72.0 if style.height is not None else most) - head - foot
        fits = max((count for count in range(1, line + 1) if count * line_height + gaps_before(count - 1) <= room), default=1)
        if fits < line:
            fits = max(fits - 1, 1)
            content = (fits + 1) * line_height + gaps_before(fits - 1)
    height = style.height * 72.0 if style.height is not None else min(max(head + content + foot, 72.0), most)

    fig = Figure(figsize=(style.width, height / 72.0))
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, total)
    ax.set_ylim(height, 0.0)
    ax.axis("off")

    def top_of(text_line: int) -> float:
        return head + text_line * line_height + gaps_before(min(text_line, line - 1))

    for x, text_line, text, value, outlined in placed:
        if text_line >= fits:
            continue
        top = top_of(text_line)
        ink = INK
        if value is not None:
            ground = cmap(norm(value))
            ax.add_patch(Rectangle((x, top + 0.12 * size), wide(text) + 2 * inner, 1.42 * size, facecolor=ground, edgecolor="none"))
            ink = _ink_on(ground)
        if outlined:
            ax.add_patch(Rectangle((x, top + 0.12 * size), wide(text) + 2 * inner, 1.42 * size, fill=False, edgecolor=INK,
                                   linewidth=matplotlib.rcParams["axes.linewidth"], zorder=3))
        ax.text(x + inner, top + 1.18 * size, text, fontsize=size, color=ink, ha="left", va="baseline")
    if line > fits:
        # More text than the page holds: say so on a line of its own where it stops
        ax.text(left, head + fits * line_height + gaps_before(fits - 1) + 1.18 * size, ELLIPSIS, fontsize=size, ha="left", va="baseline")
    for label, first in zip(labels, starts):
        if label and first < fits:
            ax.text(margin + gutter, top_of(first) + 1.18 * size, label, fontsize=small, color=MUTED, ha="right", va="baseline")
    if title_lines:
        ax.text(total / 2.0, margin, "\n".join(title_lines), fontsize=title_size, ha="center", va="top", linespacing=1.25)

    bar_width = min(0.6 * total, 3.2 * 72.0)
    bar_axes = fig.add_axes([(total - bar_width) / 2.0 / total, (foot - 1.4 * small) / height, bar_width / total, 0.7 * small / height])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=bar_axes, orientation="horizontal")
    bar.set_label(plain(value_label), labelpad=1.5 * style.scale)
    bar.outline.set_linewidth(matplotlib.rcParams["axes.linewidth"])
    bar.ax.tick_params(length=matplotlib.rcParams["xtick.major.size"])
    return fig


# ============= Attribution graphs =============

def circuit_graph(
    style: FigureStyle,
    tokens: Sequence[str],
    num_layers: int,
    target: str,
    nodes: Sequence[dict],
    edges: Sequence[Sequence[float]],
    title: Optional[str] = None,
) -> Figure:
    """
    An attribution graph: token positions across, layers up (the embeddings at the bottom, the
    target at the top).

    Args:
        tokens: The prompt's tokens, by position
        num_layers: The model's layers
        target: The target token
        nodes: {"kind": "feature" | "error" | "token" | "logit", "layer", "position",
            "influence", "support", "pinned"} per node
        edges: [source index, target index, direct effect, share of the target's
            attribution] per edge, into nodes

    Returns:
        Matplotlib figure
    """
    positions = max(len(tokens), 1)
    fig, ax = _figure(style, min(max(0.34 + 0.034 * (num_layers + 2), 0.6), 1.3), 2.0)
    room = _room(fig, 0.86, 0.62)
    line = matplotlib.rcParams["axes.linewidth"]

    # Where each node sits: a cell's nodes side by side, the most influential first
    cells: dict[tuple[int, int], list[int]] = {}
    for index, node in enumerate(nodes):
        if node["kind"] in ("feature", "error"):
            cells.setdefault((int(node["layer"]), int(node["position"])), []).append(index)
    per_line = 6
    rows = max((math.ceil(len(members) / per_line) for members in cells.values()), default=1)
    side = max(min(4.2 * style.scale, 0.115 * room[0] / positions, 0.7 * room[1] / ((num_layers + 2) * rows)), 0.8)
    xy: dict[int, tuple[float, float]] = {}
    for (layer, position), members in cells.items():
        members.sort(key=lambda i: -nodes[i].get("influence", 0.0))
        for k, index in enumerate(members):
            column, row = k % per_line, k // per_line
            count = min(per_line, len(members) - row * per_line)
            xy[index] = (position + (column - (count - 1) / 2) * 0.13, layer + 1 - (row - (rows - 1) / 2) * (0.8 / rows))
    for index, node in enumerate(nodes):
        if node["kind"] == "token":
            xy[index] = (int(node["position"]), 0.0)
        elif node["kind"] == "logit":
            xy[index] = (positions - 1, num_layers + 1.0)

    top_share = max((edge[3] for edge in edges), default=1.0) or 1.0
    for source, target_index, weight, share in edges:
        start, end = xy.get(int(source)), xy.get(int(target_index))
        if start is None or end is None:
            continue
        strength = math.sqrt(max(share, 0.0) / top_share)
        ax.plot([start[0], end[0]], [start[1], end[1]], color=RAISES if weight >= 0 else LOWERS,
                linewidth=style.stroke((0.5 + 2.0 * strength) * line), alpha=0.18 + 0.6 * strength, zorder=1,
                solid_capstyle="round")

    top_influence = max((n.get("influence", 0.0) for n in nodes if n["kind"] in ("feature", "error")), default=1.0) or 1.0
    for index, node in enumerate(nodes):
        if index not in xy or node["kind"] not in ("feature", "error"):
            continue
        x, y = xy[index]
        strength = math.sqrt(max(node.get("influence", 0.0), 0.0) / top_influence)
        if node["kind"] == "feature":
            ax.scatter([x], [y], marker="s", s=side * side, color=RAISES if node.get("support", 0.0) >= 0 else LOWERS,
                       alpha=0.25 + 0.75 * strength, linewidths=0, zorder=3)
        else:
            ax.scatter([x], [y], marker="s", s=side * side, facecolors="white", edgecolors=MUTED, linewidths=line, zorder=2)
        if node.get("pinned"):
            ax.scatter([x], [y], marker="s", s=(side * 1.7) ** 2, facecolors="none", edgecolors="black", linewidths=1.2 * line, zorder=4)

    ax.text(positions - 1, num_layers + 1.0, figure_text(target, 12), ha="center", va="center", color="white",
            bbox=dict(boxstyle="square,pad=0.3", facecolor="black", edgecolor="black"), zorder=5)
    ax.set_xlim(-0.6, positions - 0.4)
    ax.set_ylim(-0.6, num_layers + 1.7)
    _column_ticks(ax, list(tokens), room[0])
    step = _every(num_layers, room[1], 1.3 * _tick_size())
    ticks = [0] + list(range(1, num_layers + 1, step)) + [num_layers + 1]
    ax.set_yticks(ticks)
    ax.set_yticklabels(["Emb"] + [f"L{t - 1}" for t in ticks[1:-1]] + ["Out"])
    ax.grid(axis="y")
    ax.set_xlabel("Token")
    ax.set_ylabel("Layer")
    mark = dict(marker="s", linestyle="none", markersize=min(side, 5.0 * style.scale))
    handles = [
        Line2D([], [], color=RAISES, **mark),
        Line2D([], [], color=LOWERS, **mark),
        Line2D([], [], markerfacecolor="white", markeredgecolor=MUTED, markeredgewidth=line, **mark),
        Line2D([], [], color=RAISES, linewidth=1.6 * line),
        Line2D([], [], color=LOWERS, linewidth=1.6 * line),
    ]
    names = ["Feature: supports", "Feature: opposes", "Error node", "Edge: raises", "Edge: lowers"]
    if any(node.get("pinned") for node in nodes):
        handles.append(Line2D([], [], markerfacecolor="none", markeredgecolor="black", markeredgewidth=1.2 * line, **mark))
        names.append("Pinned")
    _legend(style, fig, ax, handles, names, inside=False)
    _title(style, fig, ax, title)
    return fig
