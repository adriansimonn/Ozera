"""
The typefaces figures are set in.

A figure is drawn only with fonts that ship with the code, so it comes out the same wherever
it's drawn: the backend's image has no system fonts, and matplotlib falls back to DejaVu Sans
without saying so in the file. Each stands in for a face papers are set in: STIX General (in
matplotlib) for Times, Liberation Sans for Helvetica and Arial, CMU Serif for Computer Modern.

All are TrueType outlines. matplotlib embeds OpenType CFF fonts (TeX Gyre, Latin Modern) in a
PDF under the wrong font type, which strict checks of a camera-ready file reject, and its own
cmr10 has no `<`, `|`, `{` or `_`, which tokens are full of.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib
from matplotlib import font_manager

FONT_DIR = Path(__file__).parent / "fonts"


@dataclass(frozen=True)
class Typeface:
    """A figure's type: the family, what stands in for a glyph it lacks, and its math."""
    key: str
    name: str                    # the face it stands in for, as a person would call it
    family: str                  # the font matplotlib draws with
    fallbacks: tuple[str, ...]   # tried in turn for a glyph the family lacks (arrows, a token's odd characters)
    mathtext: str                # matplotlib's math fontset that goes with it
    css: str                     # what an SVG names after the family, for a reader who doesn't have it


TYPEFACES: dict[str, Typeface] = {
    face.key: face
    for face in (
        Typeface("times", "Times", "STIXGeneral", ("DejaVu Sans",), "stix",
                 "'Times New Roman', Times, serif"),
        Typeface("helvetica", "Helvetica", "Liberation Sans", ("DejaVu Sans",), "stixsans",
                 "Helvetica, Arial, sans-serif"),
        Typeface("computer-modern", "Computer Modern", "CMU Serif", ("STIXGeneral", "DejaVu Sans"), "cm",
                 "'Latin Modern Roman', 'Computer Modern', serif"),
        Typeface("sans", "DejaVu Sans", "DejaVu Sans", (), "dejavusans", "Verdana, sans-serif"),
    )
}

# What matplotlib sets math in (a log axis's tick labels are math): its own fonts, by these names
MATH_FAMILIES = {
    "STIXGeneral", "STIXNonUnicode", "STIXSizeOneSym", "STIXSizeTwoSym", "STIXSizeThreeSym", "STIXSizeFourSym", "STIXSizeFiveSym",
    "cmr10", "cmmi10", "cmsy10", "cmex10", "cmtt10", "cmb10", "cmss10",
    "DejaVu Sans", "DejaVu Sans Display", "DejaVu Sans Mono", "DejaVu Serif", "DejaVu Serif Display",
}

_registered = False


def register_fonts() -> None:
    """
    Make the bundled fonts known to matplotlib, and make them the only ones it knows by their
    names (once per process). A machine may have its own copy of a family (macOS ships STIX
    General as CFF outlines), and which copy matplotlib picks would otherwise depend on the
    order it found them in.
    """
    global _registered
    if _registered:
        return
    manager = font_manager.fontManager
    families = {family for face in TYPEFACES.values() for family in (face.family, *face.fallbacks)} | MATH_FAMILIES
    shipped = (str(FONT_DIR), str(Path(matplotlib.get_data_path()) / "fonts"))
    manager.ttflist = [font for font in manager.ttflist if font.name not in families or font.fname.startswith(shipped)]
    for path in sorted(FONT_DIR.glob("*.ttf")):
        manager.addfont(str(path))
    cache = getattr(manager, "_findfont_cached", None)
    if hasattr(cache, "cache_clear"):
        cache.cache_clear()
    _registered = True


def font_stack(typeface: Typeface) -> list[str]:
    """The families matplotlib tries, in order, for each glyph."""
    return [typeface.family, *typeface.fallbacks]
