"""
Venue presets: the widths a figure takes in each venue's page, and how its type is set there.

Widths are the venue's own, read from its current style file or author guide (named in each
preset's `source`; checked 2026-11-27), so a figure exported at one drops into the paper
unscaled. Type sizes follow each venue's rule where it has one (a minimum, or a range) and
otherwise sit a point or two under the body, as captions do. Paper presets leave the title out
of the figure: the caption carries it (ICML asks for that in so many words).

What the presets take from each venue's rules:
- NeurIPS, AAAI, Nature: no Type 3 fonts (every preset embeds TrueType outlines).
- ICML: no title inside the figure; lines at least 0.5 pt. AAAI: 0.5 to 2 pt. IJCAI: 0.5 pt or thicker.
- CoLM, JMLR, AAAI, IJCAI: figure text at least 9 pt. ECCV: at least 6 pt, line art at 800 DPI.
- CVPR: callouts in 9 pt Helvetica. IEEE: line art at 600 DPI or more.
- Nature: 5 to 7 pt sans-serif, lines 0.25 to 1 pt, figures at most 170 mm tall.
- Science: labels 6 to 9 pt, lines at least 0.28 pt. PNAS: text at least 6 pt, lines at least 0.25 pt.
- PLOS: Arial 8 to 12 pt, 300 to 600 DPI, TIFF or EPS only.
CoLM sets its text in Palatino and ACM in Linux Libertine; neither ships here as TrueType outlines,
so their figures are set in the sans-serif face.

When a venue changes its template, change its numbers here and its `source`.
"""

from dataclasses import dataclass
from typing import Optional

MM = 1.0 / 25.4
CM = 10.0 * MM
TEX_PT = 1.0 / 72.27   # LaTeX's point (a PDF's, and matplotlib's, is 1/72 in)
PICA = 1.0 / 6.0       # a publisher's pica

# The share of a single-column page's width that one of two figures side by side takes
HALF = 0.48
# What a caption needs of the page under a full-height figure, in inches
CAPTION_ROOM = 0.75


@dataclass(frozen=True)
class Span:
    """A width a figure may take."""
    key: str
    label: str
    inches: float


@dataclass(frozen=True)
class Venue:
    """How figures are sized and set for one venue."""
    key: str
    name: str
    group: str
    spans: tuple[Span, ...]      # the first is the one offered first
    max_height: float            # inches: what a figure with its caption may fill
    typeface: str                # a key of fonts.TYPEFACES
    label_size: float            # axis titles, in points
    tick_size: float             # tick labels, legends and what's written in cells
    title_size: float
    linewidth: float             # axes and ticks; a data line is twice it
    dpi: int                     # raster output, and a heatmap's cells inside vector output
    titled: bool                 # whether a figure carries its title (a paper's caption does that)
    source: str                  # where the numbers were read
    note: str = ""               # what the venue asks that choosing the preset doesn't already do
    min_line: float = 0.5        # the thinnest stroke drawn, in points
    max_line: Optional[float] = None

    def span(self, key: Optional[str] = None) -> Span:
        """The width by that name (the first when None; KeyError if there's none)."""
        if key is None:
            return self.spans[0]
        for span in self.spans:
            if span.key == key:
                return span
        raise KeyError(key)

    def has_span(self, key: str) -> bool:
        return any(span.key == key for span in self.spans)

    def span_names(self) -> str:
        """The widths as text: "3.25 or 6.75 in"."""
        sizes = [f"{span.inches:.2f}" for span in self.spans]
        return f"{', '.join(sizes[:-1])} or {sizes[-1]} in" if len(sizes) > 1 else f"{sizes[0]} in"


GENERAL = "General"
MACHINE_LEARNING = "Machine learning"
LANGUAGE_VISION = "Language, vision and AI"
JOURNALS = "Journals"
SLIDES = "Slides and posters"


def _one_column(text_width: float) -> tuple[Span, ...]:
    return (Span("full", "Text width", round(text_width, 4)), Span("half", "Half width", round(HALF * text_width, 4)))


def _two_column(column: float, text_width: float) -> tuple[Span, ...]:
    return (Span("column", "Column", round(column, 4)), Span("full", "Two columns", round(text_width, 4)))


def _paper(key: str, name: str, group: str, spans: tuple[Span, ...], text_height: float, typeface: str,
           label: float, tick: float, source: str, note: str = "", dpi: int = 300, linewidth: float = 0.6) -> Venue:
    """A LaTeX venue: no title in the figure, and room left on the page for its caption."""
    return Venue(
        key=key, name=name, group=group, spans=spans, max_height=round(text_height - CAPTION_ROOM, 2),
        typeface=typeface, label_size=label, tick_size=tick, title_size=label, linewidth=linewidth,
        dpi=dpi, titled=False, source=source, note=note,
    )


_VENUES = (
    Venue(
        key="default", name="Default", group=GENERAL,
        spans=(Span("full", "Full", 6.5), Span("half", "Half", 3.2)),
        max_height=8.0, typeface="sans", label_size=10, tick_size=9, title_size=11, linewidth=0.8,
        dpi=200, titled=True, source="Ozera",
    ),

    # ----- Machine learning -----
    _paper("neurips", "NeurIPS", MACHINE_LEARNING, _one_column(5.5), 9.0, "times", 9, 8,
           "neurips_2026.sty"),
    _paper("icml", "ICML", MACHINE_LEARNING, _two_column(3.25, 6.75), 9.0, "times", 9, 8,
           "icml2027.sty"),
    _paper("iclr", "ICLR", MACHINE_LEARNING, _one_column(5.5), 9.0, "times", 9, 8,
           "iclr2027_conference.sty"),
    _paper("aistats", "AISTATS", MACHINE_LEARNING, _two_column(3.25, 6.75), 9.25, "computer-modern", 9, 8,
           "aistats2027.sty"),
    _paper("uai", "UAI", MACHINE_LEARNING, _two_column(3.25, 6.75), 9.25, "times", 9, 8,
           "uai2026.cls"),
    _paper("colt", "COLT", MACHINE_LEARNING, _one_column(6.0), 8.5, "times", 10, 9,
           "colt2026.cls (jmlr.cls 1.30)"),
    _paper("colm", "CoLM", MACHINE_LEARNING, _one_column(5.5), 9.0, "helvetica", 9, 9,
           "colm2026_conference.sty"),
    _paper("tmlr", "TMLR", MACHINE_LEARNING, _one_column(6.5), 9.0, "computer-modern", 9, 8,
           "tmlr.sty"),
    _paper("jmlr", "JMLR", MACHINE_LEARNING, _one_column(6.0), 8.5, "computer-modern", 10, 9,
           "jmlr2e.sty"),
    _paper("pmlr", "PMLR", MACHINE_LEARNING,
           (Span("full", "Text width", 6.0), Span("half", "Half width", HALF * 6.0),
            Span("column", "Column (twocolumn)", 211.81 * TEX_PT)),
           8.5, "computer-modern", 10, 9, "jmlr.cls 1.30"),

    # ----- Language, vision and AI -----
    _paper("acl", "ACL, EMNLP, NAACL", LANGUAGE_VISION, _two_column(7.7 * CM, 16.0 * CM), 24.7 * CM, "times", 10, 9,
           "acl.sty (ACL Rolling Review)"),
    _paper("aaai", "AAAI", LANGUAGE_VISION, _two_column(3.3125, 7.0), 9.0, "times", 9, 9,
           "aaai2027.sty", "AAAI takes PDF, PNG or JPG"),
    _paper("ijcai", "IJCAI", LANGUAGE_VISION, _two_column(3.375, 7.0), 9.0, "times", 9, 9,
           "ijcai27.sty"),
    _paper("cvpr", "CVPR, ICCV, WACV", LANGUAGE_VISION, _two_column(3.28125, 6.875), 8.875, "helvetica", 9, 8,
           "cvpr.sty (CVPR 2027 author kit)"),
    _paper("eccv", "ECCV (Springer LNCS)", LANGUAGE_VISION, _one_column(12.2 * CM), 19.3 * CM, "computer-modern", 9, 8,
           "llncs.cls 2.26 (ECCV 2026 kit)", dpi=800),
    _paper("acm", "ACM (sigconf)", LANGUAGE_VISION, _two_column(241.1475 * TEX_PT, 506.295 * TEX_PT), 8.66, "helvetica", 8, 7,
           "acmart.cls 2.22"),
    _paper("ieee", "IEEE", LANGUAGE_VISION, _two_column(252.0 * TEX_PT, 516.0 * TEX_PT), 9.25, "times", 9, 8,
           "IEEEtran.cls 1.8b", dpi=600),

    # ----- Journals -----
    Venue(
        key="nature", name="Nature", group=JOURNALS,
        spans=(Span("column", "Single column", 89 * MM), Span("onehalf", "1.5 column", 120 * MM), Span("full", "Double column", 183 * MM)),
        max_height=170 * MM, typeface="helvetica", label_size=7, tick_size=6, title_size=7, linewidth=0.5,
        dpi=450, titled=False, source="Nature final submission and figure guide",
        note="Nature takes vector files for line art: export PDF", min_line=0.25, max_line=1.0,
    ),
    Venue(
        key="science", name="Science", group=JOURNALS,
        spans=(Span("column", "1 column", 21.25 * PICA), Span("full", "2 columns", (43 + 4 / 12) * PICA)),
        max_height=9.0, typeface="helvetica", label_size=8, tick_size=7, title_size=8, linewidth=0.5,
        dpi=300, titled=False, source="Science author preparation guide (2025)",
        min_line=0.28,
    ),
    Venue(
        key="pnas", name="PNAS", group=JOURNALS,
        spans=(Span("column", "1 column", 3.42), Span("onehalf", "1.5 columns", 4.5), Span("full", "2 columns", 7.0)),
        max_height=9.0, typeface="helvetica", label_size=8, tick_size=7, title_size=8, linewidth=0.5,
        dpi=600, titled=False, source="PNAS digital art guidelines (2022)",
        min_line=0.25,
    ),
    Venue(
        key="plos", name="PLOS", group=JOURNALS,
        spans=(Span("column", "Text column", 5.2), Span("full", "Full page", 7.5)),
        max_height=8.75, typeface="helvetica", label_size=9, tick_size=8, title_size=9, linewidth=0.6,
        dpi=300, titled=False, source="PLOS figure guidelines",
        note="PLOS takes TIFF or EPS: export TIFF",
    ),

    # ----- Slides and posters -----
    Venue(
        key="presentation", name="Slides (16:9)", group=SLIDES,
        spans=(Span("full", "Full slide", 12.0), Span("half", "Half slide", 5.8)),
        max_height=6.0, typeface="helvetica", label_size=18, tick_size=16, title_size=20, linewidth=1.5,
        dpi=150, titled=True, source="PowerPoint widescreen, 13.33 by 7.5 in",
    ),
    Venue(
        key="beamer", name="Beamer (16:9)", group=SLIDES,
        spans=(Span("full", "Frame width", 140 * MM), Span("half", "Half frame", HALF * 140 * MM)),
        max_height=70 * MM, typeface="helvetica", label_size=9, tick_size=8, title_size=10, linewidth=0.7,
        dpi=300, titled=True, source="beamer aspectratio=169, 160 by 90 mm",
    ),
    Venue(
        key="poster", name="Poster", group=SLIDES,
        spans=(Span("column", "Column", 11.0), Span("full", "Two columns", 22.5)),
        max_height=24.0, typeface="helvetica", label_size=24, tick_size=20, title_size=28, linewidth=2.0,
        dpi=150, titled=True, source="A column of a 48 by 36 in poster (NeurIPS: 140 by 90 cm)",
    ),
)

VENUES: dict[str, Venue] = {venue.key: venue for venue in _VENUES}
