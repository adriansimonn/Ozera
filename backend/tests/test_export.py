"""
Figure export: what a venue's figure must be (its exact width, fonts a camera-ready check
accepts, no title of its own), the presets, and every chart kind drawn from a page's data.

Run from backend/: python -m pytest tests/test_export.py
"""

import asyncio
import io
import os
import re
import sys
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.export import DataFigureRequest, export_data_figure, list_presets  # noqa: E402
from core.export import TYPEFACES, VENUES, figure_style, render  # noqa: E402
from core.export import figure_generator as figures  # noqa: E402
from core.export.figure_generator import FigureSizeError, figure_text  # noqa: E402
from core.export.fonts import FONT_DIR  # noqa: E402

USER = SimpleNamespace(id=1)
TOKENS = ["When", " Mary", " and", " John", " went", " to", " the", " store"]


def figure(**body) -> bytes:
    """The file POST /export/figure answers with."""
    return asyncio.run(export_data_figure(DataFigureRequest(**body), USER)).body


def refused(**body) -> str:
    with pytest.raises(HTTPException) as caught:
        figure(**body)
    assert caught.value.status_code == 400
    return caught.value.detail


def lines(**config) -> dict:
    return {
        "kind": "lines",
        "title": "AUROC by layer: truth",
        "x_label": "Layer",
        "y_label": "AUROC",
        "column_labels": ["emb", "0", "1", "2", "3"],
        "series": [
            {"label": "Logistic regression", "values": [0.5, 0.7, 0.8, 0.9, 0.92], "errors": [0.02] * 5},
            {"label": "Logistic regression, OOD", "values": [0.5, 0.6, None, 0.8, 0.82], "slot": 0, "dash": "dashed"},
            {"label": "Control", "values": [0.5, 0.51, 0.49, 0.5, 0.5], "style": "dashed"},
        ],
        "references": [{"label": "Chance", "value": 0.5}, {"label": "Selected", "value": 2, "axis": "x"}],
        "config": config,
    }


def page_size(pdf: bytes) -> tuple[float, float]:
    """A one-page PDF's size in inches."""
    box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", pdf)
    return float(box.group(1)) / 72.0, float(box.group(2)) / 72.0


# ============= Presets =============

def test_presets_are_whole():
    assert {"default", "neurips", "icml", "iclr", "nature", "presentation"} <= set(VENUES)  # the keys older clients send
    for venue in VENUES.values():
        assert venue.typeface in TYPEFACES
        assert venue.spans and len({span.key for span in venue.spans}) == len(venue.spans)
        assert all(1.0 <= span.inches <= 24.0 for span in venue.spans)
        assert venue.max_height > 2.0
        assert venue.tick_size <= venue.label_size <= venue.title_size
        assert venue.min_line <= venue.linewidth
        assert venue.source
    # A paper's caption carries the title; a slide's figure carries its own
    assert not VENUES["icml"].titled and not VENUES["nature"].titled
    assert VENUES["presentation"].titled and VENUES["default"].titled


def test_presets_hold_the_venues_numbers():
    widths = {key: {span.key: round(span.inches, 3) for span in venue.spans} for key, venue in VENUES.items()}
    assert widths["neurips"]["full"] == 5.5
    assert widths["icml"] == {"column": 3.25, "full": 6.75}
    assert widths["iclr"]["full"] == 5.5
    assert widths["acl"] == {"column": round(7.7 / 2.54, 3), "full": round(16 / 2.54, 3)}
    assert widths["aaai"] == {"column": 3.312, "full": 7.0}
    assert widths["cvpr"] == {"column": 3.281, "full": 6.875}
    assert widths["ieee"] == {"column": round(252 / 72.27, 3), "full": round(516 / 72.27, 3)}
    assert widths["nature"] == {"column": round(89 / 25.4, 3), "onehalf": round(120 / 25.4, 3), "full": round(183 / 25.4, 3)}
    # Rules the venues state: a smallest type, a height a figure may fill
    assert VENUES["nature"].label_size <= 7 and VENUES["nature"].tick_size >= 5
    assert min(VENUES[key].tick_size for key in ("aaai", "ijcai", "jmlr", "colm")) >= 9
    assert VENUES["plos"].tick_size >= 8
    assert round(VENUES["nature"].max_height * 25.4) == 170


def test_presets_endpoint_lists_them_in_order():
    presets = asyncio.run(list_presets())
    assert [preset.key for preset in presets] == list(VENUES)
    icml = next(preset for preset in presets if preset.key == "icml")
    assert icml.font == "Times" and [span.key for span in icml.spans] == ["column", "full"]
    assert icml.titled is False and icml.note == ""
    # A note is what the venue asks that the preset can't do for the user
    assert "TIFF" in next(preset for preset in presets if preset.key == "plos").note


def test_fonts_ship_with_the_code():
    import matplotlib
    from matplotlib import font_manager

    from core.export.fonts import register_fonts

    register_fonts()
    shipped = (str(FONT_DIR), matplotlib.get_data_path())
    for face in TYPEFACES.values():
        for family in (face.family, *face.fallbacks):
            for weight in ("normal", "bold"):
                path = font_manager.findfont(font_manager.FontProperties(family=family, weight=weight), fallback_to_default=False)
                # Bundled here or with matplotlib itself: never a copy the machine happens to have
                assert path.startswith(shipped), (family, path)
                # TrueType outlines: matplotlib embeds CFF ones in a PDF under the wrong font type
                with open(path, "rb") as handle:
                    assert handle.read(4) != b"OTTO", (family, path)
    # No other copy of these families is left to be picked
    families = {family for face in TYPEFACES.values() for family in (face.family, *face.fallbacks)}
    assert all(font.fname.startswith(shipped) for font in font_manager.fontManager.ttflist if font.name in families)


# ============= What a figure's file must be =============

@pytest.mark.parametrize("preset,span,width", [
    ("icml", "column", 3.25), ("icml", "full", 6.75), ("neurips", None, 5.5), ("neurips", "half", 2.64),
    ("nature", "column", 89 / 25.4), ("acl", "column", 7.7 / 2.54), ("jmlr", None, 6.0), ("presentation", None, 12.0),
])
def test_a_pdf_is_exactly_the_venues_width(preset, span, width):
    pdf = figure(**lines(preset=preset, span=span, format="pdf"))
    assert pdf[:4] == b"%PDF"
    wide, tall = page_size(pdf)
    assert wide == pytest.approx(width, abs=0.005)
    assert tall <= VENUES[preset].max_height + 0.005


def test_a_pdf_embeds_fonts_a_camera_ready_check_accepts():
    for preset in ("icml", "nature", "jmlr", "default"):
        pdf = figure(**lines(preset=preset, format="pdf"))
        assert not re.search(rb"/Subtype\s*/Type3", pdf), preset
        assert re.search(rb"/Subtype\s*/CIDFontType2", pdf) and b"/FontFile2" in pdf, preset
        assert b"/FontFile3" not in pdf


def test_a_custom_size_is_kept_and_bounded():
    pdf = figure(**lines(preset="icml", width=4.0, height=2.5, format="pdf"))
    assert page_size(pdf) == pytest.approx((4.0, 2.5), abs=0.005)
    assert "inches" in refused(**lines(width=80))
    assert "DPI" in refused(**lines(dpi=5000))
    assert "pixels" in refused(**lines(preset="poster", span="full", dpi=1200))
    assert "No preset" in refused(**lines(preset="nips"))
    assert "wide" in refused(**lines(preset="neurips", span="column"))
    with pytest.raises(FigureSizeError):
        figure_style(preset="icml", width=0.2)


def test_rasters_have_no_alpha_and_carry_their_resolution():
    from PIL import Image

    png = Image.open(io.BytesIO(figure(**lines(preset="icml", format="png"))))
    assert png.mode == "RGB"
    assert png.size[0] == pytest.approx(3.25 * 300, abs=1)
    assert png.info["dpi"][0] == pytest.approx(300, abs=1)
    clear = Image.open(io.BytesIO(figure(**lines(preset="icml", format="png", transparent=True))))
    assert clear.mode == "RGBA"
    tiff = Image.open(io.BytesIO(figure(**lines(preset="plos", format="tiff"))))
    assert tiff.mode == "RGB" and tiff.info["compression"] == "tiff_lzw"
    assert tiff.info["dpi"][0] == pytest.approx(300, abs=1)


def test_svg_text_stays_text_in_the_venues_face():
    svg = figure(**lines(preset="icml", format="svg")).decode()
    assert "<text" in svg and "AUROC" in svg
    assert "'STIXGeneral', 'Times New Roman', Times, serif" in svg
    sans = figure(**lines(preset="nature", format="svg")).decode()
    assert "'Liberation Sans', Helvetica, Arial, sans-serif" in sans


def test_a_papers_figure_leaves_its_title_to_the_caption():
    title = "AUROC by layer: truth"
    assert title not in figure(**lines(preset="icml", format="svg")).decode()
    assert title in figure(**lines(preset="icml", format="svg", show_title=True)).decode()
    assert title in figure(**lines(preset="presentation", format="svg")).decode()
    assert title not in figure(**lines(preset="presentation", format="svg", show_title=False)).decode()


def test_strokes_keep_within_what_a_venue_prints():
    for key, venue in VENUES.items():
        style = figure_style(preset=key)
        rc = style.rc()
        for name in ("axes.linewidth", "lines.linewidth", "grid.linewidth", "xtick.major.width", "xtick.minor.width"):
            assert rc[name] >= venue.min_line, (key, name)
            assert venue.max_line is None or rc[name] <= venue.max_line, (key, name)
        assert rc["pdf.fonttype"] == 42 and rc["svg.fonttype"] == "none"
    assert figure_style(preset="nature").stroke(3.0) == 1.0
    assert figure_style(preset="icml").stroke(0.1) == 0.5


def test_drawing_leaves_matplotlib_as_it_was():
    import matplotlib

    before = dict(matplotlib.rcParams)
    figure(**lines(preset="nature", format="pdf"))
    assert dict(matplotlib.rcParams) == before


# ============= Text =============

def test_figure_text_shows_a_tokens_edges_and_keeps_a_names_spaces():
    assert figure_text(" Mary") == "\N{MIDDLE DOT}Mary"
    assert figure_text("to ") == "to\N{MIDDLE DOT}"
    assert figure_text("  ") == "\N{MIDDLE DOT}\N{MIDDLE DOT}"
    assert figure_text("Other model", 20) == "Other model"
    assert figure_text("a\nb") == "a\N{DOWNWARDS ARROW WITH CORNER LEFTWARDS}b"
    assert figure_text("abcdefghijkl", 6) == "abcde\N{HORIZONTAL ELLIPSIS}"
    assert figure_text("$x$") == r"\$x\$"   # never read as math
    assert figure_text("") == ""             # a label left out stays out


def test_a_title_with_dollar_signs_is_not_math():
    body = lines(preset="default", format="svg")
    body["title"] = "Cost $5 vs $10 {x_y}"
    assert "Cost $5 vs $10 {x_y}" in figure(**body).decode()


# ============= Every kind, from a page's data =============

def test_heatmaps_from_effects_to_matrices():
    grid = [[0.1 * (r - c) for c in range(8)] for r in range(6)]
    effects = figure(kind="heatmap", values=grid, row_labels=[str(i) for i in range(6)], column_labels=TOKENS,
                     marked_columns=[1, 3], outlined=[[2, 2]], config={"format": "png"})
    assert effects[:4] == b"\x89PNG"
    # A score around chance, with what each cell says, gaps, and a line between rows
    matrix = [[0.9, 0.6, None], [0.55, 0.95, 0.4], [0.5, 0.7, 0.99]]
    notes = [["0.90", "0.60", ""], ["0.55", "0.95†", "0.40"], ["0.50", "0.70", "0.99"]]
    transfer = figure(kind="heatmap", values=matrix, row_labels=["a", "b", "c"], column_labels=["a", "b", "c"], center=0.5,
                      vmin=0, vmax=1, colormap="RdBu", annotations=notes, square=True,
                      references=[{"label": "90%", "value": 2, "axis": "y"}], config={"format": "svg", "preset": "neurips"})
    assert "0.95" in transfer.decode()
    sequential = figure(kind="heatmap", values=[[0.0, 0.2], [0.8, 1.0]], diverging=False, vmin=0, vmax=1, show_values=True,
                        config={"format": "pdf", "preset": "icml"})
    assert sequential[:4] == b"%PDF"
    assert "equal length" in refused(kind="heatmap", values=[[1, 2], [3]])
    assert "labels" in refused(kind="heatmap", values=grid, row_labels=["a"])
    assert "annotations" in refused(kind="heatmap", values=matrix, annotations=[["x"]])
    assert "outlined" in refused(kind="heatmap", values=matrix, outlined=[[9, 0]])
    assert "colormap" in refused(kind="heatmap", values=matrix, colormap="not-a-map")


def test_scatters_in_the_plane_and_in_space():
    # The page's first use: estimates against exact effects, with the line where they agree
    legacy = figure(kind="scatter", x=[0.1, 0.4, -0.2], y=[0.12, 0.35, -0.25], errors=[0.01, 0.02, 0.01], note="Spearman 1.00",
                    config={"format": "svg"}).decode()
    assert "Attribution estimate" in legacy and "Spearman 1.00" in legacy
    groups = [
        {"label": "true", "x": [1, 2, 3], "y": [1, 2, 1], "slot": 0},
        {"label": "true, OOD", "x": [1.5, 2.5], "y": [0, 1], "slot": 0, "hollow": True},
        {"label": "path", "x": [0, 1, 2], "y": [0, 1, 0], "connect": True, "closed": True, "points": False, "dash": "dashed"},
        {"x": [0, 1], "y": [1, 0], "values": [0, 1], "labels": ["Jan", "Feb"], "faint": True},
    ]
    plane = figure(kind="scatter", groups=groups, x_label="PC1", y_label="PC2", equal=True, zero_lines=True,
                   segments=[[0, 0, 1, 1]], colormap="twilight", value_label="Month", config={"format": "svg", "preset": "icml"}).decode()
    assert "PC1" in plane and "Jan" in plane and "true, OOD" in plane
    assert "Attribution estimate" not in plane
    space = figure(kind="scatter", groups=[{"x": [0, 1, 2], "y": [0, 1, 0], "z": [1, 0, 1], "labels": ["a", "b", "c"], "connect": True}],
                   x_label="PC1", y_label="PC2", z_label="PC3", elev=30, azim=45, config={"format": "png", "preset": "neurips"})
    assert space[:4] == b"\x89PNG"
    # A cycle's scale runs past its last value, and named points need no scale beside them
    ring = figure(kind="scatter", groups=[{"label": "Class means", "x": [1, 0, -1, 0], "y": [0, 1, 0, -1], "values": [0, 1, 2, 3],
                                           "labels": ["N", "E", "S", "W"], "connect": True, "closed": True}],
                  colormap="twilight", vmin=0, vmax=4, show_colorbar=False, equal=True, value_label="Heading",
                  config={"format": "svg", "preset": "icml"}).decode()
    assert "Heading" not in ring and ">N<" in ring
    assert "as many x" in refused(kind="scatter", groups=[{"x": [1, 2], "y": [1]}])
    assert "points" in refused(kind="scatter")
    assert "segments" in refused(kind="scatter", groups=[{"x": [1], "y": [1]}], segments=[[0, 1]])


def test_values_in_cells_are_never_cut():
    # Thirty columns in a column's width: one decimal fits, two don't, and no number loses its end
    grid = [[0.01 * ((r * 7 + c * 3) % 100) - 0.3 for c in range(30)] for r in range(30)]
    drawn = figure(kind="heatmap", values=grid, show_values=True, square=True, diverging=False, vmin=0, vmax=1,
                   config={"format": "svg", "preset": "icml", "span": "full"}).decode()
    assert "\N{HORIZONTAL ELLIPSIS}" not in drawn
    # A square matrix comes out square whatever stands around it
    wide, tall = page_size(figure(kind="heatmap", values=[[1, 0], [0, 1]], square=True, row_labels=["a long row name", "b"],
                                  column_labels=["a", "b"], config={"format": "pdf", "preset": "neurips"}))
    assert wide == pytest.approx(5.5, abs=0.005) and 3.0 < tall < 6.0


def test_bars_alone_grouped_and_ranked():
    plain = figure(kind="bars", bars=[{"label": "Zero: chosen", "value": 0.2, "error": 0.03},
                                      {"label": "Zero: random", "value": 0.9, "marks": [0.8, 0.95], "muted": True}],
                   baseline=1.0, baseline_label="Clean run", config={"format": "svg"}).decode()
    # A name's inner space stays a space (only a token's edges are marked)
    assert "Zero: chosen" in plain and "Clean run" in plain
    grouped = figure(kind="bars", x_label="Layer", bars=[
        {"label": str(layer), "value": 0.1 * layer, "error": 0.01, "series": name} for name in ("Attention", "MLP") for layer in range(4)
    ], config={"format": "svg", "preset": "icml"}).decode()
    assert "Attention" in grouped and "MLP" in grouped
    # The same label twice is two bars, not one drawn over the other
    ranked = figure(kind="bars", horizontal=True, show_values=True, x_label="Share (%)",
                    bars=[{"label": " to", "value": 9.0}, {"label": " to", "value": 0.5}], config={"format": "svg"}).decode()
    assert "9.00" in ranked and "0.50" in ranked
    assert "bars" in refused(kind="bars")


def test_lines_with_bands_references_and_real_positions():
    drawn = figure(**lines(preset="icml", format="svg")).decode()
    for text in ("Logistic regression", "Logistic regression, OOD", "Control", "Chance", "emb"):
        assert text in drawn
    curve = figure(kind="lines", x_values=[1, 10, 100, 1000], log_x=True, log_y=True, y_min=0.1, x_label="Step", y_label="Loss",
                   series=[{"label": "Train", "values": [5, 3, 2, 1.2], "lower": [4, 2.5, 1.8, 1.1], "upper": [6, 3.5, 2.2, 1.3]}],
                   config={"format": "pdf", "preset": "jmlr"})
    assert curve[:4] == b"%PDF"
    assert "equal length" in refused(kind="lines", series=[{"label": "a", "values": [1, 2]}, {"label": "b", "values": [1]}])
    assert "labels" in refused(kind="lines", series=[{"label": "a", "values": [1, 2]}], column_labels=["x"])
    assert "above zero" in refused(kind="lines", series=[{"label": "a", "values": [1, 2]}], x_values=[0, 1], log_x=True)
    assert "series" in refused(kind="lines")


def test_histograms_and_colored_text():
    edges = [-2, -1, 0, 1, 2]
    histogram = figure(kind="histogram", edges=edges, x_label="Probe score", y_label="Texts",
                       histograms=[{"label": "true", "counts": [0, 2, 8, 6]}, {"label": "false", "counts": [7, 5, 1, 0]}],
                       references=[{"label": "Threshold", "value": 0, "axis": "x"}], config={"format": "svg"}).decode()
    assert "Probe score" in histogram and "Threshold" in histogram
    assert "edge" in refused(kind="histogram", edges=edges, histograms=[{"counts": [1, 2]}])
    assert "rise" in refused(kind="histogram", edges=[0, 0, 1], histograms=[{"counts": [1, 2]}])

    text = figure(kind="tokens", value_label="Probe score", diverging=True, vmin=-2, vmax=2,
                  texts=[{"label": "true", "tokens": TOKENS, "values": [0.5, 1.5, None, -1.0, 0.2, 0.0, 0.1, 2.0], "marked": [1]},
                         {"tokens": ["a", "\n", "b"], "values": [None, 0.3, -0.3]}],
                  config={"format": "svg", "preset": "icml"}).decode()
    assert "Probe score" in text and "Mary" in text
    assert page_size(figure(kind="tokens", texts=[{"tokens": TOKENS, "values": [0.1] * 8}], config={"format": "pdf", "preset": "icml"}))[0] == pytest.approx(3.25, abs=0.005)
    assert "value per token" in refused(kind="tokens", texts=[{"tokens": ["a", "b"], "values": [1.0]}])
    # Tokens are colored from zero up unless asked otherwise (a heatmap, around zero): no negative end on the scale
    plain_scale = figure(kind="tokens", texts=[{"tokens": TOKENS, "values": [0.1 * i for i in range(8)]}], config={"format": "svg"}).decode()
    assert "\N{MINUS SIGN}" not in plain_scale
    # More text than a page holds is cut at the page, not drawn past it
    long = figure(kind="tokens", texts=[{"tokens": ["word "] * 3000, "values": [0.5] * 3000}], config={"format": "pdf", "preset": "icml"})
    assert page_size(long)[1] <= VENUES["icml"].max_height + 0.005


def test_generation_views_draw_at_the_venues_width():
    import numpy as np

    rng = np.random.default_rng(0)
    style = figure_style(preset="icml", format="pdf")
    seq, layers, heads = len(TOKENS), 6, 6
    attention = rng.dirichlet(np.ones(seq), (heads, seq))
    drawings = {
        "attention": lambda: figures.heatmap(style, attention[0], row_labels=TOKENS, column_labels=TOKENS, diverging=False,
                                             colormap="inferno", vmin=0.0, square=True, value_label="Attention weight"),
        "heads": lambda: figures.attention_grid(style, attention, heads=list(range(heads)), tokens=TOKENS, columns=3),
        "lens": lambda: figures.logit_lens(style, rng.random((layers + 1, seq)), top_tokens=[TOKENS] * (layers + 1),
                                           row_labels=["Emb"] + [f"L{i}" for i in range(layers)], position_labels=TOKENS),
        "attribution": lambda: figures.logit_attribution(style, 0.2, rng.normal(size=layers), rng.normal(size=layers),
                                                         rng.normal(size=(layers, heads))),
    }
    for name, draw in drawings.items():
        pdf = render(style, "pdf", draw)
        assert page_size(pdf)[0] == pytest.approx(3.25, abs=0.005), name
        assert not re.search(rb"/Subtype\s*/Type3", pdf), name
