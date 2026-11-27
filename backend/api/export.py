"""
Export API endpoints for paper-ready figure generation.

Every chart in the app exports as a figure (PNG, PDF, SVG, TIFF) sized and set for a venue:
attention, the logit lens and logit attribution are drawn from a stored generation, and the
labs' charts from the data their page sends.
"""

from fastapi import APIRouter, HTTPException, Depends
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from pydantic import BaseModel, Field
from typing import Callable, Optional, Literal
import math
import numpy as np
from io import BytesIO
import zipfile

import matplotlib
from matplotlib.figure import Figure

from core.export import figure_generator as figures
from core.export.figure_generator import (
    MEDIA_TYPES,
    FigureSizeError,
    FigureStyle,
    figure_style,
    figure_text,
    render,
)
from core.export.fonts import TYPEFACES
from core.export.presets import VENUES
from core.patching import get_patching_engine
from inference.activation_store import get_activation_store
from middleware.auth_middleware import get_current_user
from models.database import User


router = APIRouter(prefix="/export", tags=["Export"])

activation_store = get_activation_store()

ExportFormat = Literal["png", "pdf", "svg", "tiff"]


# ============= Request Models =============

class ExportConfig(BaseModel):
    """Common export configuration."""
    preset: str = Field(default="default", description="Venue preset")
    span: Optional[str] = Field(default=None, max_length=32, description="Which of the preset's widths (its first when None)")
    format: ExportFormat = Field(default="png", description="Output format")
    width: Optional[float] = Field(default=None, description="Custom width in inches")
    height: Optional[float] = Field(default=None, description="Custom height in inches")
    dpi: Optional[int] = Field(default=None, description="Custom DPI")
    transparent: bool = Field(default=False, description="Transparent background")
    show_title: Optional[bool] = Field(
        default=None,
        description="Draw the title in the figure (the preset's habit when None: a paper's caption carries it, a slide's figure does)",
    )


class AttentionHeatmapRequest(BaseModel):
    """Request to export attention heatmap."""
    activation_id: str = Field(..., description="ID of captured activations")
    layer: int = Field(..., ge=0, description="Layer index")
    head: int = Field(..., ge=0, description="Head index")
    config: ExportConfig = Field(default_factory=ExportConfig)
    colormap: str = Field(default="inferno", description="Matplotlib colormap")
    title: Optional[str] = Field(default=None, max_length=200, description="Custom title")
    show_colorbar: bool = Field(default=True, description="Show colorbar")
    show_values: bool = Field(default=False, description="Show values in cells")
    token_labels: Literal["text", "number"] = Field(default="text", description="Label axes with token text or position numbers")


class MultiHeadHeatmapRequest(BaseModel):
    """Request to export multi-head attention heatmap."""
    activation_id: str = Field(..., description="ID of captured activations")
    layer: int = Field(..., ge=0, description="Layer index")
    heads: Optional[list[int]] = Field(default=None, max_length=64, description="Head indices (None for all)")
    config: ExportConfig = Field(default_factory=ExportConfig)
    colormap: str = Field(default="inferno", description="Matplotlib colormap")
    title: Optional[str] = Field(default=None, max_length=200, description="Custom title")
    cols: int = Field(default=4, ge=1, le=12, description="Number of columns in grid")
    token_labels: Literal["text", "number"] = Field(default="text", description="Label the outer panels with token text, or leave them bare")


class LogitLensRequest(BaseModel):
    """Request to export the logit lens of a generation."""
    activation_id: str = Field(..., description="ID of captured activations")
    color_by: Literal["target", "final"] = Field(
        default="target",
        description="Color cells by the probability of the next token (target) or of the model's final prediction",
    )
    start: int = Field(default=0, ge=0, description="First position shown")
    end: Optional[int] = Field(default=None, ge=1, description="One past the last position shown (None for the last)")
    config: ExportConfig = Field(default_factory=ExportConfig)
    colormap: str = Field(default="inferno", description="Matplotlib colormap")
    title: Optional[str] = Field(default=None, max_length=200, description="Custom title")
    show_colorbar: bool = Field(default=True, description="Show colorbar")
    show_tokens: bool = Field(default=True, description="Write each cell's top token (small grids only)")
    token_labels: Literal["text", "number"] = Field(default="text", description="Label positions with token text or numbers")


class LogitAttributionRequest(BaseModel):
    """Request to export one position's logit attribution."""
    activation_id: str = Field(..., description="ID of captured activations")
    position: int = Field(..., ge=0, description="Position whose next-token logit is attributed")
    config: ExportConfig = Field(default_factory=ExportConfig)
    title: Optional[str] = Field(default=None, max_length=200, description="Custom title")


# A chart's data, sent by the page that shows it (the labs keep their results in the browser,
# so there's nothing stored here to draw from)
MAX_FIGURE_ROWS = 400
MAX_FIGURE_COLUMNS = 400
MAX_FIGURE_POINTS = 6000
# A group of a scatter may be an atlas's whole map; a figure holds this many points in all
MAX_GROUP_POINTS = 40_000
MAX_SCATTER_POINTS = 60_000
MAX_FIGURE_BARS = 64
MAX_FIGURE_SERIES = 12
MAX_FIGURE_LINE_POINTS = 2000
MAX_FIGURE_GROUPS = 24
MAX_FIGURE_BINS = 512
MAX_FIGURE_TEXTS = 24
MAX_FIGURE_TOKENS = 4000
MAX_LABEL = 80


class FigureBar(BaseModel):
    label: str = Field(..., max_length=MAX_LABEL)
    value: float
    error: Optional[float] = None
    marks: list[float] = Field(default_factory=list, max_length=64, description="Values drawn as ticks over the bar")
    series: Optional[str] = Field(default=None, max_length=MAX_LABEL, description="Bars sharing a label stand side by side, one per series")
    muted: bool = Field(default=False, description="Gray: a control")


class FigureSeries(BaseModel):
    """A line: solid (the next color), faint (the last solid line's color, thinner: a part of it) or dashed (a gray reference)."""
    label: str = Field(..., max_length=MAX_LABEL)
    values: list[Optional[float]] = Field(..., min_length=1, max_length=MAX_FIGURE_LINE_POINTS, description="None leaves a gap")
    style: Literal["solid", "faint", "dashed"] = "solid"
    slot: Optional[int] = Field(default=None, ge=0, le=7, description="Which color and marker (the next unless given, so two lines can share one)")
    dash: Optional[Literal["dashed", "dotted"]] = Field(default=None, description="The same thing measured another way: dashed or dotted, with open markers")
    lower: Optional[list[Optional[float]]] = Field(default=None, max_length=MAX_FIGURE_LINE_POINTS, description="A band's lower edge")
    upper: Optional[list[Optional[float]]] = Field(default=None, max_length=MAX_FIGURE_LINE_POINTS, description="A band's upper edge")
    errors: Optional[list[Optional[float]]] = Field(default=None, max_length=MAX_FIGURE_LINE_POINTS, description="A band this far either side of the line")


class FigureReference(BaseModel):
    """A value drawn as a line across a chart (chance, a threshold), at that y or, with axis "x", at that x."""
    label: str = Field(default="", max_length=MAX_LABEL)
    value: float
    axis: Literal["x", "y"] = "y"


class FigureGroup(BaseModel):
    """A scatter's points of one kind."""
    label: Optional[str] = Field(default=None, max_length=MAX_LABEL)
    x: list[float] = Field(..., min_length=1, max_length=MAX_GROUP_POINTS)
    y: list[float] = Field(..., min_length=1, max_length=MAX_GROUP_POINTS)
    z: Optional[list[float]] = Field(default=None, max_length=MAX_GROUP_POINTS, description="A third coordinate: the figure is drawn in space")
    errors: Optional[list[float]] = Field(default=None, max_length=MAX_GROUP_POINTS, description="Each y's standard error")
    labels: Optional[list[str]] = Field(default=None, max_length=MAX_GROUP_POINTS, description="A name written by each point (up to 60 points)")
    values: Optional[list[float]] = Field(default=None, max_length=MAX_GROUP_POINTS, description="A number per point, shown as its color")
    slot: Optional[int] = Field(default=None, ge=0, le=7, description="Which color and marker (the next unless given, so two groups can share one)")
    hollow: bool = Field(default=False, description="Rings rather than dots")
    faint: bool = Field(default=False, description="Small and pale: the examples behind their means")
    muted: bool = Field(default=False, description="Gray: a control or a background set")
    points: bool = Field(default=True, description="False draws no markers: a curve")
    connect: bool = Field(default=False, description="Join the points in order")
    closed: bool = Field(default=False, description="Join the last point back to the first")
    dash: Optional[Literal["dashed", "dotted"]] = Field(default=None, description="The joining line's dash")


class FigureHistogram(BaseModel):
    label: str = Field(default="", max_length=MAX_LABEL)
    counts: list[float] = Field(..., min_length=1, max_length=MAX_FIGURE_BINS)


class FigureText(BaseModel):
    """A text's tokens and the value each is colored by."""
    label: Optional[str] = Field(default=None, max_length=MAX_LABEL)
    tokens: list[str] = Field(..., min_length=1, max_length=MAX_FIGURE_TOKENS)
    values: list[Optional[float]] = Field(..., min_length=1, max_length=MAX_FIGURE_TOKENS)
    marked: list[int] = Field(default_factory=list, max_length=64, description="Indices of tokens drawn with an outline")


MAX_GRAPH_FIGURE_NODES = 1000
MAX_GRAPH_FIGURE_EDGES = 600
MAX_GRAPH_FIGURE_TOKENS = 128


class FigureGraphNode(BaseModel):
    kind: Literal["feature", "error", "token", "logit"]
    layer: Optional[int] = Field(default=None, ge=0, le=200)
    position: int = Field(..., ge=0, lt=MAX_GRAPH_FIGURE_TOKENS)
    influence: float = 0.0
    support: float = 0.0
    pinned: bool = False


class FigureGraph(BaseModel):
    """An attribution graph as the Circuit Tracing page shows it."""
    tokens: list[str] = Field(..., min_length=1, max_length=MAX_GRAPH_FIGURE_TOKENS)
    num_layers: int = Field(..., ge=1, le=200)
    target: str = Field(default="", max_length=80)
    nodes: list[FigureGraphNode] = Field(..., min_length=1, max_length=MAX_GRAPH_FIGURE_NODES)
    edges: list[list[float]] = Field(default_factory=list, max_length=MAX_GRAPH_FIGURE_EDGES,
                                     description="[source index, target index, direct effect, share] per edge, into nodes")


class DataFigureRequest(BaseModel):
    """
    A chart drawn from the data given: a heatmap, a scatter, bars, lines, a histogram, text with
    its tokens colored by a value, or an attribution graph.
    """
    kind: Literal["heatmap", "scatter", "bars", "graph", "lines", "histogram", "tokens"]
    config: ExportConfig = Field(default_factory=ExportConfig)
    title: str = Field(default="", max_length=200)
    x_label: str = Field(default="", max_length=MAX_LABEL)
    y_label: str = Field(default="", max_length=MAX_LABEL)
    value_label: str = Field(default="Effect", max_length=MAX_LABEL, description="What a color means: the colorbar's title")
    # heatmap
    values: Optional[list[list[Optional[float]]]] = Field(default=None, max_length=MAX_FIGURE_ROWS, description="None leaves a cell gray")
    row_labels: Optional[list[str]] = Field(default=None, max_length=MAX_FIGURE_ROWS)
    column_labels: Optional[list[str]] = Field(default=None, max_length=MAX_FIGURE_LINE_POINTS)
    diverging: Optional[bool] = Field(default=None, description="heatmap, tokens: color around the center rather than from low to high (a heatmap does unless told otherwise; tokens don't)")
    colormap: Optional[str] = Field(default=None, max_length=32, description="heatmap, tokens, scatter values: Matplotlib colormap")
    vmin: Optional[float] = Field(default=None, description="heatmap, tokens, scatter values: the color scale's low end")
    vmax: Optional[float] = Field(default=None, description="heatmap, tokens, scatter values: the color scale's high end")
    show_colorbar: bool = Field(default=True, description="scatter: draw the scale of the points' values")
    annotations: Optional[list[list[str]]] = Field(default=None, max_length=MAX_FIGURE_ROWS, description="heatmap: a line written in each cell")
    show_values: bool = Field(default=False, description="heatmap: write each cell's value")
    square: bool = Field(default=False, description="heatmap: square cells (a matrix over the same things both ways)")
    center: float = Field(default=0.0, description="heatmap: what a diverging scale turns about (0, or chance for a score)")
    outlined: Optional[list[list[int]]] = Field(default=None, max_length=MAX_FIGURE_ROWS, description="heatmap: [row, column] cells drawn with an outline")
    marked_columns: Optional[list[int]] = Field(default=None, max_length=MAX_FIGURE_COLUMNS, description="heatmap: columns marked above the grid")
    # scatter (x, y and errors are one unnamed group, drawn against the line where x equals y)
    x: Optional[list[float]] = Field(default=None, max_length=MAX_FIGURE_POINTS)
    y: Optional[list[float]] = Field(default=None, max_length=MAX_FIGURE_POINTS)
    errors: Optional[list[float]] = Field(default=None, max_length=MAX_FIGURE_POINTS)
    note: Optional[str] = Field(default=None, max_length=120)
    groups: Optional[list[FigureGroup]] = Field(default=None, max_length=MAX_FIGURE_GROUPS)
    identity: Optional[bool] = Field(default=None, description="scatter: draw the line where x equals y (on unless groups are given)")
    zero_lines: bool = Field(default=False, description="scatter: draw the axes through zero")
    equal: bool = Field(default=False, description="scatter: a unit is as long along x as along y (a projection)")
    segments: Optional[list[list[float]]] = Field(default=None, max_length=512, description="scatter: [x1, y1, x2, y2] gray lines between points")
    z_label: str = Field(default="", max_length=MAX_LABEL, description="scatter in space: the third axis's title")
    elev: float = Field(default=22.0, ge=-90, le=90, description="scatter in space: the view's elevation in degrees")
    azim: float = Field(default=-58.0, ge=-360, le=360, description="scatter in space: the view's azimuth in degrees")
    # bars
    bars: Optional[list[FigureBar]] = Field(default=None, max_length=MAX_FIGURE_BARS)
    baseline: Optional[float] = None
    baseline_label: str = Field(default="Baseline", max_length=MAX_LABEL)
    horizontal: bool = Field(default=False, description="bars: run left to right, the first at the top")
    # graph
    graph: Optional[FigureGraph] = None
    # lines (column_labels name the points along x, x_values place them)
    series: Optional[list[FigureSeries]] = Field(default=None, max_length=MAX_FIGURE_SERIES)
    x_values: Optional[list[float]] = Field(default=None, max_length=MAX_FIGURE_LINE_POINTS)
    references: list[FigureReference] = Field(default_factory=list, max_length=8, description="lines, histogram: a line at a y or an x; heatmap: between rows or columns")
    log_x: bool = False
    log_y: bool = False
    y_min: Optional[float] = Field(default=None, description="lines, bars: the value axis's low end")
    y_max: Optional[float] = Field(default=None, description="lines, bars: the value axis's high end")
    # histogram
    edges: Optional[list[float]] = Field(default=None, max_length=MAX_FIGURE_BINS + 1)
    histograms: Optional[list[FigureHistogram]] = Field(default=None, max_length=6)
    # tokens
    texts: Optional[list[FigureText]] = Field(default=None, max_length=MAX_FIGURE_TEXTS)


MAX_BATCH_FIGURES = 64


class BatchExportRequest(BaseModel):
    """Request to export multiple figures as ZIP."""
    exports: list[dict] = Field(..., max_length=MAX_BATCH_FIGURES, description="List of export requests")


class SpanInfo(BaseModel):
    """One of a preset's figure widths."""
    key: str
    label: str
    inches: float


class PresetInfo(BaseModel):
    """A venue preset: the widths a figure takes there and how its type is set."""
    key: str
    name: str
    group: str
    spans: list[SpanInfo]
    max_height: float
    font: str
    label_size: float
    tick_size: float
    dpi: int
    titled: bool
    source: str
    note: str


# ============= Helper Functions =============

def _stored_summary(activation_id: str, user_id: int) -> dict:
    """Summary (no tensors) of the user's stored activations, or 404."""
    summary = activation_store.get_activation_summary(activation_id, user_id)
    if summary is None:
        raise HTTPException(
            status_code=404,
            detail=f"Activations not found: {activation_id}"
        )
    return summary


def get_attention_matrix(activation_id: str, layer: int, user_id: int) -> tuple[np.ndarray, list[str]]:
    """Get attention matrix from the user's stored activations."""
    # Try patching engine first (for captured activations)
    engine = get_patching_engine()
    captured = engine.get_captured_activations(activation_id, user_id)

    if captured is not None:
        # Look for attention weights in captured activations
        attn_key = f"layer_{layer}_attn_weights"
        if attn_key not in captured.activations:
            # Try alternative key formats
            for key in captured.activations:
                if f"layer_{layer}" in key and ("attn" in key or "attention" in key):
                    if "weight" in key or "pattern" in key:
                        attn_key = key
                        break

        if attn_key not in captured.activations:
            raise HTTPException(
                status_code=404,
                detail=f"Attention weights not found for layer {layer}"
            )

        attn_weights = captured.activations[attn_key]
        tokens = captured.decoded_tokens or [f"t{i}" for i in range(attn_weights.shape[-1])]
        return attn_weights, tokens

    # Try activation store (activations from a generation)
    summary = _stored_summary(activation_id, user_id)
    num_layers = summary["num_layers"]
    if layer < 0 or layer >= num_layers:
        raise HTTPException(
            status_code=404,
            detail=f"Layer {layer} not found (have {num_layers} layers)"
        )

    attn_weights = activation_store.get_layer_array(activation_id, layer, "attn_weights", user_id)
    if attn_weights is None:
        raise HTTPException(
            status_code=404,
            detail=f"Attention weights not found for layer {layer}"
        )

    # Label with the decoded tokens (the attention covers them all; fall back to positions
    # if they don't match)
    seq_len = attn_weights.shape[-1]
    tokens = summary["metadata"].get("decoded_tokens") or []
    if len(tokens) >= seq_len:
        tokens = tokens[len(tokens) - seq_len:]
    else:
        tokens = [f"t{i}" for i in range(seq_len)]

    return attn_weights, tokens


def _heads(attn_weights: np.ndarray) -> np.ndarray:
    """A layer's attention as [heads, seq, seq] (stored with or without a batch axis)."""
    weights = np.asarray(attn_weights)
    if weights.ndim == 4:
        return weights[0]
    if weights.ndim == 3:
        return weights
    if weights.ndim == 2:
        return weights[None]
    raise HTTPException(status_code=400, detail="Unexpected attention weight shape")


def _head(attn_weights: np.ndarray, head: int) -> np.ndarray:
    heads = _heads(attn_weights)
    if head >= heads.shape[0]:
        raise HTTPException(status_code=400, detail=f"Heads run from 0 to {heads.shape[0] - 1}")
    return heads[head]


def _readout(activation_id: str, name: str, user_id: int) -> tuple[dict, dict]:
    """A stored generation's logit lens or attribution (decoded) and its summary, or 404."""
    summary = _stored_summary(activation_id, user_id)
    readout = activation_store.get_readout(activation_id, name, user_id)
    if readout is None:
        raise HTTPException(
            status_code=404,
            detail="This generation was captured without it. Generate again to see it.",
        )
    return readout, summary


def _position_tokens(summary: dict, seq_len: int) -> list[str]:
    """The sequence's decoded tokens (positions as text if they aren't stored)."""
    tokens = summary["metadata"].get("decoded_tokens") or []
    return list(tokens) if len(tokens) == seq_len else [str(i) for i in range(seq_len)]


def _style(config: ExportConfig) -> FigureStyle:
    """The figure's style from the request's configuration, or 400."""
    venue = VENUES.get(config.preset)
    if venue is None:
        raise HTTPException(status_code=400, detail=f"No preset named {config.preset}")
    if config.span is not None and not venue.has_span(config.span):
        raise HTTPException(status_code=400, detail=f"{venue.name} figures are {venue.span_names()} wide")
    try:
        return figure_style(
            preset=config.preset,
            span=config.span,
            width=config.width,
            height=config.height,
            dpi=config.dpi,
            titled=config.show_title,
            transparent=config.transparent,
            format=config.format,
        )
    except FigureSizeError as error:
        raise HTTPException(status_code=400, detail=str(error))


def _colormap(name: Optional[str]) -> Optional[str]:
    if name is not None and name not in matplotlib.colormaps:
        raise HTTPException(status_code=400, detail=f"No colormap named {name}")
    return name


async def _figure_file(config: ExportConfig, style: FigureStyle, draw: Callable[[], Figure]) -> bytes:
    """Draw the figure off the event loop."""
    return await run_in_threadpool(render, style, config.format, draw)


def _download(data: bytes, config: ExportConfig, name: str) -> Response:
    return Response(
        content=data,
        media_type=MEDIA_TYPES[config.format],
        headers={"Content-Disposition": f"attachment; filename={name}.{config.format}"},
    )


def _attention_figure(request: AttentionHeatmapRequest, style: FigureStyle, matrix: np.ndarray, tokens: list[str]) -> Callable[[], Figure]:
    """One head's attention pattern: rows attend to columns."""
    labels = tokens if request.token_labels == "text" else [str(i) for i in range(matrix.shape[-1])]
    return lambda: figures.heatmap(
        style,
        matrix,
        row_labels=labels,
        column_labels=labels,
        title=request.title or f"Layer {request.layer}, head {request.head}",
        xlabel="To token",
        ylabel="From token",
        value_label="Attention weight",
        diverging=False,
        colormap=request.colormap,
        vmin=0.0,
        show_values=request.show_values,
        square=True,
        show_colorbar=request.show_colorbar,
    )


# ============= API Endpoints =============

@router.get("/presets")
async def list_presets() -> list[PresetInfo]:
    """
    List the venue presets, in the order they're offered.

    Returns:
        Each preset's widths and type
    """
    return [
        PresetInfo(
            key=venue.key,
            name=venue.name,
            group=venue.group,
            spans=[SpanInfo(key=span.key, label=span.label, inches=span.inches) for span in venue.spans],
            max_height=venue.max_height,
            font=TYPEFACES[venue.typeface].name,
            label_size=venue.label_size,
            tick_size=venue.tick_size,
            dpi=venue.dpi,
            titled=venue.titled,
            source=venue.source,
            note=venue.note,
        )
        for venue in VENUES.values()
    ]


@router.post("/attention-heatmap")
async def export_attention_heatmap(
    request: AttentionHeatmapRequest,
    current_user: User = Depends(get_current_user),
) -> Response:
    """
    Export attention heatmap as publication-ready figure.

    Args:
        request: AttentionHeatmapRequest with activation_id, layer, head, and config

    Returns:
        Image file in requested format
    """
    style = _style(request.config)
    _colormap(request.colormap)
    attn_weights, tokens = get_attention_matrix(request.activation_id, request.layer, current_user.id)
    matrix = _head(attn_weights, request.head)

    data = await _figure_file(request.config, style, _attention_figure(request, style, matrix, tokens))
    return _download(data, request.config, f"attention_L{request.layer}_H{request.head}")


@router.post("/attention-heatmap/multi-head")
async def export_multi_head_heatmap(
    request: MultiHeadHeatmapRequest,
    current_user: User = Depends(get_current_user),
) -> Response:
    """
    Export a layer's heads as one figure of small attention maps on a shared color scale.

    Args:
        request: MultiHeadHeatmapRequest with activation_id, layer, and config

    Returns:
        Image file in requested format
    """
    style = _style(request.config)
    _colormap(request.colormap)
    attn_weights, tokens = get_attention_matrix(request.activation_id, request.layer, current_user.id)
    matrices = _heads(attn_weights)
    heads = request.heads if request.heads else list(range(matrices.shape[0]))
    if any(head < 0 or head >= matrices.shape[0] for head in heads):
        raise HTTPException(status_code=400, detail=f"Heads run from 0 to {matrices.shape[0] - 1}")

    data = await _figure_file(request.config, style, lambda: figures.attention_grid(
        style,
        matrices,
        heads=heads,
        tokens=tokens if request.token_labels == "text" else None,
        title=request.title or f"Layer {request.layer} attention heads",
        colormap=request.colormap,
        columns=request.cols,
    ))
    return _download(data, request.config, f"attention_L{request.layer}_multihead")


@router.post("/logit-lens")
async def export_logit_lens(
    request: LogitLensRequest,
    current_user: User = Depends(get_current_user),
) -> Response:
    """
    Export a generation's logit lens as a publication-ready figure: the embeddings and each
    layer's output by position, colored by the probability each gives the next token (or the
    model's final prediction).

    Returns:
        Image file in requested format
    """
    style = _style(request.config)
    _colormap(request.colormap)
    lens, summary = _readout(request.activation_id, "logit_lens", current_user.id)
    seq_len = lens["seq_len"]
    end = min(request.end if request.end is not None else seq_len, seq_len)
    if request.start >= end:
        raise HTTPException(status_code=400, detail=f"Positions run from 0 to {seq_len - 1}")
    span = slice(request.start, end)

    probabilities = lens[f"{request.color_by}_prob"][:, span]
    top_ids = lens["top_ids"][:, span, 0].astype(int)
    texts = lens["tokens"]
    tokens = _position_tokens(summary, seq_len)[span]

    data = await _figure_file(request.config, style, lambda: figures.logit_lens(
        style,
        probabilities=probabilities,
        top_tokens=[[texts.get(str(i), "") for i in row] for row in top_ids] if request.show_tokens else None,
        row_labels=["Emb"] + [f"L{i}" for i in range(lens["rows"] - 1)],
        position_labels=tokens if request.token_labels == "text" else [str(i) for i in range(request.start, end)],
        title=request.title or "Logit lens",
        colorbar_label="P(next token)" if request.color_by == "target" else "P(final prediction)",
        colormap=request.colormap,
        show_colorbar=request.show_colorbar,
    ))
    return _download(data, request.config, "logit_lens")


@router.post("/logit-attribution")
async def export_logit_attribution(
    request: LogitAttributionRequest,
    current_user: User = Depends(get_current_user),
) -> Response:
    """
    Export one position's logit attribution as a publication-ready figure: what the
    embeddings, each layer's attention and MLP, and every head wrote toward the logit of the
    token that came next.

    Returns:
        Image file in requested format
    """
    style = _style(request.config)
    attribution, summary = _readout(request.activation_id, "logit_attribution", current_user.id)
    seq_len = attribution["seq_len"]
    position = request.position
    if position >= seq_len:
        raise HTTPException(status_code=400, detail=f"Positions run from 0 to {seq_len - 1}")

    title = request.title
    if title is None:
        token = _position_tokens(summary, seq_len)[position]
        target = attribution["tokens"].get(str(attribution["target_ids"][position]), "")
        title = f"Logit attribution: {figure_text(token, 16)} → {figure_text(target, 16)}"

    data = await _figure_file(request.config, style, lambda: figures.logit_attribution(
        style,
        embed=float(attribution["embed"][position]),
        attn=attribution["attn"][position],
        mlp=attribution["mlp"][position],
        heads=attribution["heads"][position],
        title=title,
    ))
    return _download(data, request.config, f"logit_attribution_{position}")


def _numbers(values: list[Optional[float]]) -> list[Optional[float]]:
    """None for what isn't a number to draw."""
    return [None if v is None or not math.isfinite(v) else v for v in values]


def _data_figure(request: DataFigureRequest, style: FigureStyle) -> Callable[[], Figure]:
    """What draws the requested chart, or 400 when its data doesn't fit together."""
    def bad(detail: str) -> HTTPException:
        return HTTPException(status_code=400, detail=detail)

    colormap = _colormap(request.colormap)
    title = request.title

    if request.kind == "heatmap":
        values = request.values or []
        if not values or not values[0] or any(len(row) != len(values[0]) for row in values):
            raise bad("A heatmap needs rows of equal length")
        if len(values[0]) > MAX_FIGURE_COLUMNS:
            raise bad(f"A heatmap holds up to {MAX_FIGURE_COLUMNS} columns")
        for labels, count in ((request.row_labels, len(values)), (request.column_labels, len(values[0]))):
            if labels is not None and len(labels) != count:
                raise bad("A heatmap's labels don't match its size")
        notes = request.annotations
        if notes is not None and (len(notes) != len(values) or any(len(row) != len(values[0]) for row in notes)):
            raise bad("A heatmap's annotations don't match its size")
        outlined = request.outlined or []
        if any(len(cell) != 2 or not (0 <= cell[0] < len(values) and 0 <= cell[1] < len(values[0])) for cell in outlined):
            raise bad("A heatmap's outlined cells are [row, column] within it")
        marked = request.marked_columns or []
        if any(not 0 <= column < len(values[0]) for column in marked):
            raise bad("A heatmap's marked columns are within it")
        grid = np.array([[np.nan if v is None else v for v in row] for row in values], dtype=float)
        return lambda: figures.heatmap(
            style, grid,
            row_labels=request.row_labels,
            column_labels=request.column_labels,
            title=title or "Effects",
            xlabel=request.x_label or "Position",
            ylabel=request.y_label or "Layer",
            value_label=request.value_label,
            diverging=request.diverging is not False,
            colormap=colormap,
            vmin=request.vmin,
            vmax=request.vmax,
            annotations=notes,
            show_values=request.show_values,
            square=request.square,
            center=request.center,
            outlined=outlined,
            marked_columns=marked,
            references=[reference.model_dump() for reference in request.references],
        )

    if request.kind == "scatter":
        groups = [group.model_dump() for group in request.groups or []]
        if not groups:
            if not request.x or not request.y:
                raise bad("A scatter needs points")
            groups = [{"x": request.x, "y": request.y, "errors": request.errors}]
        for group in groups:
            count = len(group["x"])
            if len(group["y"]) != count or any(
                group.get(key) is not None and len(group[key]) != count for key in ("z", "errors", "labels", "values")
            ):
                raise bad("A scatter needs as many x values as y values")
        if sum(len(group["x"]) for group in groups) > MAX_SCATTER_POINTS:
            raise bad(f"A scatter holds up to {MAX_SCATTER_POINTS} points")
        if any(len(segment) != 4 for segment in request.segments or []):
            raise bad("A scatter's segments are [x1, y1, x2, y2]")
        legacy = not request.groups
        identity = request.identity if request.identity is not None else legacy
        return lambda: figures.scatter(
            style, groups,
            title=title or ("Attribution vs. activation patching" if legacy else ""),
            xlabel=request.x_label or ("Attribution estimate" if legacy else ""),
            ylabel=request.y_label or ("Exact patching effect" if legacy else ""),
            identity=identity,
            zero_lines=request.zero_lines,
            equal=request.equal,
            note=request.note,
            value_label=request.value_label,
            colormap=colormap or "viridis",
            zlabel=request.z_label,
            segments=request.segments,
            elev=request.elev,
            azim=request.azim,
            show_colorbar=request.show_colorbar,
            vmin=request.vmin,
            vmax=request.vmax,
        )

    if request.kind == "lines":
        series = request.series or []
        if not series:
            raise bad("A line chart needs series")
        count = len(series[0].values)
        for entry in series:
            for values in (entry.values, entry.lower, entry.upper, entry.errors):
                if values is not None and len(values) != count:
                    raise bad("A line chart needs series of equal length")
        if request.column_labels is not None and len(request.column_labels) != count:
            raise bad("A line chart's labels don't match its points")
        if request.x_values is not None and len(request.x_values) != count:
            raise bad("A line chart's positions don't match its points")
        if request.log_x and (request.x_values is None or min(request.x_values) <= 0):
            raise bad("A logarithmic axis needs positions above zero")
        drawn = [
            {**entry.model_dump(), **{key: _numbers(getattr(entry, key)) for key in ("values", "lower", "upper", "errors") if getattr(entry, key) is not None}}
            for entry in series
        ]
        return lambda: figures.lines(
            style, drawn,
            x=request.x_values,
            x_labels=request.column_labels,
            title=title or "By layer",
            xlabel=request.x_label or "Layer",
            ylabel=request.y_label or "Value",
            references=[reference.model_dump() for reference in request.references],
            log_x=request.log_x,
            log_y=request.log_y,
            y_min=request.y_min,
            y_max=request.y_max,
        )

    if request.kind == "histogram":
        edges, sets = request.edges or [], request.histograms or []
        if len(edges) < 2 or not sets or any(len(entry.counts) != len(edges) - 1 for entry in sets):
            raise bad("A histogram needs one more edge than it has bins")
        if any(b <= a for a, b in zip(edges, edges[1:])):
            raise bad("A histogram's edges must rise")
        if request.log_x and edges[0] <= 0:
            raise bad("A logarithmic axis needs edges above zero")
        return lambda: figures.histogram(
            style, edges, [entry.model_dump() for entry in sets],
            title=title,
            xlabel=request.x_label,
            ylabel=request.y_label or "Count",
            log_x=request.log_x,
            log_y=request.log_y,
            references=[reference.model_dump() for reference in request.references],
        )

    if request.kind == "tokens":
        texts = request.texts or []
        if not texts or any(len(text.tokens) != len(text.values) for text in texts):
            raise bad("Each text needs a value per token")
        if sum(len(text.tokens) for text in texts) > MAX_FIGURE_TOKENS:
            raise bad(f"A figure holds up to {MAX_FIGURE_TOKENS} tokens")
        return lambda: figures.token_strip(
            style, [text.model_dump() for text in texts],
            title=title,
            value_label=request.value_label,
            diverging=bool(request.diverging),
            colormap=colormap,
            vmin=request.vmin,
            vmax=request.vmax,
        )

    if request.kind == "graph":
        graph = request.graph
        if graph is None:
            raise bad("A graph figure needs a graph")
        count = len(graph.nodes)
        for node in graph.nodes:
            if node.position >= len(graph.tokens) or (node.kind in ("feature", "error") and (node.layer is None or node.layer >= graph.num_layers)):
                raise bad("A graph's nodes don't fit its tokens and layers")
        if any(len(edge) != 4 or not (0 <= edge[0] < count and 0 <= edge[1] < count) for edge in graph.edges):
            raise bad("A graph's edges are [source, target, weight, share] between its nodes")
        return lambda: figures.circuit_graph(
            style,
            tokens=graph.tokens,
            num_layers=graph.num_layers,
            target=graph.target,
            nodes=[node.model_dump() for node in graph.nodes],
            edges=graph.edges,
            title=title or "Attribution graph",
        )

    if not request.bars:
        raise bad("A bar chart needs bars")
    return lambda: figures.bars(
        style, [bar.model_dump() for bar in request.bars],
        title=title or "Ablation",
        xlabel=request.x_label,
        # Sideways, y_label names the bars: there's nothing to say when the page doesn't
        ylabel=request.y_label or ("" if request.horizontal else "Metric"),
        baseline=request.baseline,
        baseline_label=request.baseline_label,
        horizontal=request.horizontal,
        show_values=request.show_values,
        value_min=request.y_min,
        value_max=request.y_max,
    )


@router.post("/figure")
async def export_data_figure(
    request: DataFigureRequest,
    current_user: User = Depends(get_current_user),
) -> Response:
    """
    Export a chart as a publication-ready figure, from the data its page sends: a heatmap
    (effects by layer and position or head, a similarity matrix), a scatter (estimates against
    exact effects, a projection with its classes), bars (ablated metrics, an intervention next to
    its controls, ranked features), lines (a profile over layers with its controls and bands, a
    dose response, a loss curve), a histogram, text with its tokens colored by a value, or an
    attribution graph.

    Returns:
        Image file in requested format
    """
    style = _style(request.config)
    draw = _data_figure(request, style)
    data = await _figure_file(request.config, style, draw)
    return _download(data, request.config, f"figure_{request.kind}")


@router.post("/batch")
async def export_batch(
    request: BatchExportRequest,
    current_user: User = Depends(get_current_user),
) -> Response:
    """
    Export multiple figures as a ZIP archive.

    Args:
        request: BatchExportRequest with list of export requests

    Returns:
        ZIP file containing all exported figures
    """
    zip_buffer = BytesIO()

    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for i, export_req in enumerate(request.exports):
            export_type = export_req.get("type", "attention-heatmap")

            try:
                if export_type == "attention-heatmap":
                    req = AttentionHeatmapRequest(**export_req)
                    style = _style(req.config)
                    _colormap(req.colormap)
                    attn_weights, tokens = get_attention_matrix(req.activation_id, req.layer, current_user.id)
                    matrix = _head(attn_weights, req.head)
                    image_bytes = await _figure_file(req.config, style, _attention_figure(req, style, matrix, tokens))
                    filename = f"attention_L{req.layer}_H{req.head}.{req.config.format}"

                else:
                    continue

                zip_file.writestr(filename, image_bytes)

            except Exception as e:
                # Skip failed exports but continue
                print(f"Failed to export item {i}: {e}")
                continue

    zip_buffer.seek(0)

    return Response(
        content=zip_buffer.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": "attachment; filename=figures_export.zip"
        }
    )
