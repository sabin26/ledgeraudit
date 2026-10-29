"""Figure style and saving: PNG at 300 dpi plus SVG, colour-blind-safe, captions naming source and split.

Colours follow a validated categorical order (adjacent-pair CVD separation checked), a single-hue blue
sequential ramp and a blue/red diverging pair with a grey midpoint. Text uses ink colours, never series
colours; gridlines are recessive hairlines; there is never a second y-axis.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib
from cycler import cycler

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from ledgeraudit.report.tables import _record_caption

CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING_LOW, DIVERGING_MID, DIVERGING_HIGH = "#2a78d6", "#f0efec", "#e34948"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}

SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("ledger_seq", SEQUENTIAL)
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "ledger_div", [DIVERGING_LOW, DIVERGING_MID, DIVERGING_HIGH]
)

STYLE: Any = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "semibold",
    "axes.labelsize": 9,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": cycler(color=CATEGORICAL),
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "legend.labelcolor": INK_SECONDARY,
    "lines.linewidth": 1.5,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "lines.markersize": 5,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "svg.hashsalt": "ledgeraudit",
    "svg.fonttype": "none",
    "path.simplify": False,
}


@contextmanager
def style() -> Iterator[None]:
    with plt.rc_context(STYLE):
        yield


def new_figure(
    width: float = 7.0, height: float = 3.6, ncols: int = 1, nrows: int = 1, **kwargs: Any
) -> tuple[Figure, Any]:
    """A figure in the project style. The style stays active for the plotting calls that follow."""
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), **kwargs)
    return fig, axes


def save_figure(fig: Figure, directory: Path, name: str, caption: str, run_dir: Path | None = None) -> None:
    """Save `name`.png (300 dpi) and `name`.svg to the outputs and the run record; record the caption."""
    targets = [directory] + ([run_dir] if run_dir is not None else [])
    with plt.rc_context(STYLE):
        fig.tight_layout()
        for target in targets:
            target.mkdir(parents=True, exist_ok=True)
            fig.savefig(target / f"{name}.png", dpi=300, metadata={"Software": None})
            fig.savefig(target / f"{name}.svg", metadata={"Date": None, "Creator": None})
            _record_caption(target / "captions.md", name, caption)
    plt.close(fig)


def compact(value: float, _pos: object = None) -> str:
    """Axis tick labels: 0 / 1K / 2.5M / 1.2B."""
    for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= limit:
            text = f"{value / limit:.1f}".rstrip("0").rstrip(".")
            return f"{text}{suffix}"
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.2g}"
