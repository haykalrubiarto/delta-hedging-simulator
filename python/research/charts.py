"""The look shared by every chart in the README: colored cards in the style of the live demo."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results"
# Same colors as web/index.html. Blue is the better hedge, red is hedging on a clock, yellow marks a result.
INK, MUTED, GRID, GREY = "#17171c", "#4a4a50", "#17171c24", "#9fa3a4"
BLUE, RED, YELLOW, SHADE = "#1846b8", "#b81f36", "#ffe04a", "#bccaf0"
STONE, PALE, COOL = "#dddcd7", "#ecebe7", "#d2d8da"
plt.rcParams.update({
    "figure.dpi": 170, "font.family": ["Avenir Next", "Helvetica Neue", "Arial", "sans-serif"], "font.size": 12,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.facecolor": "none", "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.9,
    **{f"axes.spines.{side}": False for side in ("top", "right", "bottom", "left")},
    **{f"{axis}tick.{kind}.size": 0 for axis in "xy" for kind in ("major", "minor")},
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False})


def panel(width, height, color, title="", note=""):
    """A colored card with its heading. Sizes are in inches."""
    fig = plt.figure(figsize=(width, height), facecolor=color)
    write(fig, 0.4, 0.38, title, fontsize=18, weight=600)
    write(fig, 0.4, 0.82, note, color=MUTED)
    return fig


def write(fig, x, y, text, **style):
    """Text whose top left corner is x, y inches from the top left of the card."""
    w, h = fig.get_size_inches()
    return fig.text(x / w, 1 - y / h, text, va="top", **style)


def plot_area(fig, x, y, width, height):
    w, h = fig.get_size_inches()
    return fig.add_axes((x / w, 1 - (y + height) / h, width / w, height / h))


def percent_axis(axis, ticks):
    axis.set_ticks(ticks, [f"{t:g}%" for t in ticks])
    axis.set_minor_locator(matplotlib.ticker.NullLocator())


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
