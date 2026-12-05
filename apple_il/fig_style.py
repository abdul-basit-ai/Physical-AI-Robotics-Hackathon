"""Shared look for every figure: one validated colour per policy family, quiet axes, a left-aligned
title + subtitle, a wrapped footnote, and a save() that refuses to write a figure whose text overlaps.

Palette checked with the dataviz validator (light surface, all pairs): CVD dE >= 12.6, normal-vision
dE >= 23. Orange and teal sit under 3:1 contrast on white, so every mark also carries a direct label.
"""
import itertools
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.text import Text  # noqa: E402

FAMILY_COLOUR = {"SmolVLA": "#257de0", "Diffusion": "#f47230", "ACT": "#00b894"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#ececec", "#c2c2c2"
NEUTRAL = "#c9ced6"      # 'before' / comparison marks
LIMIT = "#c0392b"        # threshold lines and their labels
LIMIT_FILL = "#fdf1f0"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],  # a list: glyphs missing in one fall back to the next
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.labelsize": 9.5, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.titlepad": 10,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK,
    "xtick.labelsize": 9, "ytick.labelsize": 9.5, "legend.frameon": False, "legend.fontsize": 9,
    "figure.facecolor": "white", "savefig.facecolor": "white", "errorbar.capsize": 0,
})


def family(run):
    return "ACT" if run.startswith("act") else "Diffusion" if run.startswith("diffusion") else "SmolVLA"


def quiet_grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def category_axis(ax):
    """Horizontal-bar / dumbbell y axis: names only, no spine or tick marks."""
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=6)


def family_handles(families=None):
    return [Patch(color=FAMILY_COLOUR[f], label=f) for f in (families or FAMILY_COLOUR)]


def _px(fig):
    fig.canvas.draw()
    return fig.canvas.get_renderer()


def header(fig, title, subtitle=None, footnote=None, width=125):
    """Title and subtitle above, footnote below, all aligned with the leftmost label of the figure."""
    r = _px(fig)
    boxes = [ax.get_tightbbox(r) for ax in fig.axes if ax.get_visible()]
    boxes += [lg.get_window_extent(r) for lg in fig.legends]
    inv = fig.transFigure.inverted()
    x0 = inv.transform((min(b.x0 for b in boxes), 0))[0]
    top = inv.transform((0, max(b.y1 for b in boxes)))[1]
    bottom = inv.transform((0, min(b.y0 for b in boxes)))[1]
    h = fig.get_figheight() * 72  # points
    y = top + 8 / h
    if subtitle:
        sub = fig.text(x0, y, textwrap.fill(subtitle, width), fontsize=9.5, color=INK2, va="bottom", ha="left")
        y = inv.transform((0, sub.get_window_extent(_px(fig)).y1))[1] + 5 / h
    fig.text(x0, y, title, fontsize=14, weight="bold", color=INK, va="bottom", ha="left")
    if footnote:
        fig.text(x0, bottom - 10 / h, textwrap.fill(footnote, int(width * 1.12)), fontsize=8, color=INK2, va="top",
                 ha="left", linespacing=1.4)


def overlaps(fig, pad=0.5):
    """Pairs of visible text that intersect, and text that runs into a bar."""
    r = _px(fig)
    hidden = set()  # tick labels outside the axis limits keep visible=True but are never drawn
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            drawn = {id(x) for t in axis._update_ticks() for x in (t.label1, t.label2)}
            hidden |= {id(t) for t in axis.get_ticklabels(which="both")} - drawn
            hidden |= {id(t.label1) for t in axis.get_major_ticks() + axis.get_minor_ticks()} - drawn
    texts = [t for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip() and t.get_alpha() != 0 and id(t) not in hidden]
    boxes = [(t, t.get_window_extent(r).expanded(1, 1).padded(-pad)) for t in texts]
    bad = [(a.get_text(), b.get_text()) for (a, ba), (b, bb) in itertools.combinations(boxes, 2) if ba.overlaps(bb)]
    for ax in fig.axes:
        bars = [p.get_window_extent(r) for p in ax.patches if p.get_gid() != "bg" and p.get_visible()]
        legend = ax.get_legend()
        inside = set(map(id, legend.findobj(Text))) if legend else set()
        for t, bt in boxes:
            if t.axes is ax and t.get_gid() != "inbar" and id(t) not in inside:
                bad += [(t.get_text(), "a bar") for bb in bars if bt.overlaps(bb)]
                if legend and bt.overlaps(legend.get_window_extent(r)):
                    bad.append((t.get_text(), "the legend"))
    return bad


def save(fig, path, dpi=200):
    bad = overlaps(fig)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    if bad:
        raise RuntimeError(f"{path.name}: overlapping text {bad[:6]}")
