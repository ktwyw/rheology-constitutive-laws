"""Publication figure style shared across all notebooks and gallery scripts.

Follows the house visual design of the other books in this series:
boxed four-spine axes (1.0 pt), inward major and minor ticks on all four sides,
frameless legends, constrained layout, bold in-axes ``(a)``, ``(b)`` panel labels,
at most two panels per row, and the 14-stop diverging palette adapted from
Josey, S. A. et al., Nature 636, 635-639 (2024), https://doi.org/10.1038/s41586-024-08368-y.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

from ._validation import as_int_param, as_real_float

# 14-stop diverging RGB palette adapted from Josey, S. A. et al., Nature 636, 635-639 (2024)
# (cool plum -> indigo -> cobalt -> cerulean -> pale ice -> pale peach -> coral -> crimson -> carmine).
JOSEY_RGB = (
    (128, 46, 128),   # 0  plum
    (89, 51, 115),    # 1  deep violet
    (77, 51, 153),    # 2  indigo
    (77, 102, 179),   # 3  cobalt blue
    (77, 153, 191),   # 4  cerulean
    (153, 204, 230),  # 5  sky blue
    (224, 236, 243),  # 6  pale ice
    (251, 229, 216),  # 7  pale peach
    (251, 204, 180),  # 8  soft apricot
    (245, 170, 137),  # 9  salmon peach
    (228, 128, 102),  # 10 warm coral
    (208, 85, 72),    # 11 vermilion
    (184, 37, 49),    # 12 crimson
    (153, 26, 38),    # 13 deep carmine
)

JOSEY_COLORS = tuple(f"#{r:02x}{g:02x}{b:02x}" for r, g, b in JOSEY_RGB)

JOSEY_CMAP = LinearSegmentedColormap.from_list(
    "josey2024",
    [(r / 255.0, g / 255.0, b / 255.0) for r, g, b in JOSEY_RGB],
    N=256,
)
JOSEY_CMAP_R = JOSEY_CMAP.reversed("josey2024_r")
if "josey2024" not in mpl.colormaps:
    mpl.colormaps.register(JOSEY_CMAP, name="josey2024")
if "josey2024_r" not in mpl.colormaps:
    mpl.colormaps.register(JOSEY_CMAP_R, name="josey2024_r")

COLORS = {
    "plum": JOSEY_COLORS[0],        # #802e80
    "violet": JOSEY_COLORS[1],      # #593373
    "indigo": JOSEY_COLORS[2],      # #4d3399
    "cobalt": JOSEY_COLORS[3],      # #4d66b3
    "cerulean": JOSEY_COLORS[4],    # #4d99bf
    "sky": JOSEY_COLORS[5],         # #99cce6
    "ice": JOSEY_COLORS[6],         # #e0ecf3  (shaded bands / light fills)
    "peach": JOSEY_COLORS[7],       # #fbe5d8  (shaded bands / light fills)
    "apricot": JOSEY_COLORS[8],     # #fbccb4
    "salmon": JOSEY_COLORS[9],      # #f5aa89
    "coral": JOSEY_COLORS[10],      # #e48066
    "vermilion": JOSEY_COLORS[11],  # #d05548
    "crimson": JOSEY_COLORS[12],    # #b82531
    "carmine": JOSEY_COLORS[13],    # #991a26
}

# Default categorical cycle: high-contrast stops alternating cool and warm
LINE_CYCLE = (
    COLORS["cobalt"],
    COLORS["crimson"],
    COLORS["cerulean"],
    COLORS["coral"],
    COLORS["plum"],
    COLORS["carmine"],
    COLORS["indigo"],
    COLORS["vermilion"],
)

# High-contrast ordered progressions (cool -> warm) for parametric sweeps on white backgrounds
_ORDERED = {
    1: (COLORS["cobalt"],),
    2: (COLORS["cobalt"], COLORS["crimson"]),
    3: (COLORS["indigo"], COLORS["cerulean"], COLORS["crimson"]),
    4: (COLORS["indigo"], COLORS["cerulean"], COLORS["coral"], COLORS["carmine"]),
    5: (COLORS["plum"], COLORS["cobalt"], COLORS["cerulean"], COLORS["coral"], COLORS["carmine"]),
    6: (
        COLORS["plum"],
        COLORS["indigo"],
        COLORS["cerulean"],
        COLORS["salmon"],
        COLORS["vermilion"],
        COLORS["carmine"],
    ),
}

__all__ = [
    "COLORS",
    "JOSEY_CMAP",
    "JOSEY_CMAP_R",
    "JOSEY_COLORS",
    "JOSEY_RGB",
    "LINE_CYCLE",
    "figure",
    "palette",
    "panel_label",
    "slope_triangle",
    "use_style",
]


def palette(n: int) -> list[str]:
    """Return ``n`` high-contrast hex colors ordered cool-to-warm along the Josey 2024 colormap."""
    n_val = as_int_param(n, "n", min_value=1)
    if n_val in _ORDERED:
        return list(_ORDERED[n_val])
    n_cool = n_val // 2
    n_warm = n_val - n_cool
    ts = np.concatenate([np.linspace(0.0, 0.35, n_cool), np.linspace(0.74, 1.0, n_warm)])
    return [mpl.colors.to_hex(JOSEY_CMAP(float(t))) for t in ts]


def use_style(dpi: int = 180) -> None:
    """Configure Matplotlib with boxed axes, inward 4-side ticks, constrained layout, and Josey 2024 colors."""
    dpi_val = as_real_float(dpi, "dpi", positive=True)
    mpl.rcParams.update({
        "figure.dpi": dpi_val,
        "savefig.dpi": 200,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.constrained_layout.use": True,
        "axes.prop_cycle": cycler(color=LINE_CYCLE),
        "image.cmap": "josey2024",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.linewidth": 1.0,
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "mathtext.fontset": "dejavusans",
    })


def panel_label(ax, text: str, x: float = 0.03, y: float = 0.95, **kw):
    """Place a bold panel label such as ``'(a)'`` or ``'(b)'`` inside the axes.

    Vertical alignment defaults to ``'bottom'`` when ``y < 0.5`` (preventing clipping
    into the bottom spine/ticks) and ``'top'`` otherwise; horizontal alignment switches
    to ``'right'`` when ``x > 0.9`` so far-right labels stay inside the right spine.
    """
    x_val = as_real_float(x, "x")
    y_val = as_real_float(y, "y")
    ha = kw.pop("ha", "right" if x_val > 0.9 else "left")
    va = kw.pop("va", "bottom" if y_val < 0.5 else "top")
    fontweight = kw.pop("fontweight", "bold")
    return ax.text(x_val, y_val, text, transform=ax.transAxes, ha=ha, va=va, fontweight=fontweight, **kw)


def slope_triangle(
    ax,
    x0: float,
    y0: float,
    slope: float,
    width_decades: float = 0.45,
    label: str | None = None,
    above: bool = False,
    color: str = "#555555",
) -> None:
    """Draw a compact power-law slope triangle on log-log axes anchored at ``(x0, y0)``."""
    x0_val = as_real_float(x0, "x0", positive=True)
    y0_val = as_real_float(y0, "y0", positive=True)
    slope_val = as_real_float(slope, "slope")
    w_val = as_real_float(width_decades, "width_decades", positive=True)
    x1 = x0_val * (10.0**w_val)
    y1 = y0_val * (10.0 ** (slope_val * w_val))
    tx = float(np.sqrt(x0_val * x1))
    if above:
        if slope_val >= 0.0:
            xs = [x0_val, x0_val, x1, x0_val]
            ys = [y0_val, y1, y1, y0_val]
            y_leg = y1
        else:
            xs = [x0_val, x1, x1, x0_val]
            ys = [y0_val, y0_val, y1, y0_val]
            y_leg = y0_val
        dy_pt, va = 3.5, "bottom"
    else:
        if slope_val >= 0.0:
            xs = [x0_val, x1, x1, x0_val]
            ys = [y0_val, y0_val, y1, y0_val]
            y_leg = y0_val
        else:
            xs = [x0_val, x0_val, x1, x0_val]
            ys = [y0_val, y1, y1, y0_val]
            y_leg = y1
        dy_pt, va = -3.5, "top"
    ax.plot(xs, ys, "-", color=color, lw=1.0, zorder=2)
    if label is not None:
        ax.annotate(
            label,
            xy=(tx, y_leg),
            xytext=(0.0, dy_pt),
            textcoords="offset points",
            color=color,
            fontsize=8.5,
            ha="center",
            va=va,
        )


def figure(nrows: int = 1, ncols: int = 1, width: float = 6.6, height: float = 2.8, **kw):
    """Return ``(fig, axes)`` in the book's standard publication size (at most 2 panels per row)."""
    nrows_val = as_int_param(nrows, "nrows", min_value=1)
    ncols_val = as_int_param(ncols, "ncols", min_value=1)
    if ncols_val not in (1, 2):
        raise ValueError("ncols must be 1 or 2 (never more than two panels in a row)")
    if width is not None:
        width = as_real_float(width, "width", positive=True)
    if height is not None:
        height = as_real_float(height, "height", positive=True)
    if "figsize" in kw:
        fs = kw.pop("figsize")
        if not isinstance(fs, (tuple, list)) or len(fs) != 2:
            raise ValueError("figsize must be a 2-tuple of positive numbers")
        figsize = (as_real_float(fs[0], "figsize[0]", positive=True), as_real_float(fs[1], "figsize[1]", positive=True))
    else:
        if width is None or height is None:
            raise ValueError("width and height must be positive finite numbers")
        figsize = (width, height)
    return plt.subplots(nrows_val, ncols_val, figsize=figsize, **kw)
