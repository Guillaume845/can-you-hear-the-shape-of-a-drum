"""Matplotlib helpers with one consistent visual style for every figure."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .mesh import Mesh

# categorical identities, always in this order
DRUM_A = "#257de0"
DRUM_B = "#f47230"
SQUARE = "#00b894"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e4e4e4"
MESH_LINE = "#9a9a9a"

# diverging: blue <-> red around a neutral gray (displacement up / down)
MEMBRANE = LinearSegmentedColormap.from_list(
    "membrane", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f5a3a3", "#ec4647", "#8f1d1e"]
)
# sequential, one hue light -> dark (error indicators)
INDICATOR = LinearSegmentedColormap.from_list(
    "indicator", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)


def use_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "lines.markersize": 6,
            "mathtext.fontset": "cm",
        }
    )


def triangulation(mesh: Mesh) -> mtri.Triangulation:
    return mtri.Triangulation(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.triangles)


def clean_axes(ax) -> None:
    ax.set_aspect("equal")
    ax.set_axis_off()


def outline(ax, vertices, color=INK, lw=1.4) -> None:
    v = np.vstack([vertices, vertices[:1]])
    ax.plot(v[:, 0], v[:, 1], color=color, lw=lw, solid_joinstyle="round")


def plot_mesh(ax, mesh: Mesh, color=MESH_LINE, lw=0.3) -> None:
    ax.triplot(triangulation(mesh), color=color, lw=lw)
    clean_axes(ax)


def plot_field(ax, mesh: Mesh, values, cmap=MEMBRANE, vmax=None, symmetric=True, **kw):
    """Smooth (Gouraud) plot of a P1 field."""
    values = np.asarray(values)
    if vmax is None:
        vmax = np.abs(values).max() or 1.0
    vmin = -vmax if symmetric else values.min()
    art = ax.tripcolor(triangulation(mesh), values, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax, **kw)
    clean_axes(ax)
    return art


def plot_indicator(ax, mesh: Mesh, eta2, **kw):
    """Per-triangle error indicators on a log scale."""
    eta = np.sqrt(np.maximum(eta2, 1e-300))
    art = ax.tripcolor(
        triangulation(mesh),
        facecolors=np.log10(eta),
        cmap=INDICATOR,
        edgecolors=MESH_LINE,
        linewidth=0.15,
        **kw,
    )
    clean_axes(ax)
    return art


def slope_marker(ax, x0, y0, slope, length=0.5, label=None, color=INK_2):
    """A small dashed reference line of given log-log slope starting at (x0, y0)."""
    x1 = x0 * 10**length
    y1 = y0 * (x1 / x0) ** slope
    ax.plot([x0, x1], [y0, y1], ls="--", lw=1.2, color=color)
    if label:
        ax.annotate(label, (x1, y1), xytext=(4, 0), textcoords="offset points", color=color, va="center", fontsize=9)


def tidy_log_axes(ax) -> None:
    """Label only the decades on log axes (minor tick labels collide)."""
    for axis in (ax.xaxis, ax.yaxis):
        if axis.get_scale() == "log":
            axis.set_minor_formatter(mpl.ticker.NullFormatter())
            axis.set_major_locator(mpl.ticker.LogLocator(base=10))


def save(fig, path) -> None:
    fig.savefig(path, facecolor="white")
    plt.close(fig)
