"""The look the documentation's matplotlib figures share: colours, axes and rendering to an image.

``scripts/sonar_figures.py`` and ``scripts/motor_figures.py`` load it by path (``scripts/`` is not a
package) with :func:`load`'s three lines; ``scripts/make_doc_media.py`` draws their figures. Plain
functions only, for the same reason the figure scripts avoid dataclasses: nothing here is registered in
``sys.modules``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

DPI = 100
# Colours: the first three categorical slots (they stay apart for colour-blind readers when all are on
# screen together), grey ink for everything that is not data.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, LIGHT = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def style(ax: Axes, title: str) -> None:
    """Title an axes on the left and quiet everything that is not data."""
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LIGHT)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def legend(ax: Axes, **options: Any) -> None:
    """A small frameless legend in muted ink, above the data."""
    drawn = ax.legend(fontsize=7.5, frameon=False, labelcolor=MUTED, **options)
    drawn.set_zorder(5)


def render(size: tuple[float, float], draw: Callable[[Figure], None]) -> Image.Image:
    """A ``size``-inch figure drawn by ``draw``, as an RGB image.

    Raises:
        ImportError: matplotlib is not installed.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, dpi=DPI, layout="constrained")
    FigureCanvasAgg(fig)
    draw(fig)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())  # type: ignore[attr-defined]
    return Image.fromarray(rgba).convert("RGB")
