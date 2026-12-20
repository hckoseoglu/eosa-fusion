"""One style for every figure in results/: a warm off-white surface, dark ink, one blue for "ours", one orange for
fusion, grays for references.  `style_axes` strips the box and keeps horizontal grid lines."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, BLUE_LIGHT, BLUE_PALE, ORANGE, GRAY_DARK = "#2a78d6", "#6fa3e0", "#bcd3ee", "#d9822b", "#52514e"
ORANGE_LIGHT = "#ebb67f"  # the light partner of ORANGE, as BLUE_LIGHT is of BLUE (exp8: a stream-trained model on the dataset words)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def new_figure(*args, **kwargs):
    fig, axes = plt.subplots(*args, **kwargs)
    fig.patch.set_facecolor(SURFACE)
    return fig, axes


def style_axes(ax, grid_axis="y", keep_left=False):
    ax.set_facecolor(SURFACE)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("top", "right") + (() if keep_left else ("left",)):
        ax.spines[s].set_visible(False)


def percent_axis(ax, lo, hi, step=10):
    ax.set_ylim(lo, hi)
    ax.set_yticks(range(lo, hi + 1, step))
    ax.set_yticklabels([f"{v}%" for v in range(lo, hi + 1, step)])


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path
