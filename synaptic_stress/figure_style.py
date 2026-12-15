"""Shared labels, units and export settings for the study figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

FAULT_LABEL = {"lrs": "SSALRS", "hrs": "SSAHRS", "mrs": "SSAMRS"}
STRATEGY_LABEL = {
    "no_remap": "No redistribution",
    "spread_stress": "Continuous redistribution",
    "spread_until_failure": "Redistribution until first failure",
}
STYLE = {
    "no_remap": ("#D55E00", "-", "o"),
    "spread_stress": ("#0072B2", "--", "s"),
    "spread_until_failure": ("#009E73", "-.", "^"),
}


def style_axis(ax, last_cycle):
    ax.set_xlim(0.5, last_cycle + 0.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def save_png(fig, path):
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
