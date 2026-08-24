"""Generate the measured LoCoMo cost--quality Pareto figure."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


DATA = {
    "DS-V4-Flash": {
        "MemGPT": (0.49, 0.252),
        "MemoryBank": (0.41, 0.258),
        "A-MEM": (2.90, 0.252),
        "CostRAG": (1.55, 0.315),
    },
    "DS-V4-Pro": {
        "MemGPT": (5.46, 0.305),
        "MemoryBank": (4.35, 0.318),
        "A-MEM": (41.19, 0.302),
        "CostRAG": (16.52, 0.392),
    },
    "GPT-4o-mini": {
        "MemGPT": (0.53, 0.310),
        "MemoryBank": (0.45, 0.338),
        "A-MEM": (4.63, 0.292),
        "CostRAG": (1.76, 0.413),
    },
    "GPT-5.6 Luna": {
        "MemGPT": (0.86, 0.404),
        "MemoryBank": (0.72, 0.413),
        "A-MEM": (6.97, 0.394),
        "CostRAG": (2.14, 0.458),
    },
}

STYLE = {
    "MemGPT": ("#7A7A7A", "o", 24),
    "MemoryBank": ("#0072B2", "s", 28),
    "A-MEM": ("#E69F00", "^", 30),
    "CostRAG": ("#D55E00", "*", 64),
}

XTICKS = {
    "DS-V4-Flash": [0.5, 1, 3],
    "DS-V4-Pro": [5, 10, 40],
    "GPT-4o-mini": [0.5, 1, 5],
    "GPT-5.6 Luna": [0.75, 2, 7],
}


def pareto_front(points: dict[str, tuple[float, float]]) -> list[tuple[float, float]]:
    """Return nondominated (cost ascending, F1 strictly increasing) points."""
    frontier: list[tuple[float, float]] = []
    best_f1 = float("-inf")
    for cost, f1 in sorted(points.values()):
        if f1 > best_f1:
            frontier.append((cost, f1))
            best_f1 = f1
    return frontier


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Linux Libertine O", "DejaVu Serif"],
        "font.size": 7.2,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.6,
        "xtick.labelsize": 6.7,
        "ytick.labelsize": 6.7,
        "legend.fontsize": 6.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 4, figsize=(6.75, 2.25), sharey=True)
    for ax, (backbone, points) in zip(axes, DATA.items(), strict=True):
        frontier = pareto_front(points)
        assert frontier == [points["MemoryBank"], points["CostRAG"]]
        ax.plot(
            [point[0] for point in frontier],
            [point[1] for point in frontier],
            color="#333333",
            linestyle=(0, (3, 2)),
            linewidth=1.0,
            zorder=1,
        )
        for method, (cost, f1) in points.items():
            color, marker, size = STYLE[method]
            ax.scatter(
                cost, f1, s=size, marker=marker, color=color,
                edgecolor="white", linewidth=0.55, zorder=3,
            )
        ax.set_xscale("log")
        ticks = XTICKS[backbone]
        ax.set_xticks(ticks, [f"${tick:g}" for tick in ticks])
        ax.minorticks_off()
        costs = [cost for cost, _ in points.values()]
        ax.set_xlim(min(costs) * 0.82, max(costs) * 1.22)
        ax.set_ylim(0.235, 0.475)
        ax.set_yticks([0.25, 0.35, 0.45])
        ax.grid(axis="y", color="#B8B8B8", alpha=0.35, linewidth=0.55)
        ax.set_title(backbone, pad=4)
        ax.set_xlabel("Total cost (log scale)")
        ax.tick_params(length=2.3, width=0.6)
    axes[0].set_ylabel("Token F1")

    handles = [
        Line2D(
            [0], [0], marker=STYLE[method][1],
            markersize=5.2 if method != "CostRAG" else 7.2,
            color="none", markerfacecolor=STYLE[method][0],
            markeredgecolor="white", markeredgewidth=0.5, label=method,
        )
        for method in STYLE
    ]
    handles.append(Line2D(
        [0], [0], color="#333333", linestyle=(0, (3, 2)),
        linewidth=1, label="Pareto frontier",
    ))
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.01),
        ncol=5, frameon=False, columnspacing=1.25, handletextpad=0.35,
    )
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.22, top=0.77, wspace=0.18)

    out_dir = Path(__file__).resolve().parent.parent
    fig.savefig(out_dir / "fig1_pareto.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_dir / "fig1_pareto.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    main()
