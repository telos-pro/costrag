"""Render the three-panel CostRAG architecture as clear vector artwork."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, LINE, WHITE = "#172534", "#64717D", "#C8D2DC", "#FFFFFF"
TEAL, TEAL_BG = "#166C70", "#EFF7F7"
AMBER, AMBER_BG = "#965A18", "#FBF5EB"
NAVY, NAVY_BG = "#315F8F", "#EFF4F9"
GREEN, GREEN_BG = "#2F7D4A", "#EDF7F0"
CORAL, CORAL_BG = "#B84F37", "#FCEFEA"


def rounded(ax, x, y, w, h, *, fc=WHITE, ec=LINE, lw=0.75, radius=1.2, z=2, style="-"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=style, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, start, end, *, color=MUTED, lw=0.9, style="-", curve=0.0, z=6):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=6.8,
        linewidth=lw, linestyle=style, color=color,
        connectionstyle=f"arc3,rad={curve}", shrinkA=0.8, shrinkB=0.8, zorder=z,
    ))


def text(ax, x, y, value, *, size=5.8, color=INK, weight="normal", ha="center", z=8):
    ax.text(x, y, value, ha=ha, va="center", fontsize=size,
            color=color, fontweight=weight, zorder=z)


def box(
    ax, x, y, w, h, title, subtitle="", *, fc=WHITE, ec=LINE,
    title_color=INK, title_size=6.0, subtitle_size=5.0, style="-",
):
    rounded(ax, x, y, w, h, fc=fc, ec=ec, lw=0.72, radius=1.0, style=style)
    text(ax, x + w / 2, y + h * (0.62 if subtitle else 0.5), title,
         size=title_size, color=title_color, weight="bold")
    if subtitle:
        text(ax, x + w / 2, y + h * 0.29, subtitle,
             size=subtitle_size, color=MUTED)


def panel(ax, x, w, title, number, color, bg):
    rounded(ax, x, 25, w, 74, fc=bg, ec=color, lw=0.9, radius=1.4, z=1)
    rounded(ax, x, 87, w, 12, fc=color, ec=color, lw=0, radius=1.4, z=2)
    rounded(ax, x + 1.2, 89.0, 4.2, 8, fc=WHITE, ec=WHITE, lw=0, radius=2.0, z=3)
    text(ax, x + 3.3, 93, number, size=7.4, color=color, weight="bold")
    text(ax, x + 6.3, 93, title, size=7.2, color=WHITE, weight="bold", ha="left")


def gate_row(ax, y, rid, condition, action, *, fallback=False):
    accent = CORAL if fallback else GREEN
    fill = CORAL_BG if fallback else GREEN_BG
    rounded(ax, 36.0, y, 4.2, 9.5, fc=accent, ec=accent, lw=0, radius=0.9, z=4)
    text(ax, 38.1, y + 4.75, rid, size=6.1, color=WHITE, weight="bold")
    rounded(ax, 40.2, y, 10.5, 9.5, fc=WHITE, ec=LINE, lw=0.65, radius=0.9, z=3)
    text(ax, 41.2, y + 4.75, condition, size=5.1, ha="left")
    rounded(ax, 53.0, y, 11.0, 9.5, fc=fill, ec=accent, lw=0.72, radius=0.9, z=3)
    text(ax, 58.5, y + 6.0, action, size=5.2, color=accent, weight="bold")
    text(ax, 58.5, y + 3.0, "fallback" if fallback else "LLM-free",
         size=4.5, color=accent)
    arrow(ax, (50.7, y + 4.75), (53.0, y + 4.75), color=accent)


def render() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(6.75, 3.55), dpi=200)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")

    panel(ax, 1, 30.5, "Free-signal Retrieval", "1", TEAL, TEAL_BG)
    panel(ax, 34.5, 31.0, "State-aware Read Control", "2", AMBER, AMBER_BG)
    panel(ax, 68.5, 30.5, "Access-driven Write Control", "3", NAVY, NAVY_BG)

    # Panel 1: two rank channels and their standard RRF substrate.
    box(ax, 3.0, 57, 5.5, 14, "Query", r"$q$", ec=TEAL)
    box(ax, 11.0, 67, 9.5, 9, "Dense rank", r"$1:d_1,\ldots,k:d_k$", ec=TEAL,
        title_size=5.5, subtitle_size=4.3)
    box(ax, 11.0, 53, 9.5, 9, "BM25 rank", r"$1:b_1,\ldots,k:b_k$", ec=TEAL,
        title_size=5.5, subtitle_size=4.3)
    box(ax, 23.0, 57, 6.5, 14, "RRF", r"top $K$", ec=TEAL, title_color=TEAL)
    arrow(ax, (8.5, 64), (11.0, 71.5), color=TEAL, curve=-0.12)
    arrow(ax, (8.5, 64), (11.0, 57.5), color=TEAL, curve=0.12)
    arrow(ax, (20.5, 71.5), (23.0, 66), color=TEAL, curve=0.10)
    arrow(ax, (20.5, 57.5), (23.0, 62), color=TEAL, curve=-0.10)

    rounded(ax, 3.0, 29.0, 26.5, 18.5, fc=WHITE, ec="#9ABDBD", lw=0.68, radius=1.0)
    text(ax, 4.2, 44.1, "Why ranks are free signals", size=5.8, color=TEAL,
         weight="bold", ha="left")
    text(ax, 4.5, 39.7, "• same candidate universe", size=4.8, ha="left")
    text(ax, 4.5, 35.6, "• no score calibration", size=4.8, ha="left")
    text(ax, 4.5, 31.6, "• no extra LLM call", size=4.8, ha="left")
    rounded(ax, 18.0, 32.0, 10.2, 10.2, fc=TEAL_BG, ec=TEAL, lw=0.65, radius=0.8)
    text(ax, 23.1, 37.1, r"$\frac{1}{k_0+r_d}+\frac{1}{k_0+r_b}$",
         size=6.2, color=TEAL)

    # Panel 2: native state and the ordered SGT cascade.
    box(ax, 36.0, 73, 8.0, 9.5, "round", r"$t$", ec="#D5B27E",
        title_size=5.0, subtitle_size=5.4)
    box(ax, 45.3, 73, 8.7, 9.5, "last action", r"$a_{t-1}$", ec="#D5B27E",
        title_size=5.0, subtitle_size=5.4)
    box(ax, 55.3, 73, 8.7, 9.5, "candidate growth", r"$\Delta C$", ec="#D5B27E",
        title_size=4.8, subtitle_size=5.4)
    text(ax, 50, 68.8, "native controller state  ·  no score threshold",
         size=5.0, color=AMBER, weight="bold")
    gate_row(ax, 55.5, "G1", "cold start", "READ_BREADTH")
    gate_row(ax, 42.5, "G2", "new candidates", "READ_DEPTH")
    gate_row(ax, 29.5, "G3", "otherwise", "Planner LLM", fallback=True)

    # Panel 3: lightweight notes become materialized on first access.
    box(ax, 70.5, 71, 10.0, 10.5, "Incoming turn", "text + metadata", ec=NAVY,
        title_size=5.4)
    box(ax, 84.0, 71, 13.0, 10.5, "LIGHTWEIGHT", "embedding + keywords",
        ec=NAVY, title_color=NAVY, title_size=5.7, subtitle_size=4.5)
    arrow(ax, (80.5, 76.2), (84.0, 76.2), color=NAVY)
    box(ax, 72.0, 55.5, 23.5, 8.5, "ACCESS EVENT", "first READ_DEPTH",
        fc="#FFF8E8", ec=AMBER, title_color=AMBER, title_size=5.2, subtitle_size=5.0)
    arrow(ax, (90.5, 71), (84.0, 64), color=AMBER, style=(0, (3, 2)), curve=0.10)
    box(ax, 70.5, 37.5, 7.5, 11.0, "ADM", "defer", ec=NAVY, title_color=NAVY)
    box(ax, 81.0, 37.5, 8.5, 11.0, "Link judge", "paid once", ec=CORAL,
        title_color=CORAL, title_size=5.3)
    box(ax, 92.0, 37.5, 5.5, 11.0, "Cached", "links", ec=GREEN,
        title_color=GREEN, title_size=5.2)
    arrow(ax, (84.0, 55.5), (74.2, 48.5), color=NAVY, curve=0.10)
    arrow(ax, (78.0, 43), (81.0, 43), color=CORAL)
    arrow(ax, (89.5, 43), (92.0, 43), color=GREEN)
    rounded(ax, 70.5, 29.0, 27.0, 5.5, fc=WHITE, ec="#8FA8BF", lw=0.65,
            radius=0.8, style=(0, (3, 2)))
    text(ax, 84.0, 31.75, "never accessed  →  no link-judge call",
         size=4.9, color=NAVY, weight="bold")

    # Bottom strip: the same mechanisms in the end-to-end query path.
    rounded(ax, 1, 1, 98, 21, fc="#F7F9FB", ec=INK, lw=0.9, radius=1.4, z=1)
    text(ax, 3, 18.3, "END-TO-END COSTRAG INFERENCE", size=6.4, color=INK,
         weight="bold", ha="left")
    box(ax, 3.0, 5.0, 6.0, 9.5, "Query", r"$q$", title_size=5.2, subtitle_size=4.6)
    box(ax, 12.0, 5.0, 11.0, 9.5, "Dense + BM25", "rankings", title_size=5.2,
        subtitle_size=4.4)
    box(ax, 26.0, 5.0, 7.0, 9.5, "RRF", title_size=5.4, ec=TEAL, title_color=TEAL)
    box(ax, 36.0, 5.0, 7.0, 9.5, "SGT", title_size=5.4, ec=AMBER, title_color=AMBER)
    box(ax, 46.0, 5.0, 8.0, 9.5, "Execute", title_size=5.2)
    box(ax, 57.0, 5.0, 10.0, 9.5, "Generator", "LLM", title_size=5.2,
        subtitle_size=4.4, ec=CORAL)
    box(ax, 70.0, 5.0, 7.0, 9.5, "Answer", title_size=5.2)
    box(ax, 83.0, 4.0, 14.0, 11.5, "READ_DEPTH", "ADM → judge once → cache",
        ec=NAVY, title_color=NAVY, title_size=5.0, subtitle_size=4.2,
        style=(0, (3, 2)))
    for left, right in [(9, 12), (23, 26), (33, 36), (43, 46), (54, 57), (67, 70)]:
        arrow(ax, (left, 9.75), (right, 9.75))
    arrow(ax, (50.0, 5.0), (83.0, 8.0), color=NAVY, style=(0, (3, 2)), curve=0.12)

    outputs = [ROOT / f"fig4.{suffix}" for suffix in ("pdf", "svg", "png")]
    for path in outputs:
        fig.savefig(path, dpi=300 if path.suffix == ".png" else 200,
                    facecolor=WHITE, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    assert all(path.stat().st_size > 1_000 for path in outputs)


if __name__ == "__main__":
    render()
