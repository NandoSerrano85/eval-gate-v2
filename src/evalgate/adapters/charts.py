"""Static charts for the README. Requires the ``charts`` extra (matplotlib).

Colors are fixed hex values from a palette checked for color-vision-deficiency
separation and contrast; see ``docs/METHODS.md``. Text is always drawn in the ink
colors, never in a series color.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import NormalDist
from typing import Any

from evalgate.domain.stats import Proportion

SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = "#257de0"
SERIES_LIGHT = "#84b9f3"

_DPI = 200


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "text.color": INK,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_SECONDARY,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
        }
    )
    return plt


def _titles(fig: Any, title: str, subtitle: str) -> None:
    height = fig.get_figheight()
    fig.text(0.02, 1 - 0.16 / height, title, fontsize=12.5, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 1 - 0.48 / height, subtitle, fontsize=9, color=INK_SECONDARY, va="top")


def _margins(fig: Any, *, left: float, right: float, top_in: float, bottom_in: float) -> None:
    height = fig.get_figheight()
    fig.subplots_adjust(left=left, right=right, top=1 - top_in / height, bottom=bottom_in / height)


def _percent_axis(ax: Any) -> None:
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def pass_rate_chart(
    rates: Mapping[str, Proportion],
    floor: float,
    title: str,
    subtitle: str,
    out: Path,
) -> None:
    """Dot-and-interval chart: one row per group, the gate floor as a reference line."""
    plt = _pyplot()
    labels = list(rates)
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(labels) + 1.9), dpi=_DPI)
    _margins(fig, left=0.27, right=0.9, top_in=1.15, bottom_in=0.5)
    positions = list(range(len(labels)))[::-1]
    for y, label in zip(positions, labels, strict=True):
        p = rates[label]
        ax.plot([p.low, p.high], [y, y], color=SERIES, linewidth=2, solid_capstyle="round")
        ax.plot(
            [p.rate],
            [y],
            marker="o",
            markersize=9,
            color=SERIES,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            clip_on=False,
            zorder=3,
        )
        ax.text(
            1.02,
            y,
            f"{p.rate:.0%}",
            va="center",
            ha="left",
            fontsize=10,
            color=INK,
            transform=ax.get_yaxis_transform(),
        )
    ax.axvline(floor, color=INK_SECONDARY, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(
        floor - 0.012,
        len(labels) - 0.42,
        f"Gate floor {floor:.0%}",
        ha="right",
        va="center",
        fontsize=9,
        color=INK_SECONDARY,
    )
    ax.set_yticks(positions)
    ax.set_yticklabels([f"{label}  (n={rates[label].n})" for label in labels])
    ax.set_ylim(-0.6, len(labels) - 0.15)
    _percent_axis(ax)
    _titles(fig, title, subtitle)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def before_after_chart(
    baseline: Mapping[str, Proportion],
    candidate: Mapping[str, Proportion],
    title: str,
    subtitle: str,
    out: Path,
) -> None:
    """Dumbbell chart: baseline and candidate rate per grader, joined by a line."""
    plt = _pyplot()
    labels = list(baseline)
    fig, ax = plt.subplots(figsize=(8, 0.62 * len(labels) + 2.2), dpi=_DPI)
    _margins(fig, left=0.27, right=0.9, top_in=1.3, bottom_in=0.5)
    positions = list(range(len(labels)))[::-1]
    for y, label in zip(positions, labels, strict=True):
        before, after = baseline[label].rate, candidate[label].rate
        ax.plot([before, after], [y, y], color=AXIS, linewidth=2, solid_capstyle="round", zorder=1)
        ax.plot(
            [before],
            [y],
            marker="o",
            markersize=10,
            color=SERIES_LIGHT,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            clip_on=False,
            zorder=2,
        )
        ax.plot(
            [after],
            [y],
            marker="o",
            markersize=10,
            color=SERIES,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            clip_on=False,
            zorder=3,
        )
        change = after - before
        ax.text(
            1.02,
            y,
            f"{change * 100:+.0f} pts",
            va="center",
            ha="left",
            fontsize=10,
            color=INK,
            transform=ax.get_yaxis_transform(),
        )
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    _percent_axis(ax)
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=9,
            color=SERIES_LIGHT,
            label="Baseline (base branch)",
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=9,
            color=SERIES,
            label="Candidate (the pull request)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.015, 1 - 0.72 / fig.get_figheight()),
        ncols=2,
        frameon=False,
        fontsize=9,
        labelcolor=INK_SECONDARY,
        handletextpad=0.3,
        columnspacing=1.6,
    )
    _titles(fig, title, subtitle)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def interval_width_chart(
    rate: float,
    sizes: Sequence[int],
    marked: Sequence[int],
    title: str,
    subtitle: str,
    out: Path,
) -> None:
    """Line chart of the 95% Wilson half-width against golden-set size, at a fixed rate.

    This plots a formula, not measurements; the subtitle must say so.
    """
    plt = _pyplot()

    z = NormalDist().inv_cdf(0.975)

    def half_width(n: int) -> float:
        # The Wilson margin with the rate held fixed, so the curve is smooth instead
        # of stepping each time rate * n rounds to a new whole number of successes.
        return z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)

    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=_DPI)
    _margins(fig, left=0.1, right=0.95, top_in=0.95, bottom_in=0.65)
    ax.plot(
        list(sizes),
        [half_width(n) * 100 for n in sizes],
        color=SERIES,
        linewidth=2,
        solid_joinstyle="round",
        solid_capstyle="round",
    )
    for n in marked:
        value = half_width(n) * 100
        ax.plot(
            [n],
            [value],
            marker="o",
            markersize=9,
            color=SERIES,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            clip_on=False,
            zorder=3,
        )
        ax.annotate(
            f"n={n:,}: ±{value:.1f} pts",
            (n, value),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=9,
            color=INK,
        )
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 200, 500, 1000, 2000])
    ax.set_xticklabels(["50", "100", "200", "500", "1,000", "2,000"])
    ax.minorticks_off()
    ax.set_ylim(0, None)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.tick_params(axis="y", colors=INK_SECONDARY)
    ax.set_xlabel("Cases in the golden set (log scale)")
    ax.set_ylabel("Interval half-width (points)")
    _titles(fig, title, subtitle)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def failure_category_chart(
    before: Mapping[str, int],
    after: Mapping[str, int],
    order: Sequence[str],
    title: str,
    subtitle: str,
    out: Path,
) -> None:
    """Paired horizontal bars: failures per category before and after a change."""
    plt = _pyplot()
    labels = [c for c in order if before.get(c, 0) or after.get(c, 0)]
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(labels) + 1.9), dpi=_DPI)
    _margins(fig, left=0.3, right=0.9, top_in=1.0, bottom_in=0.65)
    positions = list(range(len(labels)))[::-1]
    height = 0.36
    top = max([*before.values(), *after.values(), 1])
    for y, label in zip(positions, labels, strict=True):
        for offset, value, color in (
            (height / 2, before.get(label, 0), SERIES_LIGHT),
            (-height / 2, after.get(label, 0), SERIES),
        ):
            ax.barh(y + offset, value, height=height * 0.92, color=color, zorder=2)
            ax.text(
                value + top * 0.015,
                y + offset,
                str(value),
                va="center",
                ha="left",
                fontsize=9,
                color=INK,
            )
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.set_xlim(0, top * 1.12)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("Failing cases (primary category)")
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(color=SERIES_LIGHT, label="Baseline"),
            Patch(color=SERIES, label="Candidate"),
        ],
        loc="lower right",
        frameon=False,
        fontsize=9,
    )
    _titles(fig, title, subtitle)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def repeats_chart(
    pass_rates: Sequence[float],
    voted_rate: float,
    floor: float,
    title: str,
    subtitle: str,
    out: Path,
) -> None:
    """One dot per repeated run, with the majority-vote rate and the gate floor."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8, 2.9), dpi=_DPI)
    _margins(fig, left=0.06, right=0.97, top_in=1.15, bottom_in=0.55)
    for i, rate in enumerate(pass_rates):
        ax.plot(
            [rate],
            [0],
            marker="o",
            markersize=11,
            color=SERIES_LIGHT,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            zorder=3,
        )
        ax.text(
            rate,
            0.32 if i % 2 else -0.42,
            f"run {i + 1}",
            ha="center",
            fontsize=8,
            color=INK_SECONDARY,
        )
    ax.axvline(voted_rate, color=SERIES, linewidth=2.5)
    ax.text(voted_rate + 0.004, 0.75, f"Majority vote {voted_rate:.0%}", fontsize=9, color=INK)
    ax.axvline(floor, color=INK_SECONDARY, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(
        floor - 0.004, 0.75, f"Gate floor {floor:.0%}", ha="right", fontsize=9, color=INK_SECONDARY
    )
    low = min([*pass_rates, voted_rate, floor]) - 0.05
    high = max([*pass_rates, voted_rate, floor]) + 0.05
    ax.set_xlim(max(0.0, low), min(1.0, high))
    ax.set_ylim(-1, 1.1)
    ax.set_yticks([])
    ticks = [t / 100 for t in range(0, 101, 5) if low <= t / 100 <= high]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.0%}" for t in ticks])
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    _titles(fig, title, subtitle)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def score_cost_chart(
    points: Sequence[tuple[str, float, float]],
    title: str,
    subtitle: str,
    out: Path,
) -> None:
    """Scatter of pass rate against cost per case, one labeled point per run."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=_DPI)
    _margins(fig, left=0.11, right=0.95, top_in=1.15, bottom_in=0.6)
    for label, cost, rate in points:
        ax.plot(
            [cost],
            [rate],
            marker="o",
            markersize=11,
            color=SERIES,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            zorder=3,
        )
        ax.annotate(
            label, (cost, rate), xytext=(10, 6), textcoords="offset points", fontsize=9, color=INK
        )
    costs = [p[1] for p in points]
    rates = [p[2] for p in points]
    ax.set_xlim(0, max(costs) * 1.35 if max(costs) else 1)
    ax.set_ylim(max(0.0, min(rates) - 0.1), min(1.0, max(rates) + 0.08))
    ax.set_xlabel("Mean cost per case (US dollars, placeholder prices)")
    ax.set_ylabel("Pass rate")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:.4f}"))
    ax.grid(True, color=GRID, linewidth=1)
    ax.spines["left"].set_visible(True)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    _titles(fig, title, subtitle)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
