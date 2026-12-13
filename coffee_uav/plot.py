"""Draw the simulated flight plan and priority coverage (Figures 1a and 2)."""

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from shapely import affinity

from .model import IMAGE, axis_centres, priority_zone

WIDTH_MM = 164
INK = "#17252F"
BLUE = "#00639A"
RUST = "#AD4816"
GREY = "#536470"
GRID = "#D5DDE1"
TICK = 9.5
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "axes.linewidth": 0.78,
        "xtick.labelsize": TICK,
        "ytick.labelsize": TICK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "cma-coffee",
        "savefig.facecolor": "white",
        "axes.unicode_minus": False,
    }
)


def save(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"), dpi=600, metadata={"CreationDate": None})
    fig.savefig(stem.with_suffix(".svg"), dpi=600, metadata={"Date": None})
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)


def canvas(height):
    return plt.figure(figsize=(WIDTH_MM / 25.4, height / 25.4))


def tag(fig, x, y, text):
    fig.text(x, y, text, weight="bold", size=11.5, va="center")


def flight_plan(out, geometry):
    """Plot the 20 exposure centres in Figure 1a."""
    (setting,) = [
        r
        for r in geometry
        if tuple(r[k] for k in ("farm", "gsd_cm", "forward", "side", "heading_deg", "perturbation"))
        == ("square", "1.5", "0.75", "0.65", "0", "nominal")
    ]
    span, across = [p * float(setting["gsd_cm"]) / 100 for p in IMAGE]
    xs = axis_centres(0, 100, span, float(setting["forward_step_m"]), 0)
    ys = axis_centres(0, 100, across, float(setting["cross_step_m"]), 0)
    assert len(xs) * len(ys) == int(setting["images"]) == 20
    fig = plt.figure(figsize=(80 / 25.4, 85 / 25.4))
    ax = fig.add_axes((0.207, 0.227, 0.724, 0.685))
    tag(fig, 0.031, 0.953, "(a)  Flight plan")
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlim=(0, 100), ylim=(0, 100), xticks=range(0, 101, 25), yticks=range(0, 101, 25))
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    for x, ls in zip(xs[:2], ["-", (0, (4, 2))], strict=True):
        ax.add_patch(
            Rectangle(
                (x - span / 2, ys[0] - across / 2),
                span,
                across,
                fc=mpl.colors.to_rgba(BLUE, 0.135),
                ec=BLUE,
                ls=ls,
                lw=1,
            )
        )
    xy = [(x, y) for i, y in enumerate(ys) for x in (xs if i % 2 == 0 else xs[::-1])]
    ax.plot(*zip(*xy, strict=True), color=GREY, lw=1.1, zorder=2)
    for i, y in enumerate(ys):
        xm = (xs[1] + xs[2]) / 2
        ax.plot(xm, y, ">" if i % 2 == 0 else "<", ms=4.6, color=INK, zorder=3)
    ax.scatter(*zip(*xy, strict=True), s=24, facecolors=BLUE, edgecolors="white", lw=0.65, zorder=4)
    ax.set_xlabel("Along track (m)", labelpad=2)
    ax.set_ylabel("Across track (m)", labelpad=1)
    fig.legend(
        handles=[
            Line2D([], [], ls="none", marker="o", markersize=5, color=BLUE, label="Exposure"),
            Patch(fc="#C3DFEF", ec=BLUE, lw=0.9, label="Footprint"),
        ],
        loc="center",
        bbox_to_anchor=(0.51, 0.051),
        ncol=2,
        borderpad=0,
        columnspacing=0.95,
        handlelength=1.15,
        handletextpad=0.4,
    )
    save(fig, out / "fig1a_flight_plan")


def swarm(values, xscale, radius=2.1):
    """Offset overlapping points along the vertical axis."""
    used = []
    offsets = np.zeros(len(values))
    for j in np.argsort(values, kind="stable"):
        x = values[j] * xscale
        for k in range(2 * len(values) + 1):
            z = radius * ((k + 1) // 2) * (-1 if k % 2 else 1)
            if all((x - x0) ** 2 + (z - z0) ** 2 >= radius**2 - 0.00001 for x0, z0 in used):
                offsets[j] = z
                used.append((x, z))
                break
    return offsets


def survey_tradeoffs(out, stage):
    assert len(stage) == 70 and all(
        r["base_images"] == "6" and r["fine_images"] == "12" for r in stage
    )
    fig = canvas(92)
    methods = [
        ("uniform_maximin", "Uniform"),
        ("greedy_shifted_priority", "Shifted map"),
        ("greedy_known_priority", "Exact map"),
        ("stratified_random", "Random"),
    ]
    fig.text(0.326, 0.965, "Placement", weight="bold", size=10, ha="center", va="center")
    for x, txt in [(0.55, "Whole plot (%)"), (0.846, "Priority area (%)")]:
        fig.text(x, 0.965, txt, weight="bold", size=10.5, ha="center", va="center")
    for idx, layout in enumerate(("clustered", "dispersed")):
        top = 0.918 - idx * 0.448
        bottom = top - 0.332
        tag(fig, 0.008, top + 0.045, ("(a)  Clustered", "(b)  Dispersed")[idx])
        boundary = priority_zone(layout)
        assert boundary.area == 900
        plot = fig.add_axes((0.016, bottom, 0.187, 0.332))
        plot.set(xlim=(0, 100), ylim=(0, 100), xticks=[], yticks=[])
        plot.set_aspect("equal")
        for spine in plot.spines.values():
            spine.set_visible(True)
        for part in getattr(boundary, "geoms", [boundary]):
            plot.fill(*part.exterior.xy, color="#85B8D3", ec="#004872", lw=0.9)
            shifted = affinity.translate(part, xoff=8, yoff=8)
            plot.plot(*shifted.exterior.xy, color=RUST, lw=1.2, ls=(0, (2, 1)))
        for j, (key, heading) in enumerate(methods):
            fig.text(0.386, top - 0.332 * (j + 0.5) / 4, heading, ha="right", va="center", size=10)
        for column, field in enumerate(("fine_total_fraction", "priority_fraction")):
            col, marker = (GREY, "s") if column == 0 else (BLUE, "o")
            x0 = 0.411 + column * 0.301
            ax = fig.add_axes((x0, bottom, 0.205, 0.332))
            ax.set(xlim=(38, 103), ylim=(3.5, -0.5), xticks=[40, 60, 80, 100], yticks=[])
            ax.spines["left"].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color=GRID, linewidth=0.62)
            ax.tick_params(axis="x", length=2, pad=2, labelsize=9)
            for j, (mode, _) in enumerate(methods):
                values = np.array(
                    [
                        float(r[field]) * 100
                        for r in stage
                        if r["priority"] == layout and r["method"] == mode
                    ]
                )
                assert len(values) == (32 if mode == "stratified_random" else 1)
                assert np.all((values >= 38) & (values <= 100.0000001))
                ax.hlines(j, 40, 100, lw=0.45, color=GRID, zorder=0)
                avg = values.mean()
                if len(values) == 1:
                    ax.scatter(
                        avg,
                        j,
                        marker=marker,
                        s=39,
                        color=col,
                        zorder=3,
                        linewidth=0.6,
                        edgecolor="white",
                    )
                else:
                    deltas = swarm(values, 0.205 * fig.get_figwidth() * 72 / 65, 2.45)
                    assert abs(deltas).max() < 0.45 * 0.332 * fig.get_figheight() * 72 / 4
                    ax.scatter(
                        values,
                        j + deltas * 4 / (0.332 * fig.get_figheight() * 72),
                        marker="o",
                        s=5,
                        color="#8D9BA4",
                        lw=0,
                        zorder=2,
                    )
                    ax.scatter(
                        avg, j, s=29, marker="D", facecolor="white", edgecolor=INK, lw=1.1, zorder=4
                    )
                ax.text(
                    1.361,
                    j,
                    f"{avg:.1f}",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    ha="right",
                    size=10,
                    color=INK,
                )
    fig.legend(
        handles=[
            Patch(facecolor="#85B8D3", ec="#004872", label="True area"),
            Line2D([], [], color=RUST, lw=1.2, ls=(0, (2, 1)), label="Shifted boundary"),
            Line2D([], [], ls="none", marker="o", color="#8D9BA4", ms=4, label="Random draw"),
            Line2D(
                [], [], ls="none", marker="D", markerfacecolor="white", mec=INK, ms=5, label="Mean"
            ),
        ],
        bbox_to_anchor=(0.5, 0.030),
        loc="center",
        ncol=4,
        columnspacing=1.15,
        handlelength=1.35,
        handletextpad=0.46,
    )
    save(fig, out / "fig2_simulated_tradeoffs")
