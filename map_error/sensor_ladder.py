"""First-pass map source and second-pass placement (CMA paper, version 4, Sections 2.3 and 3.2).

A priority map drawn from a first-pass image of pixel size a is rasterised by the pixel-centre rule (a pixel
belongs to a patch when its centre lies inside the patch), so every mapped edge lies within a/2 of the true
edge when the patch is at least one pixel wide, and a narrower patch can vanish. A geolocation error moves the
whole map by delta with |delta_x|, |delta_y| <= c. By Proposition 3(c), dilating every mapped patch by
r = a/2 + c (maximum norm, clipped to the plot) contains the true region whenever no patch vanished.

For each budget (8 or 12 fine exposures), each source in SOURCES, each priority layout and each of 16 raster
offsets x 25 displacements, greedy placement of the fine exposures on the supplied map (undilated and dilated by r) is scored on the true region.
The grid engine refines the footprint grid by every patch edge, so all areas are exact; it is first checked
against the 486 dilated rows of placement_robustness.csv (same plans, same coverage).

Source parameters come only from the documents cited in the manuscript; see SOURCES.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]      # repository root
sys.path.insert(0, str(HERE))
from coffee_uav import model, placement  # noqa: E402

TABLES = HERE / "outputs" / "map_error"           # placement_robustness.csv is read from here
UNIT = placement.UNIT
SIDE = placement.SIDE
BUDGETS = (8, 12)
OFFSETS = (0.125, 0.375, 0.625, 0.875)    # raster origin as a fraction of a, per axis (cell midpoints)
SHIFTS = (-1.0, -0.5, 0.0, 0.5, 1.0)      # displacement as a fraction of c, per axis

# name, pixel size a (m), displacement bound c (m) per axis, origin of the two numbers.
# c is the documented 95% radial bound, used per axis (conservative, since |d_x|, |d_y| <= |d|).
CE90_TO_CE95 = math.sqrt(math.log(20) / math.log(10))   # circular normal error
SOURCES = [
    ("Google Earth", 1.0, 8.6,
     "Paredes-Hernandez et al. 2013, BCG 19:588, printed pp. 592 and 595: imagery pixel 'less than 1 m'; rural "
     "Tamaulipas, 5.0 m RMSEr, CE95 8.6 m"),
    ("Sentinel-2 L1C", 10.0, 10.0,
     "OPT-MPC Sentinel-2 L1C Data Quality Report, December 2026, issue 130, Table 3: '< 10 m ... at 95.5% "
     "confidence'; 10 m bands"),
    ("Landsat 8/9", 30.0, round(12.6 * CE90_TO_CE95, 2),
     "Storey, Choate and Lee 2014, Remote Sens. 6:11127, Table 4: L1T accuracy, all scenes, 12.6 m CE90, scaled to "
     "CE95 for a circular normal error; 30 m pixel"),
]

FIELDS = ["shots", "source", "pixel_m", "shift_m", "dilation_m", "layout", "rule", "plans", "vanished_plans",
          "priority_mean", "priority_min", "plot_mean", "plot_min"]


class Engine:
    """Exact coverage on the grid of footprint edges refined by rectangle edges."""

    def __init__(self):
        area = model.FARMS["square"]
        fine, fp = model.survey(area, 0.8, 0.75, 0.65)
        coords = np.array([p.bounds for p in fp]) * UNIT
        self.fp = np.rint(coords).astype(np.int64)
        if len(self.fp) != 100 or np.max(abs(self.fp - coords)) >= 1e-5:
            raise ValueError("Unexpected v3 fine grid")
        self.fp_edges = [np.unique(np.clip(self.fp[:, [k, k + 2]], 0, SIDE)) for k in (0, 1)]

    def grid(self, rect_sets):
        edges = []
        for k in (0, 1):
            pts = [self.fp_edges[k], np.array([0, SIDE])]
            for rects in rect_sets:
                for r in rects:
                    pts.append(np.clip(np.array([r[k], r[k + 2]]), 0, SIDE))
            edges.append(np.unique(np.concatenate(pts)))
        x, y = edges
        cell = np.outer(np.diff(y), np.diff(x))
        cx, cy = (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2

        def inside(rects):
            m = np.zeros(cell.shape, bool)
            for l, b, r, t in rects:
                m |= np.outer((cy > b) & (cy < t), (cx > l) & (cx < r))
            return m

        cover = np.array([inside([f]).ravel() for f in self.fp]).astype(np.int64)
        return cell.ravel(), cover, inside

    def greedy(self, plan_rects, truth_rects, count=12):
        cells, cover, inside = self.grid([plan_rects, truth_rects])
        w = inside(plan_rects).ravel() * cells
        truth = inside(truth_rects).ravel() * cells
        free = np.ones_like(cells)
        chosen = []
        for _ in range(count):
            target = cover @ (free * w)
            if chosen:
                target[chosen] = -1
            tied = np.flatnonzero(target == target.max())
            gain = cover[tied] @ (free * cells)
            pick = int(tied[gain.argmax()])
            chosen.append(pick)
            free[cover[pick] != 0] = 0
        covered = cover[chosen].any(axis=0)
        return tuple(chosen), float(truth[covered].sum() / truth.sum()), float(cells[covered].sum() / SIDE**2)


def to_units(m):
    return int(round(m * UNIT))


def clip(rects):
    out = []
    for l, b, r, t in rects:
        l, b, r, t = max(l, 0), max(b, 0), min(r, SIDE), min(t, SIDE)
        if l < r and b < t:
            out.append((l, b, r, t))
    return tuple(out)


def dilate(rects, r):
    return clip([(l - r, b - r, rr + r, t + r) for l, b, rr, t in rects])


def shift(rects, dx, dy):
    return clip([(l + dx, b + dy, r + dx, t + dy) for l, b, r, t in rects])


def rasterise(rects, a, ox, oy):
    """Pixel-centre rule on a grid of pixel a with origin (ox, oy); one rectangle per patch or none."""
    out = []
    for l, b, r, t in rects:
        span = []
        for lo, hi, o in ((l, r, ox), (b, t, oy)):
            first = math.ceil((lo - o) / a - 0.5)
            last = math.floor((hi - o) / a - 0.5)
            # centres o + (i + 0.5) a inside the open interval (lo, hi)
            while o + (first + 0.5) * a <= lo:
                first += 1
            while o + (last + 0.5) * a >= hi:
                last -= 1
            span.append((first, last))
        (i0, i1), (j0, j1) = span
        if i0 <= i1 and j0 <= j1:
            out.append((round(ox + i0 * a), round(oy + j0 * a), round(ox + (i1 + 1) * a), round(oy + (j1 + 1) * a)))
    return tuple(out)


def check_engine(engine):
    """Reproduce the 486 dilated rows of placement_robustness.csv (rigid-envelope dilation as in v4)."""
    with (TABLES / "placement_robustness.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["kind"] == "dilated"]
    if len(rows) != 486:
        raise ValueError("Expected 486 dilated rows")
    for r in rows:
        truth = placement.patches(r["layout"])
        observed = placement.translate(truth, int(r["dx_m"]) * UNIT, int(r["dy_m"]) * UNIT)
        plan = placement.envelope(observed, int(r["buffer_m"]) * UNIT)
        ids, pri, tot = engine.greedy(plan, truth)
        if placement.ids_text(ids) != r["selected"]:
            raise ValueError(f"Plan differs from the v4 record: {r['layout']} {r['dx_m']} {r['dy_m']} {r['buffer_m']}")
        if not (math.isclose(pri, float(r["priority_fraction"]), abs_tol=1e-9)
                and math.isclose(tot, float(r["fine_total_fraction"]), abs_tol=1e-9)):
            raise ValueError("Coverage differs from the v4 record")
    return len(rows)


def ladder(engine, sources, n):
    out = []
    for layout in ("clustered", "dispersed"):
        truth = placement.patches(layout)
        _, p, t = engine.greedy(((0, 0, SIDE, SIDE),), truth, n)
        out.append(dict(shots=n, source="none", pixel_m="", shift_m="", dilation_m="", layout=layout,
                        rule="no map (whole plot)", plans=1, vanished_plans=0, priority_mean=p,
                        priority_min=p, plot_mean=t, plot_min=t))
    for name, a_m, c_m, _ in sources:
        a, c = to_units(a_m), to_units(c_m)
        r = to_units(a_m / 2 + c_m)
        for layout in ("clustered", "dispersed"):
            truth = placement.patches(layout)
            for rule, dil in (("supplied map", 0), ("dilated by a/2 + c", r)):
                pri, tot, vanished = [], [], 0
                for fx in OFFSETS:
                    for fy in OFFSETS:
                        mapped = rasterise(truth, a, round(fx * a), round(fy * a))
                        if len(mapped) < len(truth):
                            vanished += len(SHIFTS) ** 2
                        for sx in SHIFTS:
                            for sy in SHIFTS:
                                supplied = shift(mapped, round(sx * c), round(sy * c))
                                plan = dilate(supplied, dil) if dil else supplied
                                if not plan:
                                    plan = ((0, 0, SIDE, SIDE),)  # empty map: place for whole-plot coverage
                                _, p, t = engine.greedy(plan, truth, n)
                                pri.append(p)
                                tot.append(t)
                out.append(dict(shots=n, source=name, pixel_m=a_m, shift_m=c_m, dilation_m=dil / UNIT if dil else 0.0,
                                layout=layout, rule=rule, plans=len(pri), vanished_plans=vanished,
                                priority_mean=float(np.mean(pri)), priority_min=float(np.min(pri)),
                                plot_mean=float(np.mean(tot)), plot_min=float(np.min(tot))))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TABLES)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    engine = Engine()
    n = check_engine(engine)
    print(f"Engine reproduces {n} dilated rows of placement_robustness.csv.", flush=True)
    if args.check_only:
        return
    if not SOURCES:
        raise SystemExit("SOURCES is empty: fill it from the cited documents first.")
    table = [row for n in BUDGETS for row in ladder(engine, SOURCES, n)]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "sensor_ladder.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in table:
            writer.writerow({k: (f"{v:.10f}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"Wrote {len(table)} rows to {args.output / 'sensor_ladder.csv'}.", flush=True)


if __name__ == "__main__":
    main()
