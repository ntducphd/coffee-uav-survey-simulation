"""Second-pass placement under map error (CMA paper, version 4, Section 2.3 and Figure 2).

Writes placement_robustness.csv with two kinds of rows for the square plot, 12 fine exposures:
- maximin_set: every 12-exposure set that is exactly maximin on the fine grid (ties included), scored on the
  true clustered and dispersed priority layouts;
- dilated: greedy placement on a supplied map displaced by (dx, dy) in {-8, -6, ..., 8} m and dilated by
  0, 4 or 8 m, scored on the true layout, with the exact worst-case coverage over all translations of the
  supplied map up to 8 m along each axis.
The script first checks that it reproduces the v3 records in two_stage.csv for the published maximin set and
for greedy placement on the map shifted by (+8, +8) m.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]      # repository root
sys.path.insert(0, str(HERE))
from coffee_uav import placement  # noqa: E402

REFERENCE = HERE / "reference"                  # two_stage.csv of v1.0.0
TABLES = HERE / "outputs" / "map_error"
FIELDS = ["kind", "layout", "set_id", "published", "dx_m", "dy_m", "buffer_m", "shots",
          "priority_fraction", "fine_total_fraction", "worst_fraction", "total_time_s", "chosen_by_worst_case",
          "selected"]


def v3_record(layout, method):
    with (REFERENCE / "two_stage.csv").open(newline="", encoding="utf-8-sig") as f:
        hit = [r for r in csv.DictReader(f) if r["priority"] == layout and r["method"] == method]
    if len(hit) != 1:
        raise ValueError(f"Expected one v3 record for {layout} {method}")
    return hit[0]


def close(a, b, what):
    if not math.isclose(float(a), float(b), abs_tol=1e-6):
        raise ValueError(f"{what}: {a} differs from the v3 record {b}")


def rows(grid):
    out = []
    choices, _ = grid.maximin_sets()
    published = tuple(sorted(placement.PUBLISHED))
    for layout in ("clustered", "dispersed"):
        truth = placement.patches(layout)
        for i, ids in enumerate(choices):
            m = grid.metrics(ids, truth)
            out.append(dict(kind="maximin_set", layout=layout, set_id=i, published=int(ids == published),
                            dx_m="", dy_m="", buffer_m="", shots=12,
                            priority_fraction=m["priority_m2"] / 900, fine_total_fraction=m["whole_m2"] / 10_000,
                            worst_fraction="", total_time_s=m["total_s"], chosen_by_worst_case="",
                            selected=placement.ids_text(ids)))
        for dx in placement.ERRORS:
            for dy in placement.ERRORS:
                observed = placement.translate(truth, dx * placement.UNIT, dy * placement.UNIT)
                for n, b, plan, worst, _, _, chosen in grid.candidates(observed):
                    if n != 12:
                        continue
                    ids = plan.ids[:n]
                    m = grid.metrics(ids, truth)
                    out.append(dict(kind="dilated", layout=layout, set_id="", published="", dx_m=dx, dy_m=dy,
                                    buffer_m=b, shots=n, priority_fraction=m["priority_m2"] / 900,
                                    fine_total_fraction=m["whole_m2"] / 10_000, worst_fraction=worst / 900,
                                    total_time_s=m["total_s"], chosen_by_worst_case=int(chosen),
                                    selected=placement.ids_text(ids)))
    return out


def check_against_v3(table):
    for layout in ("clustered", "dispersed"):
        pub = [r for r in table if r["kind"] == "maximin_set" and r["layout"] == layout and r["published"] == 1]
        if len(pub) != 1:
            raise ValueError("The published maximin set must occur exactly once")
        ref = v3_record(layout, "uniform_maximin")
        for key in ("priority_fraction", "fine_total_fraction", "total_time_s"):
            close(pub[0][key], ref[key], f"{layout} maximin {key}")
        shifted = [r for r in table if r["kind"] == "dilated" and r["layout"] == layout
                   and (r["dx_m"], r["dy_m"], r["buffer_m"]) == (8, 8, 0)]
        ref = v3_record(layout, "greedy_shifted_priority")
        for key in ("priority_fraction", "fine_total_fraction", "total_time_s"):
            close(shifted[0][key], ref[key], f"{layout} shifted greedy {key}")
        exact = [r for r in table if r["kind"] == "dilated" and r["layout"] == layout
                 and (r["dx_m"], r["dy_m"], r["buffer_m"]) == (0, 0, 0)]
        close(exact[0]["priority_fraction"], v3_record(layout, "greedy_known_priority")["priority_fraction"],
              f"{layout} exact-map greedy priority")
    sets = {r["set_id"] for r in table if r["kind"] == "maximin_set"}
    dilated = [r for r in table if r["kind"] == "dilated"]
    if len(sets) != 35 or len(dilated) != 2 * 81 * 3:
        raise ValueError(f"Unexpected design: {len(sets)} maximin sets, {len(dilated)} dilated rows")
    if any(r["worst_fraction"] > r["priority_fraction"] + 1e-12 for r in dilated):
        raise ValueError("Worst case exceeds an attained coverage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TABLES)
    args = parser.parse_args()
    table = rows(placement.FineGrid())
    check_against_v3(table)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "placement_robustness.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for r in table:
            writer.writerow({k: (f"{v:.10f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"Wrote {len(table)} rows; v3 records reproduced.", flush=True)


if __name__ == "__main__":
    main()
