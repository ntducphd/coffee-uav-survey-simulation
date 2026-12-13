"""Simulate UAV flight paths and image coverage in coffee plots."""

import argparse
import csv
import json
import platform
import tempfile
from pathlib import Path

import matplotlib
import numpy
import shapely

from coffee_uav import model
from coffee_uav.evidence import (
    COUNTS,
    ROOT,
    digest,
    priority_summary,
    read_rows,
    table_one,
    validate,
    write_rows,
)

OUTPUT = ROOT / "outputs"
FILES = (
    *COUNTS,
    "table1.csv",
    "priority_summary.csv",
    "fig1a_flight_plan.png",
    "fig1a_flight_plan.pdf",
    "fig1a_flight_plan.svg",
    "fig2_simulated_tradeoffs.png",
    "fig2_simulated_tradeoffs.pdf",
    "fig2_simulated_tradeoffs.svg",
)


def check(folder, strict=False):
    matches = validate(folder, strict)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    actual = {name: digest(folder / name) for name in FILES}
    if (
        actual != manifest["sha256"]
        or matches != manifest["byte_match"]
        or manifest["row_counts"] != COUNTS
        or manifest["seed"] != model.SEED
    ):
        raise ValueError("Output files or reference status differ from the saved manifest")
    for name, same in matches.items():
        status = "identical SHA-256" if same else "within numerical tolerance"
        print(f"{name}  {COUNTS[name]} rows  {status}")


def build(strict=False):
    from coffee_uav.plot import flight_plan, survey_tradeoffs

    if OUTPUT.is_symlink() or OUTPUT.is_junction():
        raise ValueError("Use a local outputs directory")
    OUTPUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        work = Path(tmp)
        geometry, stage = model.geometry_grid(), model.two_stage()
        write_rows(work / "geometry.csv", geometry)
        write_rows(work / "two_stage.csv", stage)
        matches = validate(work, strict)
        write_rows(work / "table1.csv", table_one(geometry))
        write_rows(work / "priority_summary.csv", priority_summary(stage))
        flight_plan(work, read_rows(work / "geometry.csv"))
        survey_tradeoffs(work, read_rows(work / "two_stage.csv"))
        manifest = {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "shapely": shapely.__version__,
            "geos": shapely.geos_version_string,
            "matplotlib": matplotlib.__version__,
            "seed": model.SEED,
            "row_counts": COUNTS,
            "byte_match": matches,
            "sha256": {name: digest(work / name) for name in FILES},
        }
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        check(work, strict)
        for name in (*FILES, "manifest.json"):
            (work / name).replace(OUTPUT / name)
    print("Saved Table 1, Figures 1a and 2, simulation tables and manifest in outputs/")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["run", "check"],
        nargs="?",
        default="run",
        help="run the simulation (default) or verify existing outputs",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="also require identical SHA-256 for both reference CSVs",
    )
    args = parser.parse_args()
    try:
        if args.command == "check":
            check(OUTPUT, args.strict)
        else:
            build(args.strict)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(1, f"Verification failed. {exc}\n")


if __name__ == "__main__":
    main()
