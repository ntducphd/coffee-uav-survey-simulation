"""Simulation output and reference checks."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference"
COUNTS = {"geometry.csv": 288, "two_stage.csv": 70}
EXACT = {
    "farm",
    "heading_deg",
    "perturbation",
    "images",
    "strips",
    "priority",
    "method",
    "repeat",
    "seed",
    "base_images",
    "fine_images",
    "available_fine_images",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        if not names or len(set(names)) != len(names):
            raise ValueError(f"Missing or duplicate headers in {path.name}")
        return list(reader)


def reference_pins():
    pins = json.loads((REFERENCE / "sha256.json").read_text(encoding="utf-8"))
    if pins.keys() != COUNTS.keys():
        raise ValueError("Unexpected reference file list")
    for name, expected in pins.items():
        if digest(REFERENCE / name) != expected:
            raise ValueError(f"Modified reference file {name}")
    return pins


def compare_csv(path, ref, count):
    """Check headers, row order, categorical values, blanks, counts and floating-point fields."""
    actual = read_rows(path)
    expected = read_rows(ref)
    if len(actual) != count or len(expected) != count:
        raise ValueError(f"{path.name} must contain {count} rows")
    for line, (row, target) in enumerate(zip(actual, expected, strict=True), start=2):
        if list(row) != list(target) or None in row.values():
            raise ValueError(f"{path.name} line {line} has an invalid schema")
        for column, value in row.items():
            baseline = target[column]
            if value == baseline:
                continue
            if (
                column not in EXACT
                and baseline
                and value
                and math.isclose(float(value), float(baseline), rel_tol=1e-10, abs_tol=1e-10)
            ):
                continue
            raise ValueError(
                f"{path.name} line {line}, {column} expected {baseline!r}, got {value!r}"
            )


def validate(folder, strict=False):
    pins = reference_pins()
    matches = {}
    for name, count in COUNTS.items():
        path = folder / name
        compare_csv(path, REFERENCE / name, count)
        matches[name] = digest(path) == pins[name]
        if strict and not matches[name]:
            raise ValueError(f"{name} matches numerically but differs in bytes")
    return matches


def table_one(geometry):
    """Image count, flight lines and time by overlap and ground sample distance."""
    selected = {
        (r["gsd_cm"], r["forward"], r["side"]): r
        for r in geometry
        if (r["farm"], r["perturbation"], r["heading_deg"]) == ("square", "nominal", 0)
    }
    rows = []
    for front, side in ((75, 65), (75, 80), (85, 65), (85, 80)):
        row = {"forward_pct": front, "side_pct": side}
        for gsd in (2.4, 1.5, 0.8):
            result = selected[gsd, front / 100, side / 100]
            row[f"images_{gsd}cm"] = result["images"]
            row[f"lines_{gsd}cm"] = result["strips"]
            row[f"time_s_{gsd}cm"] = f"{result['route_time_s']:.1f}"
        rows.append(row)
    return rows


def _average(group, key, scale=1):
    return f"{mean(r[key] for r in group) * scale:.1f}"


def priority_summary(stage):
    groups = {}
    for row in stage:
        groups.setdefault((row["priority"], row["method"]), []).append(row)
    rows = []
    for (layout, method), group in groups.items():
        rows.append(
            {
                "layout": layout,
                "method": method,
                "runs": len(group),
                "whole_plot_pct": _average(group, "fine_total_fraction", 100),
                "priority_area_pct": _average(group, "priority_fraction", 100),
                "total_time_s": _average(group, "total_time_s"),
            }
        )
    return rows
