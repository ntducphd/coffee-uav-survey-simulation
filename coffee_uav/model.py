"""Nadir image footprints and flight time in a local Cartesian coordinate system."""

import itertools
import math

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

FOV = math.radians(82.1)
IMAGE = (4032, 3024)
SPEED = 4.0
TRIGGER = 2.0
TURN = 4.0
OVERHEAD = 30.0
GSD = (0.8, 1.5, 2.4)
SEED = 20261214
FARMS = {
    "square": box(0, 0, 100, 100),
    "narrow": box(0, 0, 200, 50),
    "L": Polygon([(0, 0), (125, 0), (125, 50), (75, 50), (75, 100), (0, 100)]),
}
PERTURBATIONS = {
    "nominal": (0, 0),
    "offset_grid": (0.5, 0),
    "surface_5m_nearer": (0, -5),
    "surface_5m_farther": (0, 5),
}


def width_per_metre():
    return 2 * math.tan(FOV / 2) / math.hypot(*IMAGE)


def axis_centres(low, high, span, step, phase):
    if high - low <= span:
        return [(low + high) / 2]
    first = low + span / 2 - phase * step
    count = math.ceil((high - span / 2 - first) / step - 1e-10)
    return [first + i * step for i in range(1 + count)]


def survey(area, gsd, front, side, heading=0, phase=0, height_change=0):
    """The route is designed on the reference surface and reused in height sensitivity."""
    if gsd <= 0 or not 0 <= front < 1 or not 0 <= side < 1:
        raise ValueError("GSD must be positive and overlaps must be in [0, 1).")
    if area.is_empty or not area.is_valid or area.area <= 0:
        raise ValueError("Survey geometry must have positive area.")
    if height_change <= -gsd / (100 * width_per_metre()):
        raise ValueError("The target plane must remain below the camera.")
    local = affinity.rotate(area, -heading, origin=(0, 0))
    along, across = [p * gsd / 100 for p in IMAGE]
    forward_step, cross_step = along * (1 - front), across * (1 - side)
    xmin, ymin, xmax, ymax = local.bounds
    xs = axis_centres(xmin, xmax, along, forward_step, phase)
    ys = axis_centres(ymin, ymax, across, cross_step, phase)
    speed = min(SPEED, forward_step / TRIGGER)
    nominal_height = gsd / (100 * width_per_metre())
    local_scale = (nominal_height + height_change) / nominal_height
    grounds = []
    route = []
    track_distance = 0.0
    for y in ys:
        centres = [
            x
            for x in xs
            if box(x - along / 2, y - across / 2, x + along / 2, y + across / 2)
            .intersection(local)
            .area
            > 1e-8
        ]
        if not centres:
            continue
        for x in centres:
            fw, cw = along * local_scale / 2, across * local_scale / 2
            grounds.append(box(x - fw, y - cw, x + fw, y + cw))
        x0, x1 = centres[0], centres[-1]
        if len(route) % 2:
            x0, x1 = x1, x0
        track_distance += abs(x1 - x0)
        route.append(((x0, y), (x1, y)))
    connectors = sum(math.dist(a[1], b[0]) for a, b in itertools.pairwise(route))
    projected = local.intersection(unary_union(grounds))
    turns = max(len(route) - 1, 0)
    stats = {
        "height_m": nominal_height,
        "effective_gsd_cm": gsd * local_scale,
        "images": len(grounds),
        "strips": len(route),
        "forward_step_m": forward_step,
        "cross_step_m": cross_step,
        "sweep_m": track_distance,
        "connector_m": connectors,
        "speed_m_s": speed,
        "coverage_fraction": projected.area / local.area,
        "view_equivalents": sum(local.intersection(g).area for g in grounds) / local.area,
        "route_time_s": (track_distance + connectors) / speed + turns * TURN + OVERHEAD,
    }
    return stats, grounds


def geometry_grid():
    """Cross shape, GSD, forward and side overlap, heading and surface/grid changes."""
    for shape in FARMS.values():
        assert shape.area == 10_000
    rows = []
    for (farm, area), gsd, front, side, heading, (
        perturbation,
        (phase, height),
    ) in itertools.product(
        FARMS.items(), GSD, (0.75, 0.85), (0.65, 0.80), (0, 90), PERTURBATIONS.items()
    ):
        stats, _ = survey(area, gsd, front, side, heading, phase, height)
        row = {
            "farm": farm,
            "gsd_cm": gsd,
            "forward": front,
            "side": side,
            "heading_deg": heading,
            "perturbation": perturbation,
            **stats,
        }
        if perturbation in ("nominal", "offset_grid"):
            assert math.isclose(stats["coverage_fraction"], 1, abs_tol=1e-8), row
        assert 0 <= stats["coverage_fraction"] <= 1 + 1e-10
        rows.append(row)
    assert len(rows) == 288
    for row in rows:
        assert row["speed_m_s"] * TRIGGER <= row["forward_step_m"] + 1e-10
    return rows


def priority_zone(name):
    if name == "clustered":
        return box(15, 15, 45, 45)
    if name != "dispersed":
        raise ValueError(f"Unknown priority layout {name}")
    return unary_union(
        [box(x, y, x + 15, y + 15) for x, y in [(10, 10), (10, 70), (70, 10), (70, 70)]]
    )


def uniform_selection(centres, count):
    distance = np.linalg.norm(centres - [50, 50], axis=1)
    chosen = [int(distance.argmin())]
    while len(chosen) < count:
        distances = np.linalg.norm(centres[:, None, :] - centres[chosen][None, :, :], axis=2)
        separation = distances.min(axis=1)
        separation[chosen] = -1
        chosen.append(int(separation.argmax()))
    return chosen


def greedy_selection(footprints, target, area, count):
    remaining = set(range(len(footprints)))
    uncovered = target
    uncovered_area = area
    selected = []
    for _ in range(count):
        best = max(
            remaining,
            key=lambda i: (
                round(footprints[i].intersection(uncovered).area, 8),
                round(footprints[i].intersection(uncovered_area).area, 8),
                -i,
            ),
        )
        selected.append(best)
        uncovered = uncovered.difference(footprints[best])
        uncovered_area = uncovered_area.difference(footprints[best])
        remaining.remove(best)
    return selected


def second_route(centres, chosen, cross_step):
    """Visit selected positions in alternating strip order."""
    order = []
    values = centres[chosen]
    bottom = float(centres[:, 1].min())
    lines = np.rint((values[:, 1] - bottom) / cross_step).astype(int)
    for i, line in enumerate(sorted(set(lines))):
        group = sorted(values[lines == line].tolist(), reverse=bool(i % 2))
        order.extend(group)
    path = sum(math.dist(a, b) for a, b in itertools.pairwise(order))
    flight = sum(max(math.dist(a, b) / SPEED, TRIGGER) for a, b in itertools.pairwise(order))
    return path, flight + max(len(set(lines)) - 1, 0) * TURN + OVERHEAD


def two_stage():
    """Compare 12 extra exposures per layout with paired random draws."""
    area = FARMS["square"]
    count = 12
    base, _ = survey(area, 2.4, 0.75, 0.65)
    fine, footprints = survey(area, 0.8, 0.75, 0.65)
    centres = np.array([[f.centroid.x, f.centroid.y] for f in footprints])
    rows = []
    seed = SEED
    for name in ("clustered", "dispersed"):
        target = priority_zone(name)
        assert target.area == 900
        shifted = area.intersection(affinity.translate(target, xoff=8, yoff=8))
        rng = np.random.default_rng(seed)
        strata = (centres[:, 0] >= 50).astype(int) + (centres[:, 1] >= 50).astype(int) * 2
        comparators = [
            ("uniform_maximin", 0, uniform_selection(centres, count)),
            ("greedy_known_priority", 0, greedy_selection(footprints, target, area, count)),
            ("greedy_shifted_priority", 0, greedy_selection(footprints, shifted, area, count)),
        ]
        comparators.extend(
            (
                "stratified_random",
                repetition,
                [
                    int(index)
                    for stratum in range(4)
                    for index in rng.choice(
                        np.flatnonzero(strata == stratum), count // 4, replace=False
                    )
                ],
            )
            for repetition in range(32)
        )
        for method, repetition, chosen in comparators:
            assert len(set(chosen)) == count
            exact = unary_union([footprints[i] for i in chosen])
            path, second_time = second_route(centres, chosen, fine["cross_step_m"])
            row = {
                "priority": name,
                "method": method,
                "repeat": repetition,
                "seed": seed,
                "base_images": base["images"],
                "fine_images": count,
                "base_time_s": base["route_time_s"],
                "added_path_m": path,
                "added_time_s": second_time,
                "total_time_s": base["route_time_s"] + second_time,
                "priority_fraction": exact.intersection(target).area / target.area,
                "fine_total_fraction": exact.intersection(area).area / area.area,
                "available_fine_images": fine["images"],
            }
            if method == "greedy_shifted_priority":
                row["prior_iou"] = target.intersection(shifted).area / target.union(shifted).area
            else:
                row["prior_iou"] = 1.0 if method == "greedy_known_priority" else ""
            rows.append(row)
    return rows
