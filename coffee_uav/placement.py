"""Map-displacement experiment on the v3 fine grid. Coordinates are integer 0.1 mm."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

from . import model

UNIT = 10_000
SIDE = 100 * UNIT
PRIORITY = 900 * UNIT**2
RADIUS = 8 * UNIT
BUDGETS = (8, 12, 16)
BUFFERS = (0, 4, 8)
ERRORS = range(-8, 9, 2)
ORIENTATIONS = ("original", "mirror_x", "mirror_y", "mirror_xy")
# v1.0.0 used a floating-point maximin tie break. Preserve the recorded order for comparison.
PUBLISHED = (44, 99, 90, 9, 0, 59, 84, 50, 5, 22, 27, 66)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def patches(layout, orientation="original"):
    require(orientation in ORIENTATIONS, "Unknown reflection")
    target = model.priority_zone(layout)
    boxes = []
    for part in getattr(target, "geoms", [target]):
        x, y, r, t = (round(c * UNIT) for c in part.bounds)
        if orientation in ("mirror_x", "mirror_xy"):
            x, r = SIDE - r, SIDE - x
        if orientation in ("mirror_y", "mirror_xy"):
            y, t = SIDE - t, SIDE - y
        boxes.append((x, y, r, t))
    return tuple(sorted(boxes))


def translate(boxes, dx, dy):
    result = tuple((x + dx, y + dy, r + dx, t + dy) for x, y, r, t in boxes)
    require(all(0 <= x < r <= SIDE and 0 <= y < t <= SIDE for x, y, r, t in result),
            "Map would lose target area at the plot boundary")
    return result


def intervals(observed, radius):
    """Common translation of every patch, restricted to keep all patches inside."""
    require(radius >= 0, "Negative displacement radius")
    return tuple((max(-radius, -min(b[k] for b in observed)),
                  min(radius, SIDE - max(b[k + 2] for b in observed))) for k in (0, 1))


def envelope(observed, radius):
    (left, right), (bottom, top) = intervals(observed, radius)
    return tuple((x + left, y + bottom, r + right, t + top) for x, y, r, t in observed)


def lengths(edges, low, high):
    """Overlap of one or more intervals with every elementary segment."""
    return np.maximum(0, np.minimum(edges[1:], high) - np.maximum(edges[:-1], low))


@dataclass(frozen=True)
class Plan:
    ids: tuple
    full_after: int | None


class FineGrid:
    def __init__(self):
        area = model.FARMS["square"]
        self.base, _ = model.survey(area, 2.4, 0.75, 0.65)
        self.fine, fp = model.survey(area, 0.8, 0.75, 0.65)
        require(len(fp) == 100 and self.base["images"] == 6, "Unexpected v3 grid")
        coords = np.array([p.bounds for p in fp]) * UNIT
        bounds = np.rint(coords).astype(np.int64)
        require(np.max(abs(bounds - coords)) < 1e-5, "Inexact footprint coordinates")
        self.centres = (bounds[:, :2] + bounds[:, 2:]) // 2
        self.edges = [np.unique(np.clip(bounds[:, [k, k+2]], 0, SIDE)) for k in (0, 1)]
        x, y = self.edges
        self.cell = np.outer(np.diff(y), np.diff(x))
        self.masks = np.array([
            np.outer((y[:-1] >= b) & (y[1:] <= t), (x[:-1] >= l) & (x[1:] <= r))
            for l, b, r, t in bounds
        ])
        require(self.cell.sum() == SIDE**2 and self.masks.any(axis=0).all(), "Incomplete grid")
        self.cover = self.masks.reshape(len(fp), -1).astype(np.int64)

    def weights(self, rectangles):
        x, y = self.edges
        w = np.zeros_like(self.cell)
        for left, bottom, right, top in rectangles:
            w += np.outer(lengths(y, bottom, top), lengths(x, left, right))
        require(np.all(w <= self.cell), "This experiment requires disjoint patches")
        return w

    def choose(self, observed, buffer_m, count):
        """Use the supplied map only. Score the true patches after freezing the plan."""
        require(buffer_m in BUFFERS and 1 <= count <= len(self.masks), "Invalid planning rule")
        w = self.weights(envelope(observed, buffer_m * UNIT)).ravel()
        cells = self.cell.ravel()
        free = np.ones_like(w)
        selected = []
        full_after = None
        for step in range(count):
            target = self.cover @ (free * w)
            if selected:
                target[selected] = -1
            tied = np.flatnonzero(target == target.max())
            gain = self.cover[tied] @ (free * cells)
            pick = int(tied[gain.argmax()])
            selected.append(pick)
            free[self.cover[pick] != 0] = 0
            if full_after is None and not (free @ w):
                full_after = step + 1
        return Plan(tuple(selected), full_after)

    def candidates(self, observed):
        """Choose by the lowest covered area over all feasible map translations."""
        plans = {b: self.choose(observed, b, max(BUDGETS)) for b in BUFFERS}
        for n in BUDGETS:
            scores = {}
            for b, plan in plans.items():
                ids = plan.ids[:n]
                worst, wx, wy = self.bounds(ids, observed)
                # Ranking must never depend on the true patches.
                whole = int(self.cell[self.union(ids)].sum())
                _, seconds = model.second_route(self.centres / UNIT, list(ids),
                                                self.fine["cross_step_m"])
                scores[b] = ((worst, whole, -round(seconds, 6), -b), wx, wy)
            winner = max(BUFFERS, key=lambda b: scores[b][0])
            for b, plan in plans.items():
                rank, wx, wy = scores[b]
                yield n, b, plan, rank[0], wx, wy, b == winner

    def maximin_sets(self, count=12):
        """Enumerate distinct terminal sets, not all orderings of the same set."""
        require(1 <= count <= 12, "Exhaustive enumeration is limited to 12 shots")
        xy = self.centres
        central = ((xy - SIDE // 2) ** 2).sum(axis=1)
        distances = ((xy[:, None] - xy[None, :]) ** 2).sum(axis=2)
        states = {frozenset([int(k)]) for k in np.flatnonzero(central == central.min())}
        first = [int(central.argmin())]

        def options(indices):
            sep = distances[:, list(indices)].min(axis=1)
            return np.flatnonzero(sep == sep.max()).tolist()

        for _ in range(1, count):
            states = {st | {k} for st in states for k in options(st)}
            first.append(options(first)[0])
        return sorted(tuple(sorted(st)) for st in states), tuple(first)

    def union(self, ids):
        require(len(ids) == len(set(ids)) > 0 and min(ids) >= 0 and max(ids) < 100,
                "Exposure indices must be unique and in range")
        return self.masks[list(ids)].any(axis=0)

    @lru_cache(maxsize=4096)
    def metrics(self, ids, truth):
        mask = self.union(ids)
        xy = self.centres / UNIT
        path, t = model.second_route(xy, list(ids), self.fine["cross_step_m"])
        return dict(whole_m2=int(self.cell[mask].sum()) / UNIT**2,
                    priority_m2=int(self.weights(truth)[mask].sum()) / UNIT**2,
                    revisit_m=round(path, 6), total_s=round(self.base["route_time_s"] + t, 6))

    def bounds(self, ids, observed, radius=RADIUS):
        """Exact worst coverage under one continuous x,y translation in the given box.

        On each displacement cell, area is bilinear. Its minimum occurs at a corner.
        Crossings of a target edge and any footprint edge partition the displacement box.
        """
        mask = self.union(ids).astype(np.int64)
        offsets = []
        for k, (lo, hi) in enumerate(intervals(observed, radius)):
            crossings = {lo, hi}
            for rect in observed:
                for i in (k, k + 2):
                    crossings.update(int(x - rect[i]) for x in self.edges[k]
                                     if lo < x - rect[i] < hi)
            offsets.append(np.array(sorted(crossings), dtype=np.int64))
        dx, dy = offsets
        values = np.zeros((len(dy), len(dx)), dtype=np.int64)
        for l, b, r, t in observed:
            xx = lengths(self.edges[0], l + dx[:, None], r + dx[:, None])
            yy = lengths(self.edges[1], b + dy[:, None], t + dy[:, None])
            values += yy @ mask @ xx.T
        j, i = np.unravel_index(values.argmin(), values.shape)
        return int(values[j, i]) / UNIT**2, int(dx[i]), int(dy[j])


def ids_text(ids):
    return " ".join(map(str, ids))


def priority_runs(grid):
    for layout, orientation in product(("clustered", "dispersed"), ORIENTATIONS):
        truth = patches(layout, orientation)
        for dx, dy in product(ERRORS, repeat=2):
            observed = translate(truth, dx * UNIT, dy * UNIT)
            for n, b, plan, worst, wx, wy, chosen in grid.candidates(observed):
                ids = plan.ids[:n]
                metrics = grid.metrics(ids, truth)
                require(0 <= worst <= metrics["priority_m2"] <= 900, "Invalid area bound")
                full = plan.full_after
                yield dict(layout=layout, orientation=orientation, dx_m=dx, dy_m=dy,
                           buffer_m=b, shots=n, chosen=int(chosen), **metrics, worst_m2=worst,
                           witness_x_m=wx / UNIT, witness_y_m=wy / UNIT,
                           saturated_after=full if full and full <= n else "", selected=ids_text(ids))


def maximin_runs(grid):
    choices, first = grid.maximin_sets()
    original = tuple(sorted(PUBLISHED))
    require(original in choices, "Published route is not an exact maximin set")
    for layout, orientation in product(("clustered", "dispersed"), ORIENTATIONS):
        truth = patches(layout, orientation)
        for i, ids in enumerate(choices):
            yield dict(layout=layout, orientation=orientation, set_id=i,
                       published=int(ids == original), lowest_index=int(ids == tuple(sorted(first))),
                       **grid.metrics(ids, truth), selected=ids_text(ids))
