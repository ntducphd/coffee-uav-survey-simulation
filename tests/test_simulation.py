"""Regression tests for flight geometry and image placement."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from coffee_uav import model
from coffee_uav.evidence import (
    REFERENCE,
    compare_csv,
    priority_summary,
    table_one,
    validate,
    write_rows,
)


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry = model.geometry_grid()
        cls.stage = model.two_stage()

    def test_all_reference_fields(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            write_rows(folder / "geometry.csv", self.geometry)
            write_rows(folder / "two_stage.csv", self.stage)
            self.assertEqual(set(validate(folder)), {"geometry.csv", "two_stage.csv"})

    def test_distinct_designs(self):
        names = ("farm", "gsd_cm", "forward", "side", "heading_deg")
        keys = {tuple(r[k] for k in names) for r in self.geometry}
        self.assertEqual(len(keys), 72)
        self.assertEqual(len(self.geometry), 288)
        self.assertEqual({g.area for g in model.FARMS.values()}, {10000.0})

    def test_fixed_route_on_changed_surface(self):
        nominal = {
            tuple(r[k] for k in ("farm", "gsd_cm", "forward", "side", "heading_deg")): r
            for r in self.geometry
            if r["perturbation"] == "nominal"
        }
        for row in self.geometry:
            if row["perturbation"].startswith("surface_"):
                key = tuple(row[k] for k in ("farm", "gsd_cm", "forward", "side", "heading_deg"))
                for field in ("images", "strips", "route_time_s"):
                    self.assertEqual(row[field], nominal[key][field])
            if row["perturbation"] != "surface_5m_nearer":
                self.assertAlmostEqual(row["coverage_fraction"], 1)
            self.assertLessEqual(row["speed_m_s"] * model.TRIGGER, row["forward_step_m"] + 1e-10)
        worst = min(self.geometry, key=lambda r: r["coverage_fraction"])
        self.assertEqual(worst["farm"], "narrow")
        self.assertEqual(round(worst["coverage_fraction"] * 100, 1), 87.8)

    def test_table_one(self):
        rows = table_one(self.geometry)
        self.assertEqual((len(rows), len(rows[0])), (4, 11))
        self.assertEqual([r["images_1.5cm"] for r in rows], [20, 32, 30, 48])
        self.assertEqual([r["lines_1.5cm"] for r in rows], [5, 8, 5, 8])
        self.assertEqual([r["time_s_1.5cm"] for r in rows], ["118.6", "164.6", "118.6", "164.6"])

    def test_priority_budget_and_paired_sampling(self):
        self.assertEqual(len(self.stage), 70)
        draws = {}
        for row in self.stage:
            self.assertEqual(
                (row["base_images"], row["fine_images"], row["available_fine_images"]), (6, 12, 100)
            )
            self.assertAlmostEqual(row["total_time_s"], row["base_time_s"] + row["added_time_s"])
            if row["method"] == "greedy_known_priority":
                self.assertAlmostEqual(row["priority_fraction"], 1.0)
            elif row["method"] == "stratified_random":
                draws.setdefault(row["priority"], {})[row["repeat"]] = (
                    row["added_path_m"],
                    row["fine_total_fraction"],
                )
        self.assertEqual(set(draws["clustered"]), set(range(32)))
        self.assertEqual(draws["clustered"], draws["dispersed"])

    def test_dispersed_priority_ranking(self):
        summary = priority_summary(self.stage)
        self.assertEqual(len(summary), 8)
        metrics = {
            r["method"]: (r["whole_plot_pct"], r["priority_area_pct"])
            for r in summary
            if r["layout"] == "dispersed"
        }
        self.assertEqual(metrics["uniform_maximin"], ("80.4", "82.2"))
        self.assertEqual(metrics["greedy_shifted_priority"], ("83.8", "79.3"))

    def test_invalid_input(self):
        for gsd, forward, side, change in [
            (0, 0.75, 0.65, 0),
            (1.5, 1, 0.65, 0),
            (1.5, 0.75, -0.1, 0),
            (0.8, 0.75, 0.65, -24),
        ]:
            with self.assertRaises(ValueError):
                model.survey(model.FARMS["square"], gsd, forward, side, height_change=change)
        with self.assertRaises(ValueError):
            model.priority_zone("unknown")

    def test_tampering_detected(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "two_stage.csv"
            for field, value in (
                ("seed", model.SEED + 1),
                ("priority_fraction", float("nan")),
                ("prior_iou", 0),
                ("priority", "changed"),
            ):
                altered = [dict(self.stage[0], **{field: value}), *self.stage[1:]]
                write_rows(path, altered)
                with self.assertRaises(ValueError):
                    compare_csv(path, REFERENCE / path.name, 70)
            write_rows(path, self.stage[:-1])
            with self.assertRaises(ValueError):
                compare_csv(path, REFERENCE / path.name, 70)


if __name__ == "__main__":
    unittest.main()
