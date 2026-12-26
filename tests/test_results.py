import json
import math
import unittest
from pathlib import Path

import helpers  # noqa: F401

R = json.load(open(Path(__file__).resolve().parents[1] / "results/aggregate.json"))


class Aggregate(unittest.TestCase):
    def test_pooled_highway_error_matches_subsets(self):
        for reg in R["ngsim"]["regimes"].values():
            t = reg["test"]
            for part in ("per_session", "per_regime"):
                self.assertEqual(sum(v["n"] for v in t[part].values()), t["n"])
                for h in range(5):
                    pooled = math.sqrt(sum(v["n"] * v["vec_rmse"][h] ** 2 for v in t[part].values()) / t["n"])
                    self.assertAlmostEqual(pooled, t["vec_rmse"][h], delta=2e-4)
            for h in range(5):
                self.assertAlmostEqual(t["vec_rmse"][h] / math.sqrt(2), t["axis_rmse_secondary"][h], delta=1.1e-4)

    def test_default_solver_is_the_reference(self):
        n = R["nus"]
        self.assertEqual(n["ode_sweep"]["heun_4"]["clean"], n["noise_curve"]["0"]["calibrated_gate"])
        self.assertEqual(n["ode_sweep"]["heun_4"]["rho6"], n["noise_curve"]["6"]["calibrated_gate"])

    def test_only_aggregates(self):
        def longest(o):
            if isinstance(o, dict):
                return max([0] + [longest(v) for v in o.values()])
            if isinstance(o, list):
                return max([len(o)] + [longest(v) for v in o])
            return 0
        self.assertLessEqual(longest(R), 5)


if __name__ == "__main__":
    unittest.main()
