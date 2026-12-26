import math
import unittest

import numpy as np
import helpers  # noqa: F401
from unfurl.analysis import lateral_acceleration_limit, lateral_fit, opening_probability, rollout_weights, solve

ZERO = lambda y, t: 0 * y


class Domains(unittest.TestCase):
    def bad(self, f, *a, err=ValueError, **k):
        with self.assertRaises(err):
            f(*a, **k)

    def test_solver_arguments(self):
        for m in ("rk4", "Heun", "", None):
            self.bad(solve, ZERO, [1.0], 2, m)
        for s in (0, -3):
            self.bad(solve, ZERO, [1.0], s)
        for s in (2.0, True, "2"):
            self.bad(solve, ZERO, [1.0], s, err=TypeError)
        for y in ([], [math.nan], [math.inf]):
            self.bad(solve, ZERO, y, 2)

    def test_field_results(self):
        for m in ("euler", "heun"):
            self.bad(solve, lambda y, t: 1.0, [1.0, 2.0], 2, m)
            self.bad(solve, lambda y, t: np.ones(3), [1.0, 2.0], 2, m)
            self.bad(solve, lambda y, t: y / 0.0 if t else y * math.nan, [1.0, 2.0], 2, m)
        late = lambda y, t: y * (math.nan if t == 1 else 1.0)
        self.bad(solve, late, [1.0], 2, "heun")
        self.assertTrue(np.isfinite(solve(late, [1.0], 2, "euler")).all())

    def test_solver_orders(self):
        exact = math.exp(1.0)
        e = {m: [abs(solve(lambda y, t: y, [1.0], s, m)[0] - exact) for s in (32, 64)] for m in ("euler", "heun")}
        self.assertAlmostEqual(math.log2(e["euler"][0] / e["euler"][1]), 1, delta=0.05)
        self.assertAlmostEqual(math.log2(e["heun"][0] / e["heun"][1]), 2, delta=0.05)

    def test_opening_probability(self):
        self.assertEqual(opening_probability(0, 0.08, 5), 0.0)
        self.assertEqual(opening_probability(0, 0, 5), 0.0)
        self.assertEqual(opening_probability(0.2, 0, 5), 1.0)
        self.assertEqual(opening_probability(1e-200, 0.08, 5), 0.0)
        for a in ((-0.1, 0.08, 5), (0.1, -0.08, 5), (math.nan, 0.08, 5), (0.1, math.inf, 5), (0.1, 0.08, 0)):
            self.bad(opening_probability, *a)
        self.bad(opening_probability, 0.1, 0.08, 2.5, err=TypeError)

    def test_rollout_weights(self):
        self.bad(rollout_weights, 0, 0.2)
        self.bad(rollout_weights, 5, 0.0)
        self.bad(rollout_weights, 5, math.nan)
        self.bad(rollout_weights, 5.0, 0.2, err=TypeError)

    def test_lateral_helpers(self):
        for a in ((-1, 0.5, 1, 1), (1, 1.5, 1, 1), (1, 0.5, -1, 1), (1, 0.5, 1, math.nan)):
            self.bad(lateral_fit, *a)
        for t in ([0.0], [-1.0, -1.0, 0.0], [0.0, -1.0], [-2.0, -1.0], [[-1.0, 0.0]], [math.nan, 0.0]):
            self.bad(lateral_fit, 1, 0.5, 1, 1, t)
        self.assertEqual(lateral_acceleration_limit(0, 2), 0.0)
        self.bad(lateral_acceleration_limit, -0.1, 2)
        self.bad(lateral_acceleration_limit, 0.6, 0)


if __name__ == "__main__":
    unittest.main()
