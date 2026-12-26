import unittest

import numpy as np
import helpers  # noqa: F401
from unfurl.resampling import scene_block_stats, scene_ci_only, vehicle_cluster_ci, vehicle_paired_perm

R = np.random.RandomState(0)
A, B, S = R.rand(60), R.rand(60), np.repeat(np.arange(12), 5)
SE, SF, N = 30 * R.rand(20, 5), 30 * R.rand(20, 5), R.randint(1, 40, 20).astype(float)


class ValidInput(unittest.TestCase):
    """Reference numbers were computed with the unvalidated evaluation code on the same arrays."""

    def test_reference_values(self):
        r = scene_block_stats(A, B, S, 500, 500)
        for k, v in REF["scene"].items():
            np.testing.assert_allclose(r[k], v, rtol=0, atol=0)
        self.assertEqual(scene_ci_only(A, S, 500), REF["ci"])
        self.assertEqual(vehicle_cluster_ci(SE, N, 300), REF["vehicle_ci"])
        self.assertEqual(vehicle_paired_perm(SE, SF, N, 300), REF["vehicle_perm"])

    def test_integer_and_string_groups_agree(self):
        a, b = scene_block_stats(A, B, S, 200, 200), scene_block_stats(A, B, np.array([f"{s:03d}" for s in S]), 200, 200)
        self.assertEqual(a, b)


class IntegerInput(unittest.TestCase):
    def test_no_wraparound_in_scene_helpers(self):
        a, b, ids = np.array([1, 2, 3]), np.array([2, 3, 4]), np.arange(3)
        for t in (np.uint8, np.uint16, np.uint64, np.int8, np.int64):
            r = scene_block_stats(a.astype(t), b.astype(t), ids, 200, 200)
            self.assertEqual(r["delta_a_minus_b"], -1.0)
            self.assertEqual(r, scene_block_stats(a.astype(float), b.astype(float), ids, 200, 200))
            self.assertEqual(scene_ci_only(a.astype(t), ids, 200), scene_ci_only(a.astype(float), ids, 200))

    def test_no_wraparound_in_vehicle_helpers(self):
        a, b, n = np.full((4, 5), 100), np.full((4, 5), 200), np.array([1, 2, 3, 4])
        for t in (np.uint8, np.uint32, np.int16):
            r = vehicle_paired_perm(a.astype(t), b.astype(t), n.astype(t), 200)
            self.assertLess(r["1s"]["delta_rmse"], 0)
            self.assertEqual(r, vehicle_paired_perm(a.astype(float), b.astype(float), n.astype(float), 200))
            self.assertEqual(vehicle_cluster_ci(a.astype(t), n.astype(t), 200), vehicle_cluster_ci(a.astype(float), n.astype(float), 200))

    def test_single_precision_is_not_promoted(self):
        a, b = A.astype(np.float32), B.astype(np.float32)
        d = np.bincount(S, weights=a - b).sum() / 60
        self.assertEqual(scene_block_stats(a, b, S, 200, 200)["delta_a_minus_b"], float(d))


class InvalidInput(unittest.TestCase):
    def bad(self, f, *a, err=ValueError):
        with self.assertRaises(err):
            f(*a)

    def test_single_nan_is_rejected(self):
        x = np.arange(10.0)
        x[3] = np.nan
        self.bad(scene_block_stats, x, np.ones(10), np.arange(10), 500, 500)
        self.bad(scene_block_stats, np.ones(10), x, np.arange(10), 500, 500)
        self.bad(scene_ci_only, x, np.arange(10), 500)
        for v in (np.nan, np.inf):
            e = SE.copy()
            e[2, 3] = v
            self.bad(vehicle_cluster_ci, e, N, 300)
            self.bad(vehicle_paired_perm, e, SF, N, 300)
            self.bad(vehicle_paired_perm, SE, e, N, 300)

    def test_shapes(self):
        self.bad(scene_block_stats, A, B[:-1], S, 200, 200)
        self.bad(scene_block_stats, A, B, S[:-1], 200, 200)
        self.bad(scene_ci_only, A.reshape(6, 10), S, 200)
        self.bad(scene_ci_only, np.array([]), np.array([], int), 200)
        self.bad(vehicle_cluster_ci, SE[:, :4], N, 300)
        self.bad(vehicle_cluster_ci, SE[:-1], N, 300)
        self.bad(vehicle_paired_perm, SE, SF[:-1], N, 300)

    def test_groups(self):
        self.bad(scene_ci_only, A, S.astype(float), 200, err=TypeError)
        self.bad(scene_ci_only, A, np.zeros(60, int), 200)
        self.bad(scene_ci_only, A, np.array([""] + ["a"] * 59), 200)
        self.bad(scene_ci_only, A, np.array([None] * 60, dtype=object), 200, err=TypeError)

    def test_errors_and_counts(self):
        self.bad(vehicle_cluster_ci, -SE, N, 300)
        for v in (0.0, -1.0, 1.5, np.nan):
            n = N.copy()
            n[0] = v
            self.bad(vehicle_cluster_ci, SE, n, 300)
            self.bad(vehicle_paired_perm, SE, SF, n, 300)

    def test_draws(self):
        for v in (0, -5, 99):
            self.bad(scene_ci_only, A, S, v)
            self.bad(scene_block_stats, A, B, S, 200, v)
            self.bad(vehicle_paired_perm, SE, SF, N, v)
        for v in (200.0, True, "200"):
            self.bad(vehicle_cluster_ci, SE, N, v, err=TypeError)


REF = {'ci': {'ci95': [0.4522139031169559, 0.5744602858454564], 'mean': 0.5164132568884571, 'n_scenes': 12},
 'scene': {'ci95_a': [0.4522139031169559, 0.5744602858454564],
           'ci95_delta': [-0.10221401326715143, 0.17393271397044074],
           'delta_a_minus_b': 0.03904279965810099,
           'mean_a': 0.5164132568884572,
           'n_scenes': 12,
           'n_windows': 60,
           'p_scene_block_perm': 0.5728542914171657},
 'vehicle_ci': {'1s': [0.8058, 1.1024], '2s': [0.6408, 0.9602], '3s': [0.7626, 1.0501], '4s': [0.7765, 1.0854], '5s': [0.7093, 1.1042]},
 'vehicle_perm': {'1s': {'delta_rmse': 0.0486, 'p_veh_block_perm': 0.53156146179402},
                  '2s': {'delta_rmse': -0.0945, 'p_veh_block_perm': 0.2591362126245847},
                  '3s': {'delta_rmse': 0.0349, 'p_veh_block_perm': 0.6943521594684385},
                  '4s': {'delta_rmse': 0.03, 'p_veh_block_perm': 0.7508305647840532},
                  '5s': {'delta_rmse': -0.0337, 'p_veh_block_perm': 0.7209302325581395}}}


if __name__ == "__main__":
    unittest.main()
