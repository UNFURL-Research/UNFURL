import math
import unittest

import torch
from helpers import HP, T5, highway_inputs, put, scene, straight, traffic
from unfurl import common as C
from unfurl.analysis import CONTRASTS, opening_probability
from unfurl.highway_gate import highway_gate_filter
from unfurl.urban import LaneFrameSmoother, UrbanUNFURL, predict_multiview

NAMES = ("tau", "tau_ls", "tau_lin3")


def disabled(module, value=1e9):
    for n in NAMES:
        getattr(module, n).data.fill_(value)
    return module


class Statistic(unittest.TestCase):
    def test_contrasts_annihilate_quadratics(self):
        import numpy as np
        t = np.arange(5) - 2.0
        self.assertLess(abs(CONTRASTS @ np.stack([t ** 0, t, t ** 2], 1)).max(), 1e-12)
        self.assertLess(abs(CONTRASTS @ CONTRASTS.T - np.eye(2)).max(), 1e-12)

    def test_constant_jerk_threshold(self):
        s = LaneFrameSmoother(HP)
        limit = math.sqrt(10 * HP["tau"]) / 0.125
        for jerk, opened in ((0.99 * limit, False), (1.01 * limit, True)):
            b = scene()
            put(b, 0, 0, torch.stack([8 * T5 + jerk * T5 ** 3 / 6, 0 * T5], -1))
            self.assertEqual(bool(s._estimate_scene_s2(b["H5"], b["AS"])[0] > 0), opened)

    def test_low_threshold_setting_keeps_a_floor(self):
        s = disabled(LaneFrameSmoother(HP), 0.0)
        limit = math.sqrt(10 * 0.015) / 0.125
        for jerk, opened in ((0.99 * limit, False), (1.01 * limit, True)):
            b = scene()
            put(b, 0, 0, torch.stack([8 * T5 + jerk * T5 ** 3 / 6, 0 * T5], -1))
            self.assertEqual(bool(s._estimate_scene_s2(b["H5"], b["AS"])[0] > 0), opened)

    def test_opening_frequency_matches_chi_square(self):
        s, g, n = LaneFrameSmoother(HP), torch.Generator().manual_seed(1), 20000
        for agents in (1, 5):
            H = torch.zeros(n, agents, 5, 5)
            H[..., :2] = 0.3 * torch.randn(n, agents, 5, 2, generator=g)
            H[..., 2], H[..., 3] = 1, 1
            narrow = torch.zeros(n, agents, 3)
            f = float((s._estimate_scene_s2(H, narrow) > 0).float().mean())
            self.assertAlmostEqual(f, opening_probability(0.3, HP["tau"], agents), delta=0.015)


class BatchBehavior(unittest.TestCase):
    """Documents evaluated behavior. These tests must fail if the behavior is changed."""

    def sideways(self, B):
        b = scene(B)
        for i in range(B):
            put(b, i, 0, straight(8.0))
        b["AS"][0, 1, 1] = 0.7
        put(b, 0, 1, torch.stack([0 * T5 + 10, 2.2 * T5 + 6], -1))
        return b

    def test_width_condition_depends_on_other_windows(self):
        s = LaneFrameSmoother(HP)
        alone = self.sideways(1)
        self.assertEqual(float(s._estimate_scene_s2(alone["H5"], alone["AS"])[0]), 0.0)
        self.assertGreater(float(s(alone["H5"], alone["AS"], alone["L"], alone["LM"])[4][0]), 0.1)
        pair = self.sideways(2)
        pair["H5"][1, 0, :, :2] += 0.8 * torch.randn(5, 2, generator=torch.Generator().manual_seed(1))
        out = s(pair["H5"], pair["AS"], pair["L"], pair["LM"])[4]
        self.assertEqual(float(out[0]), 0.0)
        self.assertGreater(float(out[1]), 0.0)

    def test_closed_batch_equals_disabled_gate_in_all_views(self):
        torch.manual_seed(17)
        m, b = UrbanUNFURL(HP).eval(), traffic(3)
        y, p, _ = predict_multiview(m, b, n_views=4, use_bf16=False)
        disabled(m.denoiser)
        y0, p0, _ = predict_multiview(m, b, n_views=4, use_bf16=False)
        self.assertTrue(torch.equal(y, y0) and torch.equal(p, p0))

    def test_closed_window_in_mixed_batch_can_change(self):
        torch.manual_seed(17)
        m, b = UrbanUNFURL(HP).eval(), traffic(3)
        g = torch.Generator().manual_seed(100)
        b["H5"][2, ..., :2] += 0.7 * torch.randn(b["H5"][2, ..., :2].shape, generator=g)
        rot = C.rotate_batch(b, torch.full((3,), math.radians(10.0)))
        keys = [k for k in C.MK]
        with torch.no_grad():
            on = m.forward_full(*[rot[k] for k in keys])
            self.assertEqual(float(on["s2_hat"][0]), 0.0)
            kept = m.denoiser(rot["H5"], rot["AS"], rot["L"], rot["LM"])[0][0, ..., :2]
            self.assertTrue(torch.equal(kept, rot["H5"][0, ..., :2]))
            disabled(m.denoiser)
            off = m.forward_full(*[rot[k] for k in keys])
        self.assertGreater(float((on["pred"][0] - off["pred"][0]).abs().max()), 0.0)

    def test_common_shift(self):
        torch.manual_seed(3)
        m, b, w = UrbanUNFURL(HP).eval(), traffic(2), torch.tensor([3.0, -2.0])
        b["H5"][..., :2] += 0.6 * torch.randn(b["H5"][..., :2].shape, generator=torch.Generator().manual_seed(4))
        c = {k: v.clone() for k, v in b.items()}
        for k in ("H5", "L", "ME"):
            c[k][..., :2] += w
        with torch.no_grad():
            a, d = m.forward_full(*[b[k] for k in C.MK]), m.forward_full(*[c[k] for k in C.MK])
        self.assertTrue(bool((a["s2_hat"] > 0).all()))
        self.assertLess(float((d["pred"] - a["pred"] - w).abs().max()), 5e-3)


class HighwayFilter(unittest.TestCase):
    def test_clean_tracks_pass_and_noisy_tracks_change(self):
        H5, valid, _, _, H10, v10, _, _ = highway_inputs()
        hp = dict(tau=0.004934061369192589, q0=0.000864089669066148)
        _, same, s = highway_gate_filter(H10, v10, valid, hp)
        self.assertEqual(float(s.max()), 0.0)
        self.assertLess(float((same - (H10 - H10[:, -1:, :1])).abs().max()), 1e-5)
        g = torch.Generator().manual_seed(2)
        noisy = H10 + 0.3 * torch.randn(H10.shape, generator=g)
        _, out, s = highway_gate_filter(noisy, v10, valid, hp)
        self.assertGreater(float(s.min()), 0.0)


if __name__ == "__main__":
    unittest.main()
