import unittest

import numpy as np
import torch
from helpers import HP, highway_inputs, traffic
from unfurl import common as C
from unfurl.analysis import lateral_acceleration_limit, lateral_fit, rollout_weights, solve
from unfurl.highway import HighwayUNFURL, highway_objective, integrate_jerk_trapezoid
from unfurl.urban import UrbanBackbone, UrbanUNFURL, predict_multiview
from unfurl.urban_objectives import backbone_objective


class Propositions(unittest.TestCase):
    def test_ideal_field_gives_the_mean_for_every_step_count(self):
        b, mean = np.array([1.0, -2.0]), np.array([4.0, 3.0])
        field = lambda y, t: mean - b if t == 0 else (y - b) / t
        for method in ("euler", "heun"):
            for s in (1, 2, 3, 4, 8, 16):
                np.testing.assert_allclose(solve(field, b, s, method), mean, atol=1e-12)

    def test_unrolled_output_does_not_identify_the_field(self):
        c, v = np.array([0.7, -1.3]), lambda y, t: np.sin(y + 3 * t)
        for S in (1, 2, 4):
            centre, half = 1 - 1 / (2 * S), 1 / (2 * S)

            def bump(t):
                r = ((t - centre) / half) ** 2
                return np.exp(1 - 1 / (1 - r)) if r < 1 else 0.0
            w = lambda y, t: v(y, t) + 2 * S * bump(t) * c
            for y0 in (np.zeros(2), np.array([5.0, -3.0])):
                for method in ("euler", "heun"):
                    np.testing.assert_allclose(solve(w, y0, S, method), solve(v, y0, S, method), atol=1e-12)
                np.testing.assert_allclose(solve(w, y0, 2 * S, "euler") - solve(v, y0, 2 * S, "euler"), c, atol=1e-12)

    def test_trapezoidal_rollout(self):
        torch.manual_seed(0)
        p, v, a, j, dt, K = *(torch.randn(6, 2).double() for _ in range(3)), 4 * torch.randn(6, 25, 2).double(), 0.2, 25
        y, _, acc = integrate_jerk_trapezoid(p.float(), v.float(), a.float(), j.float())
        for k in (1, 7, 25):
            t = k * dt
            closed = p + t * v + 0.5 * t * t * a + torch.einsum("i,bic->bc", torch.tensor(rollout_weights(k, dt)), j[:, :k])
            self.assertLess(float((y[:, k - 1].double() - closed).abs().max()), 1e-4)
        q, u, w, exact = p, v, a, []
        for k in range(K):
            q = q + u * dt + w * dt ** 2 / 2 + j[:, k] * dt ** 3 / 6
            u = u + w * dt + j[:, k] * dt ** 2 / 2
            w = w + j[:, k] * dt
            exact.append(q)
        gap = y.double() - torch.stack(exact, 1)
        self.assertLess(float((gap - dt ** 2 / 12 * (acc.double() - a[:, None])).abs().max()), 1e-4)
        self.assertAlmostEqual(rollout_weights(25, dt).sum(), 5 ** 3 / 6 + 5 * dt ** 2 / 12, places=10)

    def test_lateral_fit(self):
        _, var, bias = lateral_fit(0.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(var, 0.6, places=3)
        self.assertAlmostEqual(bias, -0.25, places=3)
        self.assertAlmostEqual(lateral_acceleration_limit(0.6, 2.0), 1.518, places=3)


class Models(unittest.TestCase):
    def test_parameter_counts(self):
        n = lambda m: sum(p.numel() for p in m.parameters())
        self.assertEqual(n(UrbanBackbone(HP)), 28306920)
        self.assertEqual(n(UrbanUNFURL(HP)), 30246652)
        kw = dict(D=256, L_enc=3, M=8, heads=8)
        self.assertEqual(n(HighwayUNFURL(use_loc=1, **kw)), 7948498)
        self.assertEqual(n(HighwayUNFURL(use_loc=0, **kw)), 7877586)

    def test_urban_forward_and_step(self):
        torch.manual_seed(1)
        m, b = UrbanBackbone(HP, flow_steps_train=2), traffic(2)
        y, logp, _ = predict_multiview(m.eval(), b, n_views=4, use_bf16=False)
        self.assertEqual((tuple(y.shape), tuple(logp.shape)), ((2, 5, 12, 2), (2, 5)))
        self.assertTrue(bool((logp[:, :-1] >= logp[:, 1:]).all()))
        b["Y"] = torch.stack([torch.arange(1, 13) * 3.0, torch.zeros(12)], -1).repeat(2, 1, 1)
        noisy = C.inject_noise_gpu(b, 1.0, 0.85, torch.Generator().manual_seed(0), sig_dist="rho6_sharp")
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        m.train()
        out = m.forward_full(*[noisy[k] for k in C.MK])
        with torch.no_grad():
            clean = m.forward_full(*[b[k] for k in C.MK])
        loss, _ = backbone_objective(m, out, noisy, clean_out=clean, clean_b=b, gen=torch.Generator().manual_seed(0))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
        opt.step()
        self.assertTrue(bool(torch.isfinite(loss)))

    def test_mirror_twice_is_identity(self):
        b = traffic(2)
        b["LE"][..., 6], b["LE"][..., 7] = 1.0, 0.0
        f = torch.ones(2, dtype=torch.bool)
        c = C.mirror_batch(C.mirror_batch(b, f), f)
        for k in ("H5", "L", "LE", "ME", "O"):
            self.assertTrue(torch.equal(b[k], c[k]))

    def test_highway_forward_views_and_step(self):
        torch.manual_seed(2)
        m, x = HighwayUNFURL(D=256, L_enc=3, M=8, heads=8, use_loc=0), highway_inputs()
        with torch.no_grad():
            for flip in (False, True):
                self.assertEqual(tuple(m.eval().forward_full(*x, lat_flip=flip)["pred_rel"].shape), (2, 25, 2))
            o = m.forward_full(*x)
        base = torch.einsum("bm,bmtd->btd", o["z_m"].softmax(-1), o["Y_ego_m0"])
        self.assertLess(float((base - o["pred_base"]).abs().max()), 1e-4)
        m.train()
        out = m.forward_full(*x)
        t = (torch.arange(1, 26) * 0.2).view(1, 25, 1)
        target = torch.tensor([0.0, 14.0]) * t + torch.zeros(2, 1, 2)
        nbr = x[4][:, -1, 1:, None] + torch.tensor([0.0, 14.0]) * t
        loss, _ = highway_objective(m, out, target, nbr, torch.ones(2, 48, 25, dtype=torch.bool), gen=torch.Generator().manual_seed(0))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))


if __name__ == "__main__":
    unittest.main()
