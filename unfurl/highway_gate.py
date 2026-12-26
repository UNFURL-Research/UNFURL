"""Inference-time 10 Hz gate and constant-acceleration filter used in the highway noise test."""
import numpy as np
import torch


@torch.no_grad()
def fit_highway_gate(data, dev, max_n=8192):
    sel = data.dev_sel[:min(max_n, len(data.dev_sel))]
    s_list = []
    for i in range(0, len(sel), 1024):
        H, _, _, _, H10, v10, _, _, _, _, _, _, _ = data.get("dev", sel[i:i + 1024], with_nbr_fut=False)
        Hw = (H10 + H[:, -1, 0, :][:, None, None, :]).double()
        ok3 = v10[:, 2:] & v10[:, 1:-1] & v10[:, :-2]
        d2 = Hw[:, 2:] - 2.0 * Hw[:, 1:-1] + Hw[:, :-2]
        cnt = ok3.double().sum((1, 2)).clamp(min=1.0)
        s2_ax = ((d2 ** 2) * ok3.unsqueeze(-1).double()).sum((1, 2)) / (6.0 * cnt.unsqueeze(-1))
        s_list.append((0.5 * (s2_ax[:, 0] + s2_ax[:, 1])).cpu().numpy())
    s_all = np.concatenate(s_list)
    return {
        "tau": float(np.quantile(s_all, 0.995)),
        "q0": float(np.median(s_all)),
        "n_dev_sel_calibrated": int(len(s_all)),
    }


@torch.no_grad()
def highway_gate_filter(Hw10, v10, valid5, hp):
    dev = Hw10.device
    Hw = Hw10.double()
    ok3 = v10[:, 2:] & v10[:, 1:-1] & v10[:, :-2]
    d2 = Hw[:, 2:] - 2.0 * Hw[:, 1:-1] + Hw[:, :-2]
    cnt = ok3.double().sum((1, 2)).clamp(min=1.0)
    s2_ax = ((d2 ** 2) * ok3.unsqueeze(-1).double()).sum((1, 2)) / (6.0 * cnt.unsqueeze(-1))
    s2_pool = 0.5 * (s2_ax[:, 0] + s2_ax[:, 1])
    active = (s2_pool > hp["tau"]) & (ok3.sum((1, 2)) >= 10)
    if not bool(active.any()):
        p0 = Hw10[:, -1, 0, :]
        return (
            Hw10[:, ::2] * valid5.unsqueeze(-1).float(),
            (Hw10 - p0[:, None, None, :]) * v10.unsqueeze(-1).float(),
            torch.zeros_like(s2_pool, dtype=torch.float32),
        )

    s2_hat = torch.where(active, (s2_pool - hp["q0"]).clamp(min=0.0), torch.zeros_like(s2_pool))
    tt = torch.linspace(-3.0, 0.0, Hw10.shape[1], device=dev, dtype=torch.float64)
    PHI_Q = torch.stack([torch.ones_like(tt), tt, 0.5 * tt * tt], dim=-1)
    W = v10.double()
    PhW = PHI_Q[None, :, None, :] * W.unsqueeze(-1)
    G_base = torch.einsum("btai,tk->baik", PhW, PHI_Q)

    G0 = G_base.clone()
    G0[..., 0, 0] += 1e-4
    G0[..., 1, 1] += 1e-4
    G0[..., 2, 2] += (s2_hat / 0.08).clamp(min=1e-3)[:, None]
    c0 = torch.linalg.solve(G0, torch.einsum("btai,bta->bai", PhW, Hw[..., 0]).unsqueeze(-1)).squeeze(-1)
    hat0 = torch.einsum("ti,bai->bta", PHI_Q, c0)

    G1 = G_base.clone()
    G1[..., 0, 0] += 1e-4
    G1[..., 1, 1] += 1e-4
    G1[..., 2, 2] += (s2_hat / 2.0).clamp(min=1e-3)[:, None]
    c1 = torch.linalg.solve(G1, torch.einsum("btai,bta->bai", PhW, Hw[..., 1]).unsqueeze(-1)).squeeze(-1)
    hat1 = torch.einsum("ti,bai->bta", PHI_Q, c1)

    H_poly = torch.stack([hat0, hat1], dim=-1)
    n_obs = W.sum(dim=1, keepdim=True)
    alpha = (
        (s2_hat / (s2_hat + 0.001)).view(-1, 1, 1, 1)
        * (n_obs >= 4).double().unsqueeze(-1)
        * active.view(-1, 1, 1, 1).double()
    )
    Hc = ((1.0 - alpha) * Hw + alpha * H_poly).float() * v10.unsqueeze(-1).float()
    p0 = Hc[:, -1, 0, :]
    return (
        Hc[:, ::2] * valid5.unsqueeze(-1).float(),
        (Hc - p0[:, None, None, :]) * v10.unsqueeze(-1).float(),
        s2_hat.float(),
    )
