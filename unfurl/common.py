"""Shared urban tensors, geometry, attention blocks and token encoders."""
import contextlib
import itertools
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HIST, FUT, DT = 5, 12, 0.5
N_ACLS, N_OCLS = 6, 5
TT_NP = (np.arange(HIST, dtype=np.float64) - (HIST - 1)) * DT
PHI_NP = np.stack([np.ones_like(TT_NP), TT_NP, TT_NP ** 2], axis=1)
PERMS5_NP = np.array(list(itertools.permutations(range(5))), dtype=np.int64)
MK = ("H5", "AS", "state", "O", "OC", "OM", "L", "LF", "LM", "LE", "ME", "MEF", "MEM", "LX")


def amp_ctx(device, enabled=True):
    if not enabled:
        return contextlib.nullcontext()
    dev_type = device.type if isinstance(device, torch.device) else str(device)
    return torch.amp.autocast(dev_type, dtype=torch.bfloat16)


def ols_resid_np(H):
    v = H[..., 2] > 0
    full = v.sum(-1) >= 4
    W = v.astype(np.float64)[..., None]
    PhW = PHI_NP[None, None] * W
    G = np.einsum("naki,kj->naij", PhW, PHI_NP) + 1e-9 * np.eye(3)
    rss = np.zeros(H.shape[:2], dtype=np.float64)
    for ax in range(2):
        y = H[..., ax].astype(np.float64) * v
        b = np.einsum("naki,nak->nai", PhW, y)
        c = np.linalg.solve(G, b[..., None])[..., 0]
        r = (y - np.einsum("ki,nai->nak", PHI_NP, c)) * v
        rss += (r ** 2).sum(-1)
    dof = np.where(full, 2 * (v.sum(-1) - 3), 0)
    rss = np.where(full, rss, 0.0)
    D = dof.sum(1)
    S = np.where(D > 0, rss.sum(1) / np.maximum(D, 1), 0.0)
    return S, D


def lat_slip_resid_np(H_clean, AS_clean=None):
    v = H_clean[..., 2] > 0.5
    ok_p = v[:, :, 1:] & v[:, :, :-1]
    cs1 = H_clean[:, :, 1:, 3:5].astype(np.float64)
    cs0 = H_clean[:, :, :-1, 3:5].astype(np.float64)
    n1 = np.linalg.norm(cs1, axis=-1, keepdims=True)
    n0 = np.linalg.norm(cs0, axis=-1, keepdims=True)
    def1 = np.zeros_like(cs1); def1[..., 0] = 1.0
    def0 = np.zeros_like(cs0); def0[..., 0] = 1.0
    u1 = np.where(n1 > 0.25, cs1 / np.maximum(n1, 1e-8), def1)
    u0 = np.where(n0 > 0.25, cs0 / np.maximum(n0, 1e-8), def0)
    smooth = (u1 * u0).sum(-1) > 0.80
    if AS_clean is not None:
        is_veh = (AS_clean[..., 1] > 1.5)[..., None]
    else:
        is_veh = np.ones_like(smooth, dtype=bool)
    valid = ok_p & smooth & is_veh
    um = u1 + u0
    um = um / np.maximum(np.linalg.norm(um, axis=-1, keepdims=True), 1e-8)
    nm = np.stack([-um[..., 1], um[..., 0]], axis=-1)
    dxy = H_clean[:, :, 1:, :2].astype(np.float64) - H_clean[:, :, :-1, :2].astype(np.float64)
    lat = (dxy * nm).sum(-1)
    nd = valid.sum(axis=(1, 2))
    sl = np.where(nd > 0, np.where(valid, (lat ** 2) / 2.0, 0.0).sum(axis=(1, 2)) / np.maximum(nd, 1), 0.0)
    return sl, nd


def fit_gate_thresholds(H_clean, state_clean, AS_clean=None):
    S, D = ols_resid_np(H_clean)
    v_ok = D > 0
    tau = float(np.quantile(S[v_ok], 0.99))
    q0 = float(S[v_ok].mean())
    va = float(np.mean(state_clean[:, 1].astype(np.float64) ** 2))
    vv = float(np.mean(state_clean[:, 0].astype(np.float64) ** 2))
    mu_v = float(np.mean(state_clean[:, 0].astype(np.float64)))
    var_v = float(np.var(state_clean[:, 0].astype(np.float64)))
    sl, nd = lat_slip_resid_np(H_clean, AS_clean)
    ls_ok = nd > 0
    tau_ls = float(np.quantile(sl[ls_ok], 0.998)) if bool(ls_ok.any()) else 0.085
    q0_ls = float(sl[ls_ok].mean()) if bool(ls_ok.any()) else 0.004
    v3 = H_clean[..., 2] > 0.5
    ok3 = v3[:, :, 4] & v3[:, :, 3] & v3[:, :, 2]
    cs4 = H_clean[:, :, 4, 3:5].astype(np.float64)
    cs2 = H_clean[:, :, 2, 3:5].astype(np.float64)
    n4 = np.maximum(np.linalg.norm(cs4, axis=-1, keepdims=True), 1e-8)
    n2 = np.maximum(np.linalg.norm(cs2, axis=-1, keepdims=True), 1e-8)
    u4, u2 = cs4 / n4, cs2 / n2
    sm3 = (u4 * u2).sum(-1) > 0.88
    is_v3 = (AS_clean[..., 1] > 1.5) if AS_clean is not None else np.ones(H_clean.shape[:2], dtype=bool)
    val3 = ok3 & sm3 & is_v3
    um3 = (u4 + u2) / np.maximum(np.linalg.norm(u4 + u2, axis=-1, keepdims=True), 1e-8)
    xyc = H_clean[..., :2].astype(np.float64)
    d2_lon = ((xyc[:, :, 4] - 2.0 * xyc[:, :, 3] + xyc[:, :, 2]) * um3).sum(-1)
    nd3 = val3.sum(axis=1)
    s3 = np.where(nd3 > 0, np.where(val3, (d2_lon ** 2) / 6.0, 0.0).sum(axis=1) / np.maximum(nd3, 1), 0.0)
    ok_s3 = nd3 > 0
    tau_lin3 = float(np.quantile(s3[ok_s3], 0.9995)) if bool(ok_s3.any()) else 0.30
    q0_lin3 = float(s3[ok_s3].mean()) if bool(ok_s3.any()) else 0.02
    return {
        "tau": tau,
        "q0": max(q0, 1e-5),
        "Va": max(va, 0.25),
        "Vv": max(vv, 10.0),
        "mu_v": max(mu_v, 1.0),
        "var_v": max(var_v, 4.0),
        "tau_ls": max(tau_ls, 0.04),
        "q0_ls": max(q0_ls, 1e-5),
        "tau_lin3": max(tau_lin3, 0.22),
        "q0_lin3": max(q0_lin3, 1e-4),
    }


def compute_state_gpu(H5):
    h = H5[:, 0, :, :2].float()
    m = H5[:, 0, :, 2] > 0.5
    ok1 = m[:, 4] & m[:, 3]
    d1 = (h[:, 4] - h[:, 3]) / DT
    v1 = torch.where(ok1, torch.hypot(d1[:, 0], d1[:, 1]), torch.zeros_like(h[:, 0, 0]))
    ok2 = ok1 & m[:, 2]
    d0 = (h[:, 3] - h[:, 2]) / DT
    v0 = torch.hypot(d0[:, 0], d0[:, 1])
    a = torch.where(ok2, (v1 - v0) / DT, torch.zeros_like(v1))
    cross = d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0]
    dot = (d0 * d1).sum(-1)
    dth = torch.atan2(cross, dot)
    k = torch.where(ok2 & (v1 > 0.5), dth / (v1 * DT).clamp(min=1e-3), torch.zeros_like(v1))
    return torch.stack([v1, a, k], dim=-1)


def ols5_velocity_gpu(H5_flat):
    xy = H5_flat[..., :2].float()
    w = (H5_flat[..., 2] > 0.5).float()
    tt = torch.tensor([-2.0, -1.5, -1.0, -0.5, 0.0], device=xy.device, dtype=torch.float32).view(1, 5)
    w_sum = w.sum(dim=1, keepdim=True).clamp(min=1.0)
    t_bar = (w * tt).sum(dim=1, keepdim=True) / w_sum
    dt_c = (tt - t_bar) * w
    denom = (dt_c ** 2).sum(dim=1, keepdim=True)
    num = (dt_c.unsqueeze(-1) * xy).sum(dim=1)
    return torch.where(denom > 1e-3, num / denom.clamp(min=1e-3), torch.zeros_like(num))


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), device=x.device, dtype=x.dtype) < keep
        return x * mask / keep


class SwiGLU(nn.Module):
    def __init__(self, d, mult=2.5, drop=0.0):
        super().__init__()
        h = int(round(d * mult / 8) * 8)
        self.w12 = nn.Linear(d, 2 * h)
        self.w3 = nn.Linear(h, d)
        self.drop = nn.Dropout(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class RelValueCrossBlock(nn.Module):
    def __init__(self, d, heads, c_rel, drop=0.0, drop_path=0.0):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.scale = self.dh ** -0.5
        self.n1 = nn.LayerNorm(d)
        self.nm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.bias_mlp = nn.Sequential(nn.Linear(c_rel, 48), nn.SiLU(), nn.Linear(48, heads))
        self.rel_v_proj = nn.Sequential(nn.Linear(heads * c_rel, d), nn.SiLU(), nn.Linear(d, d))
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = SwiGLU(d, drop=drop)
        self.dp = DropPath(drop_path)

    def forward(self, x, mem, rel_geom, kmask):
        B, Q, D = x.shape
        K = mem.shape[1]
        xn = self.n1(x)
        mn = self.nm(mem)
        rg = rel_geom.to(xn.dtype)

        q = self.q(xn).view(B, Q, self.h, self.dh).transpose(1, 2)
        k, v = self.kv(mn).view(B, K, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)

        b_logit = self.bias_mlp(rg).permute(0, 3, 1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + b_logit
        scores = scores.masked_fill(~kmask[:, None, None, :], -1e4)
        attn = F.softmax(scores.float(), dim=-1).to(xn.dtype)

        y_sem = torch.matmul(attn, v).transpose(1, 2).reshape(B, Q, D)
        y_rel = torch.einsum("bhqk,bqkc->bqhc", attn, rg).reshape(B, Q, -1)
        x = x + self.dp(self.o(y_sem) + self.rel_v_proj(y_rel))
        x = x + self.dp(self.ff(self.n2(x)))
        return x


def unit_heading(cs):
    cs_f = cs.float()
    n = cs_f.norm(dim=-1, keepdim=True)
    default = torch.zeros_like(cs_f)
    default[..., 0] = 1.0
    return torch.where(n > 0.25, cs_f / n.clamp(min=1e-6), default)


def se2_rel_features(p_q, h_q, p_k, h_k):
    dp = p_k[:, None, :, :].float() - p_q[:, :, None, :].float()
    cq, sq = h_q[..., 0:1].float().unsqueeze(2), h_q[..., 1:2].float().unsqueeze(2)
    dx_loc = dp[..., 0:1] * cq + dp[..., 1:2] * sq
    dy_loc = -dp[..., 0:1] * sq + dp[..., 1:2] * cq
    dist = (dp.pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
    ck, sk = h_k[..., 0:1].float().unsqueeze(1), h_k[..., 1:2].float().unsqueeze(1)
    cos_dth = cq * ck + sq * sk
    sin_dth = cq * sk - sq * ck
    return torch.cat([dx_loc / 15.0, dy_loc / 15.0, dist / 15.0, torch.log1p(dist) / 3.0, cos_dth, sin_dth], dim=-1)


def extract_static_map_landmarks6(ME, MEF, MEM, LX, LM, h0):
    B = h0.shape[0]
    dev = h0.device
    if ME is None or ME.shape[1] == 0:
        return torch.zeros((B, 6), device=dev, dtype=torch.float32)
    pts = ME[..., :2].float()
    n0 = torch.stack([-h0[:, 1], h0[:, 0]], dim=-1)
    lon = pts[..., 0] * h0[:, None, None, 0] + pts[..., 1] * h0[:, None, None, 1]
    lat = pts[..., 0] * n0[:, None, None, 0] + pts[..., 1] * n0[:, None, None, 1]
    ok = MEM[:, :, None].expand_as(lon)
    is_stop = ok & (MEF[:, :, 4:5] > 0.5) & (lon > -3.0) & (lon < 26.0) & (lat.abs() < 4.5)
    d_stop = torch.where(is_stop, (lon + 3.0), torch.full_like(lon, 1e4)).amin(dim=(1, 2))
    stop_prox = torch.where(d_stop < 1e3, torch.exp(-((d_stop - 3.0).clamp(min=0.0)) / 9.0), torch.zeros_like(d_stop))

    is_ped = ok & (MEF[:, :, 3:4] > 0.5) & (lon > -3.0) & (lon < 26.0) & (lat.abs() < 5.0)
    d_ped = torch.where(is_ped, (lon + 3.0), torch.full_like(lon, 1e4)).amin(dim=(1, 2))
    ped_prox = torch.where(d_ped < 1e3, torch.exp(-((d_ped - 3.0).clamp(min=0.0)) / 9.0), torch.zeros_like(d_ped))

    is_bnd = ok & (MEF[:, :, 2:3] > 0.5) & (lon > -4.0) & (lon < 12.0)
    d_left = torch.where(is_bnd & (lat > 0.0), lat, torch.full_like(lat, 12.0)).amin(dim=(1, 2)).clamp(0.0, 12.0) / 6.0
    d_right = torch.where(is_bnd & (lat < 0.0), -lat, torch.full_like(lat, 12.0)).amin(dim=(1, 2)).clamp(0.0, 12.0) / 6.0
    curb_min = torch.minimum(d_left, d_right)
    curb_max = torch.maximum(d_left, d_right)

    is_div = ok & ((MEF[:, :, 0:1] > 0.5) | (MEF[:, :, 1:2] > 0.5)) & (lon > -4.0) & (lon < 12.0)
    d_div = torch.where(is_div, lat.abs(), torch.full_like(lat, 10.0)).amin(dim=(1, 2))
    div_prox = torch.exp(-d_div / 2.5)

    if LX is not None:
        w_ok = LM & (LX[..., 1] > 0.5)
        ego_w = torch.where(w_ok[:, 0], LX[:, 0, 0].float(), torch.full((B,), 0.95, device=dev)).clamp(0.0, 3.0)
    else:
        ego_w = torch.full((B,), 0.95, device=dev)
    return torch.stack([stop_prox, ped_prox, curb_min, curb_max, ego_w, div_prox], dim=-1)


class HybridLaneEncoder(nn.Module):
    def __init__(self, n_flags, d):
        super().__init__()
        self.pt_mlp = nn.Sequential(nn.Linear(8, d // 2), nn.SiLU(), nn.Linear(d // 2, d // 2))
        self.out = nn.Sequential(nn.Linear(d + n_flags + 14, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def forward(self, Ln, LF):
        p_start = Ln[:, :, 0, :2].float()
        p_mid = Ln[:, :, 4, :2].float()
        p_end = Ln[:, :, 9, :2].float()
        h_mid = unit_heading(Ln[:, :, 4, 2:4])
        c, s = h_mid[..., 0:1].unsqueeze(2), h_mid[..., 1:2].unsqueeze(2)

        dp = Ln[..., :2].float() - p_mid.unsqueeze(2)
        lx = dp[..., 0:1] * c + dp[..., 1:2] * s
        ly = -dp[..., 0:1] * s + dp[..., 1:2] * c
        tx, ty = Ln[..., 2:3].float(), Ln[..., 3:4].float()
        ltx = tx * c + ty * s
        lty = -tx * s + ty * c
        pts = torch.cat([
            lx / 10.0, ly / 4.0, ltx, lty,
            Ln[..., 0:1].float() / 25.0, Ln[..., 1:2].float() / 25.0, tx, ty,
        ], dim=-1)

        dt = self.out[0].weight.dtype
        h = self.pt_mlp(pts.to(dt))
        h_pool = torch.cat([h.max(dim=2).values, h.mean(dim=2)], dim=-1)

        scene_geom = torch.cat([
            p_start / 20.0, p_mid / 20.0, p_end / 20.0,
            Ln[:, :, 0, 2:4].float(), h_mid, Ln[:, :, 9, 2:4].float(),
            p_mid.norm(dim=-1, keepdim=True) / 25.0,
            (p_end - p_start).norm(dim=-1, keepdim=True) / 20.0,
        ], dim=-1).to(dt)
        return self.out(torch.cat([h_pool, LF.to(dt), scene_geom], dim=-1)), p_mid, h_mid


class HybridAgentEncoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(HIST * 11 + 2 + 3 + 2 + N_ACLS + 2, 2 * d),
            nn.SiLU(),
            nn.Linear(2 * d, d),
        )

    def forward(self, H5, AS, state, v_ag_vec, noise_lvl):
        B, A, T, _ = H5.shape
        p0 = H5[:, :, -1, :2].float()
        h0 = unit_heading(H5[:, :, -1, 3:5])
        v = (H5[..., 2] > 0.5).float()

        xy = H5[..., :2].float()
        c, s = H5[..., 3].float(), H5[..., 4].float()
        vk = v[:, :, 1:] * v[:, :, :-1]
        vel = ((xy[:, :, 1:, :] - xy[:, :, :-1, :]) / DT) * vk.unsqueeze(-1)
        vel = torch.cat([vel[:, :, :1, :], vel], dim=2)

        yaw = torch.atan2(s, c)
        dy = yaw[:, :, 1:] - yaw[:, :, :-1]
        yr = (torch.atan2(torch.sin(dy), torch.cos(dy)) / DT) * vk
        yr = torch.cat([yr[:, :, :1], yr], dim=2)
        vv = torch.cat([vk[:, :, :1], vk], dim=2)
        dp_self = (xy - p0.unsqueeze(2)) * v.unsqueeze(-1)

        seq = torch.cat([
            xy / 20.0, dp_self / 10.0, v.unsqueeze(-1),
            c.unsqueeze(-1), s.unsqueeze(-1), vel / 8.0,
            yr.unsqueeze(-1), vv.unsqueeze(-1),
        ], dim=-1)

        dt = self.proj[0].weight.dtype
        is_t = torch.zeros((B, A, 1), device=H5.device, dtype=dt)
        is_t[:, 0, 0] = 1.0
        cl = F.one_hot(AS[..., 2].clamp(min=0).long(), N_ACLS).to(dt) * (AS[..., 2:3] >= 0).to(dt)
        st = state[:, None, :].to(dt).expand(B, A, 3) * is_t
        nl = noise_lvl[:, None, None].to(dt).expand(B, A, 1)

        inp = torch.cat([seq.flatten(2).to(dt), (v_ag_vec / 10.0).to(dt), st, (AS[..., :2] / 5.0).to(dt), cl, is_t, nl], dim=-1)
        return self.proj(inp), p0, h0


def mirror_batch(b, fl):
    sg = 1.0 - 2.0 * fl.float()
    out = dict(b)
    H5 = b["H5"].clone()
    H5[..., 1] *= sg[:, None, None]
    H5[..., 4] *= sg[:, None, None]
    out["H5"] = H5

    S = b["state"].clone()
    S[:, 2] *= sg
    out["state"] = S

    L = b["L"].clone()
    L[..., 1] *= sg[:, None, None]
    L[..., 3] *= sg[:, None, None]
    out["L"] = L
    if "ME" in b and b["ME"] is not None:
        ME = b["ME"].clone()
        ME[..., 1] *= sg[:, None, None]
        ME[..., 3] *= sg[:, None, None]
        out["ME"] = ME

    O = b["O"].clone()
    O[..., 1] *= sg[:, None]
    O[..., 3] *= sg[:, None]
    out["O"] = O

    LE = b["LE"].clone()
    fm = fl[:, None]
    l6, l7 = LE[..., 6].clone(), LE[..., 7].clone()
    LE[..., 6] = torch.where(fm, l7, l6)
    LE[..., 7] = torch.where(fm, l6, l7)
    out["LE"] = LE

    if "Y" in b:
        Y = b["Y"].clone()
        Y[..., 1] *= sg[:, None]
        out["Y"] = Y
    if "YN" in b and b["YN"] is not None:
        YN = b["YN"].clone()
        YN[..., 1] *= sg[:, None, None]
        out["YN"] = YN
    if "off_true" in b and b["off_true"] is not None:
        ot = b["off_true"].clone()
        ot[:, 1] *= sg
        out["off_true"] = ot
    return out


def rotate_batch(b, phi):
    c, s = torch.cos(phi), torch.sin(phi)
    out = dict(b)

    def R(v, sh):
        c_, s_ = c.view(*sh), s.view(*sh)
        return torch.stack([c_ * v[..., 0] - s_ * v[..., 1], s_ * v[..., 0] + c_ * v[..., 1]], dim=-1)

    H = b["H5"].clone()
    H[..., :2] = R(H[..., :2], (-1, 1, 1))
    H[..., 3:5] = R(H[..., 3:5], (-1, 1, 1))
    out["H5"] = H

    O = b["O"].clone()
    O[..., :2] = R(O[..., :2], (-1, 1))
    O[..., 2:4] = R(O[..., 2:4], (-1, 1))
    out["O"] = O

    L = b["L"].clone()
    L[..., :2] = R(L[..., :2], (-1, 1, 1))
    L[..., 2:4] = R(L[..., 2:4], (-1, 1, 1))
    out["L"] = L
    if "ME" in b and b["ME"] is not None:
        ME = b["ME"].clone()
        ME[..., :2] = R(ME[..., :2], (-1, 1, 1))
        ME[..., 2:4] = R(ME[..., 2:4], (-1, 1, 1))
        out["ME"] = ME

    if "Y" in b:
        out["Y"] = R(b["Y"], (-1, 1))
    if "YN" in b and b["YN"] is not None:
        out["YN"] = R(b["YN"], (-1, 1, 1))
    if "off_true" in b and b["off_true"] is not None:
        out["off_true"] = R(b["off_true"], (-1,))
    return out


def slice_batch(d, idx):
    b = {k: d[k][idx] for k in d if isinstance(d[k], torch.Tensor)}
    kmax = max(int(b["LM"].sum(1).max().item()), 1)
    for k in ("L", "LF", "LM", "LE", "LX"):
        if k in b:
            b[k] = b[k][:, :kmax]
    if "MEM" in b:
        kme = min(48, max(int(b["MEM"].sum(1).max().item()), 1))
        for k in ("ME", "MEF", "MEM"):
            b[k] = b[k][:, :kme]
    return b


def context_dropout_batch(b, p_drop, gen):
    if p_drop <= 0.0:
        return b
    out = dict(b)
    dev = b["H5"].device
    B = b["H5"].shape[0]
    L_mid = b["L"][:, :, 4, :2].float().norm(dim=-1)
    far_l = (L_mid > 16.0) & b["LM"]
    keep_l = ~(far_l & (torch.rand(far_l.shape, device=dev, generator=gen) < p_drop))
    LM_new = b["LM"] & keep_l
    none_left = b["LM"].any(1) & (~LM_new.any(1))
    LM_new = torch.where(none_left.unsqueeze(1), b["LM"], LM_new)
    out["LM"] = LM_new
    H5 = b["H5"].clone()
    d_nb = H5[:, 1:, -1, :2].float().norm(dim=-1)
    drop_nb = (d_nb > 18.0) & (torch.rand(d_nb.shape, device=dev, generator=gen) < p_drop)
    H5[:, 1:, :, :] = H5[:, 1:, :, :] * (~drop_nb[:, :, None, None]).to(H5.dtype)
    out["H5"] = H5
    return out


def recenter_batch(b, p, gen, max_dist=30.0, cover_m=3.0, min_disp=2.0):
    if "YN" not in b or b.get("YM") is None or p <= 0:
        return b
    H5, AS, YN, YM = b["H5"], b["AS"], b["YN"].float(), b["YM"].bool()
    B, A = H5.shape[:2]
    dev = H5.device
    full_h = (H5[:, 1:, :, 2] > 0.5).all(-1)
    full_f = YM[:, 1:].all(-1)
    veh = (AS[:, 1:, 2] == 0) | (AS[:, 1:, 2] == 1)
    p_last = H5[:, 1:, -1, :2].float()
    fut_end = YN[:, 1:, -1, :]
    moving = (fut_end - p_last).norm(dim=-1) >= min_disp
    near = p_last.norm(dim=-1) < max_dist
    Lp = b["L"][..., :2].float().reshape(B, -1, 2)
    Lv = b["LM"][:, :, None].expand(B, b["LM"].shape[1], b["L"].shape[2]).reshape(B, -1)
    dmin = torch.cdist(fut_end, Lp).masked_fill(~Lv[:, None, :], 1e9).min(-1).values
    elig = full_h & full_f & veh & moving & near & (dmin < cover_m)
    has = elig.any(1)
    use = has & (torch.rand(B, device=dev, generator=gen) < p)
    if not bool(use.any()):
        return b
    j = (torch.rand((B, A - 1), device=dev, generator=gen) * elig.float()).argmax(1) + 1
    ar = torch.arange(B, device=dev)
    o = H5[ar, j, -1, :2].float()
    hd = unit_heading(H5[ar, j, -1, 3:5])
    c, s = hd[:, 0], hd[:, 1]
    um = use.float()
    o = o * um[:, None]
    c = torch.where(use, c, torch.ones_like(c))
    s = torch.where(use, s, torch.zeros_like(s))

    def Tp(xy, sh):
        cc, ss = c.view(sh), s.view(sh)
        d0, d1 = xy[..., 0] - o[:, 0].view(sh), xy[..., 1] - o[:, 1].view(sh)
        return torch.stack([cc * d0 + ss * d1, -ss * d0 + cc * d1], -1)

    def Tv(v, sh):
        cc, ss = c.view(sh), s.view(sh)
        return torch.stack([cc * v[..., 0] + ss * v[..., 1], -ss * v[..., 0] + cc * v[..., 1]], -1)

    out = dict(b)
    H = H5.clone()
    hv = (H[..., 2:3] > 0.5).float()
    H[..., :2] = Tp(H[..., :2].float(), (-1, 1, 1)) * hv
    H[..., 3:5] = Tv(H[..., 3:5].float(), (-1, 1, 1))
    O = b["O"].clone()
    om = b["OM"][..., None].float()
    O[..., :2] = Tp(O[..., :2].float(), (-1, 1)) * om
    O[..., 2:4] = Tv(O[..., 2:4].float(), (-1, 1)) * om
    L = b["L"].clone()
    lm = b["LM"][..., None, None].float()
    L[..., :2] = Tp(L[..., :2].float(), (-1, 1, 1)) * lm
    L[..., 2:4] = Tv(L[..., 2:4].float(), (-1, 1, 1)) * lm
    if "ME" in b and b["ME"] is not None:
        ME = b["ME"].clone()
        mem_f = b["MEM"][..., None, None].float()
        ME[..., :2] = Tp(ME[..., :2].float(), (-1, 1, 1)) * mem_f
        ME[..., 2:4] = Tv(ME[..., 2:4].float(), (-1, 1, 1)) * mem_f
        out["ME"] = ME
    Yo = Tp(b["Y"].float(), (-1, 1))
    YNt = Tp(YN, (-1, 1, 1)) * YM[..., None].float()
    Ynew = YNt[ar, j]
    idx = torch.arange(A, device=dev)[None].expand(B, A).clone()
    idx[ar, j] = torch.where(use, torch.zeros_like(j), j)
    idx[:, 0] = torch.where(use, j, torch.zeros_like(j))
    H = H.gather(1, idx[:, :, None, None].expand_as(H))
    AS2 = b["AS"].gather(1, idx[:, :, None].expand_as(b["AS"]))
    YN2 = YNt.gather(1, idx[:, :, None, None].expand_as(YNt))
    YM2 = YM.gather(1, idx[:, :, None].expand_as(YM))
    YN2[ar, j] = torch.where(use[:, None, None], Yo, YN2[ar, j])
    YM2[ar, j] = torch.where(use[:, None], torch.ones_like(YM2[ar, j]), YM2[ar, j])
    out.update(H5=H, AS=AS2, O=O, L=L, YN=YN2, YM=YM2,
               Y=torch.where(use[:, None, None], Ynew, b["Y"].float()),
               state=torch.where(use[:, None], compute_state_gpu(H), b["state"]))
    return out


def inject_noise_gpu(b, p_noise, sig_max, gen, sig_dist="focus", p_crop_hist=0.0):
    B = b["H5"].shape[0]
    dev = b["H5"].device
    v0_clean = b["state"][:, 0].clone()
    use = torch.rand(B, device=dev, generator=gen) < p_noise
    if not bool(use.any()):
        out = dict(b)
        out["off_true"] = torch.zeros((B, 2), device=dev, dtype=torch.float32)
        out["v0_clean"] = v0_clean
        out["is_noisy"] = use
        out["O_clean_shifted"] = b["O"][..., :2].clone()
        return out

    sig = 0.05 + (sig_max - 0.05) * torch.rand(B, device=dev, generator=gen)
    if sig_dist == "focus":
        lvl = torch.where(torch.rand(B, device=dev, generator=gen) < 0.35, 0.3, 0.6)
        foc = lvl * (0.9 + 0.2 * torch.rand(B, device=dev, generator=gen))
        sig = torch.where(torch.rand(B, device=dev, generator=gen) < 0.85, foc, sig)
    elif sig_dist == "rho6_sharp":
        lvl = torch.where(torch.rand(B, device=dev, generator=gen) < 0.20, 0.35, 0.60)
        foc = lvl * (0.88 + 0.24 * torch.rand(B, device=dev, generator=gen))
        sig = torch.where(torch.rand(B, device=dev, generator=gen) < 0.90, foc, sig)
    sig = sig * use.float()

    H = b["H5"].clone()
    v = H[..., 2] > 0.5
    eps_H = torch.randn(H[..., :2].shape, device=dev, generator=gen) * sig[:, None, None, None]
    H[..., :2] = torch.where(v[..., None], H[..., :2] + eps_H, torch.zeros_like(H[..., :2]))
    off = H[:, 0, -1, :2].clone()
    H[..., :2] = torch.where(v[..., None], H[..., :2] - off[:, None, None, :], torch.zeros_like(H[..., :2]))
    if p_crop_hist > 0.0:
        nf0 = (H[:, 0, :, 2] > 0.5).sum(-1)
        do_crop = use & (nf0 == 5) & (torch.rand(B, device=dev, generator=gen) < p_crop_hist)
        if bool(do_crop.any()):
            k_cut = torch.randint(1, 4, (B,), device=dev, generator=gen)
            t_idx = torch.arange(HIST, device=dev).view(1, HIST)
            drop_m = do_crop[:, None] & (t_idx < k_cut[:, None])
            H[:, 0, :, :] = torch.where(drop_m[:, :, None], torch.zeros_like(H[:, 0, :, :]), H[:, 0, :, :])
    st_new = compute_state_gpu(H)
    st = torch.where(use[:, None], st_new, b["state"])

    O_clean_sh = torch.where(b["OM"][..., None], b["O"][..., :2].float() - off[:, None, :], torch.zeros_like(b["O"][..., :2].float()))
    O = b["O"].clone()
    eps_O = torch.randn(O[..., :2].shape, device=dev, generator=gen) * sig[:, None, None]
    O_xy = O[..., :2] + eps_O - off[:, None, :]
    O[..., :2] = torch.where(b["OM"][..., None], O_xy, torch.zeros_like(O_xy))

    L = b["L"].clone()
    L[..., :2] = L[..., :2] - off[:, None, None, :]
    out = dict(b, H5=H, state=st, O=O, L=L)
    if "ME" in b and b["ME"] is not None:
        ME = b["ME"].clone()
        ME[..., :2] = torch.where(b["MEM"][..., None, None], ME[..., :2] - off[:, None, None, :], torch.zeros_like(ME[..., :2]))
        out["ME"] = ME
    if "Y" in b:
        out["Y"] = b["Y"] - off[:, None, :]
    if "YN" in b and b["YN"] is not None:
        out["YN"] = b["YN"] - off[:, None, None, :]
    out["off_true"] = off
    out["v0_clean"] = v0_clean
    out["is_noisy"] = use
    out["O_clean_shifted"] = O_clean_sh
    return out


def build_noisy_split(ddv_np, dv_gpu, mask_np, rho=6, seed=0):
    ri = np.where(mask_np)[0]
    rng = np.random.RandomState(seed)
    H = ddv_np["H5"][ri].copy()
    v = H[..., 2] > 0
    H[..., :2] += (rng.normal(0.0, 0.1 * rho, H[..., :2].shape) * v[..., None]).astype(np.float32)
    off = H[:, 0, -1, :2].copy()
    H[..., :2] = np.where(v[..., None], H[..., :2] - off[:, None, None, :], 0.0)

    O = ddv_np["O"][ri].copy()
    O[..., :2] += rng.normal(0.0, 0.1 * rho, O[..., :2].shape).astype(np.float32)
    O[..., :2] -= off[:, None, :]
    O = np.where(ddv_np["OM"][ri][..., None], O, 0.0).astype(np.float32)

    dev = dv_gpu["Y"].device
    rit = torch.as_tensor(ri, device=dev)
    Ht = torch.as_tensor(H, device=dev)
    St = compute_state_gpu(Ht)
    Ot = torch.as_tensor(off, device=dev)

    d = {k: dv_gpu[k][rit] for k in MK + ("Y",)}
    d["H5"] = Ht
    d["state"] = St
    d["O"] = torch.as_tensor(O, device=dev)
    d["L"] = d["L"].clone()
    d["L"][..., :2] -= Ot[:, None, None, :]
    if "ME" in d:
        d["ME"] = d["ME"].clone()
        d["ME"][..., :2] = torch.where(d["MEM"][..., None, None], d["ME"][..., :2] - Ot[:, None, None, :], torch.zeros_like(d["ME"][..., :2]))
    d["Ytrue"] = d["Y"]
    return d, Ot
