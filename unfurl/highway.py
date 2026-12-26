"""Highway predictor: corridor encoder, jerk proposal rollout and joint transport."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .highway_common import (C_SEAM, DT, DT10, HORIZON_REFERENCE, HZN, N_BINS88, N_EB72, N_SM80, NF, NH, NH10, SM_MIN,
                             RelValueCrossBlock, ResDilatedConv1d, SelfAttnBlock, causal_deglitch_10hz,
                             ordered_corridor_10hz, query_grid_1d, road_profile_10hz, robust_kinematics_10hz)


class SinusoidalFlowTime(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, tau):
        half = self.dim // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(100.0), half, device=tau.device, dtype=torch.float32))
        ang = tau.float().unsqueeze(-1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


def integrate_jerk_trapezoid(p0, v0, a0, jerk_seq, dt=DT):
    da = torch.cumsum(jerk_seq.float() * dt, dim=-2)
    a_seq = a0.float().unsqueeze(-2) + da
    a_prev = torch.cat([a0.float().unsqueeze(-2), a_seq[..., :-1, :]], dim=-2)
    dv = torch.cumsum(0.5 * (a_prev + a_seq) * dt, dim=-2)
    v_seq = v0.float().unsqueeze(-2) + dv
    v_prev = torch.cat([v0.float().unsqueeze(-2), v_seq[..., :-1, :]], dim=-2)
    dp = torch.cumsum(0.5 * (v_prev + v_seq) * dt, dim=-2)
    y_seq = p0.float().unsqueeze(-2) + dp
    return y_seq, v_seq, a_seq


class CorridorHistoryEncoder(nn.Module):
    KEY_IDX = (0, 10, 18, 22, 25, 27, 29, 30)

    def __init__(self, D, heads=4, drop=0.07, drop_path=0.12):
        super().__init__()
        self.D_st = D // 2
        self.in_proj = nn.Sequential(nn.Linear(16, self.D_st), nn.SiLU(), nn.Linear(self.D_st, self.D_st))
        self.t_pos31 = nn.Parameter(torch.randn(1, NH10, 1, self.D_st) * 0.03)
        self.slot_emb = nn.Embedding(17, self.D_st)
        self.tconv = nn.Sequential(
            ResDilatedConv1d(self.D_st, dilation=1, drop=drop),
            ResDilatedConv1d(self.D_st, dilation=2, drop=drop),
            ResDilatedConv1d(self.D_st, dilation=4, drop=drop),
            ResDilatedConv1d(self.D_st, dilation=8, drop=drop),
        )
        self.s_blk1 = RelValueCrossBlock(self.D_st, heads, c_rel=8, drop=drop, drop_path=drop_path * 0.6)
        self.t_blk1 = SelfAttnBlock(self.D_st, heads, drop=drop, drop_path=drop_path * 0.6)
        self.s_blk2 = RelValueCrossBlock(self.D_st, heads, c_rel=8, drop=drop, drop_path=drop_path)
        self.t_blk2 = SelfAttnBlock(self.D_st, heads, drop=drop, drop_path=drop_path)
        self.out_proj = nn.Sequential(nn.Linear(3 * self.D_st, D), nn.SiLU(), nn.Linear(D, D))

    def forward(self, H10_raw, H10_sm, v10, dlane_seq, vlen, v_inst, a_inst, plat12_info):
        B, T10, A, _ = H10_sm.shape
        dev = H10_sm.device
        dt = self.in_proj[0].weight.dtype
        idx16, ok16 = plat12_info
        ag17 = torch.cat([torch.zeros((B, 1), device=dev, dtype=torch.long), idx16 + 1], dim=1)
        ok17 = torch.cat([torch.ones((B, 1), device=dev, dtype=torch.bool), ok16], dim=1)

        p_raw = H10_raw.gather(2, ag17[:, None, :, None].expand(B, T10, 17, 2)).float()
        p_sm = H10_sm.gather(2, ag17[:, None, :, None].expand(B, T10, 17, 2)).float()
        ok31 = v10.gather(2, ag17[:, None, :].expand(B, T10, 17)) & ok17[:, None, :]

        v_raw = torch.cat([(p_raw[:, 1:2] - p_raw[:, :1]) / DT10, (p_raw[:, 1:] - p_raw[:, :-1]) / DT10], dim=1)
        v_sm = torch.cat([(p_sm[:, 1:2] - p_sm[:, :1]) / DT10, (p_sm[:, 1:] - p_sm[:, :-1]) / DT10], dim=1)
        a_sm = torch.cat([(v_sm[:, 1:2] - v_sm[:, :1]) / DT10, (v_sm[:, 1:] - v_sm[:, :-1]) / DT10], dim=1)
        j_sm = torch.cat([(a_sm[:, 1:2] - a_sm[:, :1]) / DT10, (a_sm[:, 1:] - a_sm[:, :-1]) / DT10], dim=1)

        v17_0 = v_inst.gather(1, ag17[:, :, None].expand(B, 17, 2)).float()
        v_ego0 = v17_0[:, 0:1, :]
        len17 = vlen.gather(1, ag17[:, :, None].expand(B, 17, 1)).float()
        idx5 = (torch.arange(T10, device=dev) // 2).clamp(0, NH - 1)
        dl17 = dlane_seq[:, idx5].gather(2, ag17[:, None, :].expand(B, T10, 17)).float()
        t10_grid = (torch.arange(-T10 + 1, 1, device=dev, dtype=torch.float32) * DT10).view(1, T10, 1, 1)

        okf = ok31.unsqueeze(-1).float()
        p_gal = (p_sm - p_sm[:, -1:, :, :] - v17_0[:, None, :, :] * t10_grid) * okf
        v_gal = (v_sm - v_ego0[:, None, :, :]) * okf
        v_diff = (v_raw - v_sm).clamp(-6.0, 6.0) * okf
        a_g = a_sm.clamp(-10.0, 10.0) * okf
        j_g = j_sm.clamp(-15.0, 15.0) * okf
        p_res = (p_raw - p_sm).clamp(-3.0, 3.0) * okf

        feat16 = torch.cat([
            (p_gal / torch.tensor([2.5, 8.0], device=dev)).clamp(-4.5, 4.5),
            (v_gal / torch.tensor([3.0, 10.0], device=dev)).clamp(-4.5, 4.5),
            (v_diff / torch.tensor([2.5, 5.0], device=dev)).clamp(-3.5, 3.5),
            (a_g / 8.0).clamp(-3.5, 3.5),
            (j_g / 12.0).clamp(-3.5, 3.5),
            (p_res / 1.5).clamp(-3.0, 3.0),
            dl17.unsqueeze(-1) / 3.0,
            len17[:, None, :, :].expand(B, T10, 17, 1) / 15.0,
            okf,
            (t10_grid / 3.0).expand(B, T10, 17, 1),
        ], dim=-1)

        h = self.in_proj(feat16.to(dt)) + self.t_pos31.to(dt) + self.slot_emb.weight.view(1, 1, 17, self.D_st).to(dt)
        hc = h.permute(0, 2, 3, 1).reshape(B * 17, self.D_st, T10)
        hc = self.tconv(hc)
        h31 = hc.view(B, 17, self.D_st, T10).permute(0, 3, 1, 2)

        kidx = torch.tensor(self.KEY_IDX, device=dev, dtype=torch.long)
        K8 = len(self.KEY_IDX)
        hk = h31[:, kidx]
        pk = p_sm[:, kidx]
        vk = v_sm[:, kidx]
        okk = ok31[:, kidx]
        tk_norm = (t10_grid[:, kidx] / 3.0).view(1, K8, 1, 1, 1).expand(B, K8, 17, 17, 1)

        dp = pk[:, :, None, :, :] - pk[:, :, :, None, :]
        dv = vk[:, :, None, :, :] - vk[:, :, :, None, :]
        dx, ds = dp[..., 0:1], dp[..., 1:2]
        dvx, dvs = dv[..., 0:1], dv[..., 1:2]
        ll = torch.where(ds > 0.0, len17[:, None, None, :, :], len17[:, None, :, None, :])
        gap = (ds.abs() - ll).clamp(min=0.4)
        inv_ttc = (F.relu(-dvs * torch.sign(ds)) / gap).clamp(max=2.5)
        rel8 = torch.cat([
            (dx / 4.0).clamp(-4.5, 4.5),
            (ds / 45.0).clamp(-4.5, 4.5),
            ((gap * torch.sign(ds)) / 35.0).clamp(-4.5, 4.5),
            (dvx / 3.0).clamp(-4.0, 4.0),
            (dvs / 10.0).clamp(-4.0, 4.0),
            (dx.abs() < 1.85).float(),
            inv_ttc,
            tk_norm,
        ], dim=-1).reshape(B * K8, 17, 17, 8).to(dt)
        smask = okk.reshape(B * K8, 17).clone()
        smask[:, 0] = True

        for s_blk, t_blk in ((self.s_blk1, self.t_blk1), (self.s_blk2, self.t_blk2)):
            hs = hk.reshape(B * K8, 17, self.D_st)
            hs = s_blk(hs, hs, rel8, smask)
            hk = hs.view(B, K8, 17, self.D_st)
            ht = hk.permute(0, 2, 1, 3).reshape(B * 17, K8, self.D_st)
            ht = t_blk(ht)
            hk = ht.view(B, 17, K8, self.D_st).permute(0, 2, 1, 3)

        w31 = ok31.unsqueeze(-1).to(dt)
        h_mean = (h31 * w31).sum(dim=1) / w31.sum(dim=1).clamp(min=1.0)
        tok17 = self.out_proj(torch.cat([hk[:, -1], hk[:, -3], h_mean], dim=-1)) * ok17.unsqueeze(-1).to(dt)
        return tok17, hk[:, :, 0], ag17, ok17


def terminal_kinematics(H10_clean, v10, v_inst, dlane0, vlen):
    B, T10, A, _ = H10_clean.shape
    dev = H10_clean.device
    p5 = H10_clean[:, -5:, :, :].float()
    ok5 = v10[:, -5:, :].all(dim=1)
    w_v5 = torch.tensor([0.3, -1.6, -0.4, 2.4, 1.3], device=dev)
    t5 = torch.tensor([-0.4, -0.3, -0.2, -0.1, 0.0], device=dev)
    X5 = torch.stack([torch.ones_like(t5), t5, 0.5 * t5 * t5], dim=-1)
    pinv5 = torch.linalg.pinv(X5)
    v_sg5 = torch.einsum("k,bkad->bad", pinv5[1], p5)
    a_sg5 = torch.einsum("k,bkad->bad", pinv5[2], p5)

    t9 = torch.arange(-8, 1, device=dev, dtype=torch.float32) * DT10
    X9 = torch.stack([torch.ones_like(t9), t9, 0.5 * t9 * t9], dim=-1)
    pinv9 = torch.linalg.pinv(X9)
    p9 = H10_clean[:, -9:, :, :].float()
    ok9 = v10[:, -9:, :].all(dim=1)
    v_sg9 = torch.einsum("k,bkad->bad", pinv9[1], p9)
    a_sg9 = torch.einsum("k,bkad->bad", pinv9[2], p9)

    v_01 = (H10_clean[:, -1] - H10_clean[:, -2]) / DT10
    v_02 = (H10_clean[:, -1] - H10_clean[:, -3]) / (2.0 * DT10)
    ok1 = v10[:, -1] & v10[:, -2]
    ok2 = v10[:, -1] & v10[:, -3]

    dv_sg5 = torch.where(ok5.unsqueeze(-1), v_sg5 - v_inst, torch.zeros_like(v_inst))
    dv_sg9 = torch.where(ok9.unsqueeze(-1), v_sg9 - v_inst, torch.zeros_like(v_inst))
    dv_01 = torch.where(ok1.unsqueeze(-1), v_01 - v_inst, torch.zeros_like(v_inst))
    dv_02 = torch.where(ok2.unsqueeze(-1), v_02 - v_inst, torch.zeros_like(v_inst))
    a5_u = torch.where(ok5.unsqueeze(-1), a_sg5, torch.zeros_like(v_inst))
    a9_u = torch.where(ok9.unsqueeze(-1), a_sg9, torch.zeros_like(v_inst))

    p0_nb = H10_clean[:, -1, 1:, :].float()
    ok_nb = v10[:, -1, 1:]
    dl_nb = dlane0[:, 1:]
    v_nb = v_inst[:, 1:, :]
    dv_nb = v_nb - v_inst[:, 0:1, :]
    same_ahead = ok_nb & (dl_nb == 0) & (p0_nb[..., 0].abs() < 1.95) & (p0_nb[..., 1] > 0.0)
    gap_nb = (p0_nb[..., 1] - vlen[:, 1:, 0]).clamp(-2.0, 140.0)
    min_same_gap = torch.where(same_ahead, gap_nb, torch.full_like(gap_nb, 140.0)).min(dim=1).values
    has_same_lead = same_ahead.any(dim=1).float()
    inv_ttc_same = torch.where(same_ahead, F.relu(-dv_nb[..., 1]) / gap_nb.clamp(min=0.8), torch.zeros_like(gap_nb)).max(dim=1).values.clamp(max=2.5)
    adj_ahead = ok_nb & (dl_nb.abs() == 1) & (p0_nb[..., 1] > -2.0) & (p0_nb[..., 1] < 35.0)
    encroach_v = F.relu(-torch.sign(p0_nb[..., 0]) * v_nb[..., 0])
    max_encroach = torch.where(adj_ahead, encroach_v, torch.zeros_like(encroach_v)).max(dim=1).values.clamp(max=3.0)

    ego_crisp14 = torch.cat([
        (dv_sg5[:, 0] / torch.tensor([2.5, 5.0], device=dev)).clamp(-3.5, 3.5),
        (dv_sg9[:, 0] / torch.tensor([2.5, 5.0], device=dev)).clamp(-3.5, 3.5),
        (dv_01[:, 0] / torch.tensor([2.5, 5.0], device=dev)).clamp(-3.5, 3.5),
        (dv_02[:, 0] / torch.tensor([2.5, 5.0], device=dev)).clamp(-3.5, 3.5),
        (a5_u[:, 0] / 6.0).clamp(-3.5, 3.5),
        (a9_u[:, 0] / 6.0).clamp(-3.5, 3.5),
        (min_same_gap[:, None] / 40.0).clamp(0.0, 3.5),
        has_same_lead[:, None],
    ], dim=-1)

    corridor4 = torch.stack([
        has_same_lead,
        (min_same_gap / 40.0).clamp(0.0, 3.5),
        inv_ttc_same,
        max_encroach / 2.0,
    ], dim=-1)

    ag_crisp4 = torch.stack([
        (dv_sg5[..., 1] / 5.0).clamp(-3.5, 3.5),
        (dv_sg9[..., 1] / 5.0).clamp(-3.5, 3.5),
        (a5_u[..., 1] / 6.0).clamp(-3.5, 3.5),
        (a9_u[..., 1] / 6.0).clamp(-3.5, 3.5),
    ], dim=-1)
    return ego_crisp14, corridor4, ag_crisp4


class TrafficFieldEncoder(nn.Module):
    def __init__(self, D, c_fut=16, drop=0.06):
        super().__init__()
        self.c_fut = c_fut
        self.conv2d = nn.Sequential(
            nn.Conv2d(10, 48, kernel_size=(3, 5), padding=(1, 2)), nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=(3, 5), padding=(1, 2)), nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=(7, 3), padding=(0, 1)), nn.SiLU(),
        )
        self.s_conv = nn.Sequential(
            ResDilatedConv1d(64, dilation=1, drop=drop),
            ResDilatedConv1d(64, dilation=2, drop=drop),
            ResDilatedConv1d(64, dilation=4, drop=drop),
        )
        self.fut_proj = nn.Conv1d(64, NF * c_fut, kernel_size=1)
        self.glob_proj = nn.Sequential(nn.Linear(128, D), nn.SiLU(), nn.Linear(D, D))

    def forward(self, macro_feat, v0_ego_lon, lat_flip=False):
        mf = macro_feat.float()
        if lat_flip:
            mf = torch.cat([mf[..., 6:9], mf[..., 3:6], mf[..., 0:3], mf[..., 9:10]], dim=-1)
        mf_gal = mf.clone()
        v_ref = v0_ego_lon.view(-1, 1, 1)
        for c_v, c_occ in ((0, 2), (3, 5), (6, 8)):
            occ_m = (mf[..., c_occ] > 0.02).float()
            mf_gal[..., c_v] = (((mf[..., c_v] * 20.0 - v_ref) / 10.0).clamp(-3.0, 3.0)) * occ_m
        dt = self.conv2d[0].weight.dtype
        x = mf_gal.permute(0, 3, 1, 2).to(dt)
        h = self.conv2d(x).squeeze(2)
        h = self.s_conv(h)
        f_fut72 = self.fut_proj(h).view(mf.shape[0], NF, self.c_fut, N_EB72).permute(0, 1, 3, 2)
        h_near = h[:, :, 4:36]
        e_glob = self.glob_proj(torch.cat([h_near.mean(dim=-1), h_near.max(dim=-1).values], dim=-1))
        return f_fut72, e_glob


class CorridorVelocityField(nn.Module):
    def __init__(self, D, heads=4, c_fut=16, n_ego_heads=3, drop=0.07, drop_path=0.12):
        super().__init__()
        self.D_st = D // 2
        self.c_fut = c_fut
        self.n_ego_heads = n_ego_heads
        self.t_embed = SinusoidalFlowTime(self.D_st)
        self.node_proj = nn.Linear(D, self.D_st)
        self.step_pos = nn.Parameter(torch.randn(1, 1, NF, self.D_st) * 0.03)
        self.slot_emb = nn.Embedding(17, self.D_st)
        in_dim = 10 + C_SEAM + c_fut + 12
        self.in_mlp = nn.Sequential(nn.Linear(in_dim, self.D_st), nn.SiLU(), nn.Linear(self.D_st, self.D_st))
        self.adaln = nn.Linear(self.D_st, 3 * self.D_st)
        nn.init.zeros_(self.adaln.weight); nn.init.zeros_(self.adaln.bias)

        self.s_blk1 = RelValueCrossBlock(self.D_st, heads, c_rel=8, drop=drop, drop_path=drop_path * 0.7)
        self.t_conv1 = nn.Sequential(
            ResDilatedConv1d(self.D_st, dilation=1, drop=drop),
            ResDilatedConv1d(self.D_st, dilation=2, drop=drop),
            ResDilatedConv1d(self.D_st, dilation=4, drop=drop),
        )
        self.s_blk2 = RelValueCrossBlock(self.D_st, heads, c_rel=8, drop=drop, drop_path=drop_path)
        self.t_blk2 = SelfAttnBlock(self.D_st, heads, drop=drop, drop_path=drop_path)

        self.nbr_vel_head = nn.Sequential(nn.LayerNorm(self.D_st), nn.Linear(self.D_st, self.D_st), nn.SiLU(), nn.Linear(self.D_st, 2))
        nn.init.zeros_(self.nbr_vel_head[-1].weight); nn.init.zeros_(self.nbr_vel_head[-1].bias)

        self.ego_vel_heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(self.D_st), nn.Linear(self.D_st, self.D_st), nn.SiLU(), nn.Linear(self.D_st, 3))
            for _ in range(n_ego_heads)
        ])
        for hd in self.ego_vel_heads:
            nn.init.zeros_(hd[-1].weight); nn.init.zeros_(hd[-1].bias)

        self.short16_proj = nn.Sequential(
            nn.LayerNorm(self.D_st + 18),
            nn.Linear(self.D_st + 18, self.D_st), nn.SiLU(),
            SelfAttnBlock(self.D_st, heads, drop=drop, drop_path=drop_path * 0.5),
        )
        self.short16_vel = nn.Linear(self.D_st, 2)
        nn.init.zeros_(self.short16_vel.weight); nn.init.zeros_(self.short16_vel.bias)

    def forward(self, Y17_tau, tau, tok17_ctx, p17_0, v17_0, len17, ok17, seam80, f_fut72, prof88_gal, ego_crisp14, corridor4):
        B = Y17_tau.shape[0]
        dev = Y17_tau.device
        dt = self.node_proj.weight.dtype
        Yf = Y17_tau.float()

        tt = (torch.arange(1, NF + 1, device=dev, dtype=torch.float32) * DT).view(1, 1, NF, 1)
        t_norm = (tt / 5.0).expand(B, 17, NF, 1)
        t_rel_col = (tt / 5.0).view(1, NF, 1, 1, 1).expand(B, NF, 17, 17, 1)

        Y_prev = torch.cat([p17_0.unsqueeze(2), Yf[:, :, :-1, :]], dim=2)
        V17 = (Yf - Y_prev) / DT
        V_prev = torch.cat([v17_0.unsqueeze(2), V17[:, :, :-1, :]], dim=2)
        A17 = (V17 - V_prev) / DT
        y_gal = Yf - p17_0.unsqueeze(2) - v17_0.unsqueeze(2) * tt
        v_gal = V17 - v17_0.unsqueeze(2)
        v_ego_diff = V17 - v17_0[:, 0:1, None, :]

        s_flat = Yf[..., 1].reshape(B, 17 * NF)
        sm17 = query_grid_1d(seam80.float(), s_flat, SM_MIN, 1.0, N_SM80).view(B, 17, NF, C_SEAM)
        pr17 = query_grid_1d(prof88_gal.float(), s_flat, -16.0, 2.0, N_BINS88).view(B, 17, NF, 12)
        s_bt = Yf[..., 1].permute(0, 2, 1).reshape(B * NF, 17).clamp(-14.5, 162.0)
        ff_bt = query_grid_1d(f_fut72.float().reshape(B * NF, N_EB72, self.c_fut), s_bt, -15.0, 2.5, N_EB72)
        ff17 = ff_bt.view(B, NF, 17, self.c_fut).permute(0, 2, 1, 3)

        step_in = torch.cat([
            (y_gal / torch.tensor([3.0, 12.0], device=dev)).clamp(-4.5, 4.5),
            (v_gal / torch.tensor([3.0, 8.0], device=dev)).clamp(-4.5, 4.5),
            (v_ego_diff / torch.tensor([3.0, 10.0], device=dev)).clamp(-4.5, 4.5),
            (A17 / 8.0).clamp(-3.5, 3.5),
            len17.unsqueeze(2).expand(B, 17, NF, 1) / 15.0,
            t_norm,
            sm17,
            ff17,
            pr17,
        ], dim=-1).to(dt)

        t_emb = self.t_embed(tau)
        base_c = self.node_proj(tok17_ctx) + t_emb.unsqueeze(1) + self.slot_emb.weight.unsqueeze(0).to(dt)
        shift, scale, gate = self.adaln(base_c).chunk(3, dim=-1)
        h = self.in_mlp(step_in) + self.step_pos.to(dt) + base_c.unsqueeze(2)
        h = h * (1.0 + scale.unsqueeze(2)) + shift.unsqueeze(2)

        Y_t = Yf.permute(0, 2, 1, 3)
        V_t = V17.permute(0, 2, 1, 3)
        dp = Y_t[:, :, None, :, :] - Y_t[:, :, :, None, :]
        dv = V_t[:, :, None, :, :] - V_t[:, :, :, None, :]
        dx, ds = dp[..., 0:1], dp[..., 1:2]
        dvx, dvs = dv[..., 0:1], dv[..., 1:2]
        ll = torch.where(ds > 0.0, len17[:, None, None, :, :], len17[:, None, :, None, :])
        gap = (ds.abs() - ll).clamp(min=0.4)
        inv_ttc = (F.relu(-dvs * torch.sign(ds)) / gap).clamp(max=2.5)
        rel8 = torch.cat([
            (dx / 4.0).clamp(-4.5, 4.5), (ds / 45.0).clamp(-4.5, 4.5),
            ((gap * torch.sign(ds)) / 35.0).clamp(-4.5, 4.5),
            (dvx / 3.0).clamp(-4.0, 4.0), (dvs / 10.0).clamp(-4.0, 4.0),
            (dx.abs() < 1.85).float(), inv_ttc, t_rel_col,
        ], dim=-1).reshape(B * NF, 17, 17, 8).to(dt)
        smask = ok17.unsqueeze(1).expand(B, NF, 17).reshape(B * NF, 17).clone()
        smask[:, 0] = True

        hs = h.permute(0, 2, 1, 3).reshape(B * NF, 17, self.D_st)
        hs = self.s_blk1(hs, hs, rel8, smask)
        h = hs.view(B, NF, 17, self.D_st).permute(0, 2, 1, 3)
        ht = self.t_conv1(h.reshape(B * 17, NF, self.D_st).permute(0, 2, 1)).permute(0, 2, 1)
        h = ht.view(B, 17, NF, self.D_st)

        hs2 = h.permute(0, 2, 1, 3).reshape(B * NF, 17, self.D_st)
        hs2 = self.s_blk2(hs2, hs2, rel8, smask)
        h = hs2.view(B, NF, 17, self.D_st).permute(0, 2, 1, 3)
        ht2 = self.t_blk2(h.reshape(B * 17, NF, self.D_st))
        h = ht2.view(B, 17, NF, self.D_st) * (1.0 + torch.tanh(gate).unsqueeze(2))

        vel_nbr = self.nbr_vel_head(h[:, 1:]).float() * ok17[:, 1:, None, None].float()

        h_ego = h[:, 0]
        v_heads, lv_heads = [], []
        for hd in self.ego_vel_heads:
            o = hd(h_ego).float()
            v_heads.append(o[..., :2])
            lv_heads.append(o[..., 2:3].clamp(-3.5, 3.0))
        w_p = F.softmax(-0.65 * torch.stack(lv_heads, dim=0), dim=0)
        v_ego_ens = (w_p * torch.stack(v_heads, dim=0)).sum(dim=0)

        ctx18 = torch.cat([ego_crisp14, corridor4], dim=-1).unsqueeze(1).expand(B, 16, 18).to(dt)
        hs16 = self.short16_proj(torch.cat([h_ego[:, :16], ctx18], dim=-1))
        dv16 = self.short16_vel(hs16).float()
        taper = torch.ones((1, 16, 1), device=dev); taper[:, 14, :] = 0.70; taper[:, 15, :] = 0.35
        v_ego_fin = torch.cat([v_ego_ens[:, :16] + taper * dv16, v_ego_ens[:, 16:]], dim=1)

        vel = torch.cat([v_ego_fin.unsqueeze(1), vel_nbr], dim=1)
        return vel, v_heads, lv_heads


class HighwayUNFURL(nn.Module):
    def __init__(self, D=192, L_enc=3, M=8, heads=8, drop=0.07, drop_path=0.14,
                 flow_steps_train=2, flow_steps_eval=4, use_loc=0, seam_drop_p=0.0):
        super().__init__()
        self.D = D; self.M = M; self.use_loc = use_loc
        self.flow_steps_train = flow_steps_train
        self.flow_steps_eval = flow_steps_eval
        self.seam_drop_p = seam_drop_p

        self.st10_enc = CorridorHistoryEncoder(D, heads=max(heads // 2, 4), drop=drop, drop_path=drop_path)
        self.euler_enc = TrafficFieldEncoder(D, c_fut=16, drop=drop)

        self.vcls_emb = nn.Embedding(5, 8)
        self.ag_proj = nn.Sequential(nn.Linear(20 + 12 + 4 + 1 + 8 + 1, D), nn.SiLU(), nn.Linear(D, D))
        self.seam_enc = nn.Sequential(
            nn.Conv1d(C_SEAM, D // 2, 5, padding=2), nn.SiLU(),
            nn.Conv1d(D // 2, D, 5, stride=2, padding=2), nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.ego_boost_proj = nn.Sequential(nn.Linear(17 + 14 + 4 + 2 * D, D), nn.SiLU(), nn.Linear(D, D))
        if use_loc:
            self.loc_mlp = nn.Sequential(nn.Linear(19, D), nn.SiLU(), nn.Linear(D, D))

        self.scene_blks = nn.ModuleList([
            RelValueCrossBlock(D, heads, c_rel=10, drop=drop, drop_path=drop_path * (i + 1) / L_enc)
            for i in range(L_enc)
        ])

        self.ic17_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, 4))
        nn.init.zeros_(self.ic17_head[-1].weight); nn.init.zeros_(self.ic17_head[-1].bias)

        self.mode_q = nn.Parameter(torch.randn(1, M, D) * 0.04)
        self.mode_cross = RelValueCrossBlock(D, heads, c_rel=10, drop=drop, drop_path=drop_path * 0.7)
        self.mode_self = SelfAttnBlock(D, heads, drop=drop, drop_path=drop_path * 0.7)
        self.ego_mode_jerk = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, NF * 2))
        self.ego_mode_logit = nn.Sequential(nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, 1))
        self.nbr16_jerk = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, NF * 2))
        nn.init.normal_(self.ego_mode_jerk[-1].weight, std=1e-4); nn.init.zeros_(self.ego_mode_jerk[-1].bias)
        nn.init.normal_(self.nbr16_jerk[-1].weight, std=1e-4); nn.init.zeros_(self.nbr16_jerk[-1].bias)

        self.flow17 = CorridorVelocityField(D, heads=max(heads // 2, 4), c_fut=16, n_ego_heads=3, drop=drop, drop_path=drop_path)

    def _pair_galilean10(self, p0, v0, a0, dlane0, vlen):
        dp = p0[:, None, :, :] - p0[:, :, None, :]
        dv = v0[:, None, :, :] - v0[:, :, None, :]
        da = a0[:, None, :, :] - a0[:, :, None, :]
        dx, ds = dp[..., 0:1], dp[..., 1:2]
        dvx, dvs = dv[..., 0:1], dv[..., 1:2]
        dl = (dlane0[:, None, :] - dlane0[:, :, None]).float().unsqueeze(-1)
        ll = torch.where(ds > 0.0, vlen[:, None, :, :], vlen[:, :, None, :])
        gap = (ds.abs() - ll).clamp(min=0.4)
        inv_ttc = (F.relu(-dvs * torch.sign(ds)) / gap).clamp(max=2.5)
        return torch.cat([
            (dx / 4.0).clamp(-4.5, 4.5), (ds / 45.0).clamp(-4.5, 4.5),
            ((gap * torch.sign(ds)) / 35.0).clamp(-4.5, 4.5),
            (dvx / 3.0).clamp(-4.0, 4.0), (dvs / 10.0).clamp(-4.0, 4.0),
            (da[..., 1:2] / 8.0).clamp(-3.5, 3.5),
            (dl.clamp(-3.0, 3.0) / 3.0), (dl.abs() < 0.5).float(), (ds > 0.0).float(), inv_ttc,
        ], dim=-1)

    def integrate_flow17_heun(self, Y17_0, tok17_ctx, p17_0, v17_0, len17, ok17, seam80, f_fut72, prof88_gal, ego_crisp14, corridor4, n_steps):
        B = Y17_0.shape[0]
        dev = Y17_0.device
        h = 1.0 / float(n_steps)
        Y = Y17_0
        v_heads_last, lv_heads_last = None, None
        for s in range(n_steps):
            t1 = torch.full((B,), s * h, device=dev, dtype=torch.float32)
            v1, _, _ = self.flow17(Y, t1, tok17_ctx, p17_0, v17_0, len17, ok17, seam80, f_fut72, prof88_gal, ego_crisp14, corridor4)
            t2 = torch.full((B,), (s + 1) * h, device=dev, dtype=torch.float32)
            v2, vh2, lvh2 = self.flow17(Y + h * v1, t2, tok17_ctx, p17_0, v17_0, len17, ok17, seam80, f_fut72, prof88_gal, ego_crisp14, corridor4)
            Y = Y + 0.5 * h * (v1 + v2)
            v_heads_last, lv_heads_last = vh2, lvh2
        return Y, v_heads_last, lv_heads_last

    def forward_full(self, H, valid, hlane, vmeta, H10, v10, macro, seam80, lat_flip=False, n_flow_steps=None):
        B, T, A, _ = H.shape
        dev = H.device
        dt = self.mode_q.dtype

        origin = H[:, -1, 0, :].float().clone()
        H_rel = (H.float() - origin[:, None, None, :]) * valid.unsqueeze(-1).float()
        H10_rel = (H10.float() - H10[:, -1:, 0:1, :].float()) * v10.unsqueeze(-1).float()
        exist = valid[:, -1, :].clone(); exist[:, 0] = True

        dlane_seq = (hlane.long() - hlane[:, -1:, 0:1].long()).clamp(-3, 3)
        if lat_flip:
            H_rel = H_rel.clone(); H_rel[..., 0] = -H_rel[..., 0]
            H10_rel = H10_rel.clone(); H10_rel[..., 0] = -H10_rel[..., 0]
            dlane_seq = -dlane_seq
        dlane0 = dlane_seq[:, -1, :]

        seam_in = seam80
        if self.training and self.seam_drop_p > 0.0:
            keep = (torch.rand((B, 1, 1), device=dev) >= self.seam_drop_p).to(seam80.dtype)
            seam_in = seam80 * keep

        H10_sm_p, _ = causal_deglitch_10hz(H10_rel.permute(0, 2, 1, 3).contiguous(), v10.permute(0, 2, 1).contiguous())
        H10_sm = H10_sm_p.permute(0, 2, 1, 3)
        H10_clean = torch.where(v10.unsqueeze(-1), H10_rel, H10_sm) * exist[:, None, :, None].float()
        v_inst, a_inst, ms_kin10, ego_surge17 = robust_kinematics_10hz(H10_clean, v10, macro_feat=None)
        p_ag0 = H10_sm[:, -1, :, :].float()
        vlen = vmeta[..., 1:2].float().clamp(2.0, 25.0)
        is_moto = (vmeta[:, 0, 0].long() == 1).float()

        ego_crisp14, corridor4, ag_crisp4 = terminal_kinematics(H10_clean, v10, v_inst, dlane0, vlen)

        prof88 = road_profile_10hz(H10_sm, v10, dlane0)
        prof88_gal = prof88.float().clone()
        v_ego_lon = v_inst[:, 0, 1]
        for c_v, c_cnt in ((0, 2), (3, 5), (6, 8)):
            occ_p = (prof88_gal[..., c_cnt] > 0.02).float()
            prof88_gal[..., c_v] = (((prof88_gal[..., c_v] * 20.0 - v_ego_lon[:, None]) / 10.0).clamp(-3.0, 3.0)) * occ_p
        f_fut72, e_macro = self.euler_enc(macro, v_ego_lon, lat_flip=lat_flip)

        _, _, plat12_info = ordered_corridor_10hz(H10_sm, v10, dlane0, vlen, is_moto=is_moto)
        tok17_st, _, ag17, ok17 = self.st10_enc(H10_clean, H10_sm, v10, dlane_seq, vlen, v_inst, a_inst, plat12_info)

        dv0_ego = (v_inst - v_inst[:, 0:1, :]) * exist.unsqueeze(-1).float()
        dist0 = (p_ag0.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()
        lead_len0 = torch.where(p_ag0[..., 1:2] > 0.0, vlen, vlen[:, 0:1, :])
        gap0 = (p_ag0[..., 1:2].abs() - lead_len0).clamp(-5.0, 150.0)
        ttc0 = (F.relu(-dv0_ego[..., 1:2] * torch.sign(p_ag0[..., 1:2])) / gap0.clamp(min=0.5)).clamp(max=2.5)
        ego_rel12 = torch.cat([
            p_ag0[..., 0:1] / 4.0, p_ag0[..., 1:2] / 50.0, (gap0 * torch.sign(p_ag0[..., 1:2])) / 35.0,
            dv0_ego[..., 0:1] / 3.0, dv0_ego[..., 1:2] / 10.0, dist0 / 50.0,
            dlane0.float().unsqueeze(-1) / 3.0, ttc0,
            a_inst[..., 0:1] / 4.0, a_inst[..., 1:2] / 8.0,
            (v_inst[..., 0:1] - v_inst[:, 0:1, 0:1]) / 3.0, (v_inst[..., 1:2] - v_inst[:, 0:1, 1:2]) / 10.0,
        ], dim=-1).clamp(-4.0, 4.0).to(dt)

        v_ref5 = v_inst[:, 0:1, :].repeat(1, 1, 5)
        ms_gal = ms_kin10.clone(); ms_gal[..., :10] = ms_gal[..., :10] - v_ref5
        ms_gal = ms_gal * exist.unsqueeze(-1).float()
        sc20 = torch.tensor([3., 8.] * 5 + [5., 8., 5., 8., 4., 10., 4., 10., 1.5, 2.5], device=dev)
        ms_scaled = (ms_gal / sc20).clamp(-5.0, 5.0).to(dt)
        vcls = self.vcls_emb(vmeta[..., 0].long().clamp(0, 4)).to(dt)
        is_ego = torch.zeros((B, A, 1), device=dev, dtype=dt); is_ego[:, 0, 0] = 1.0
        tok49 = self.ag_proj(torch.cat([ms_scaled, ego_rel12, ag_crisp4.to(dt), (vlen / 10.0).to(dt), vcls, is_ego], dim=-1))

        oh17 = F.one_hot(ag17, A).to(dt) * ok17.unsqueeze(-1).to(dt)
        cnt17 = oh17.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
        tok49 = tok49 + torch.einsum("bka,bkd->bad", oh17, tok17_st.to(dt)) / cnt17

        e_seam = self.seam_enc(seam_in.permute(0, 2, 1).to(dt)).squeeze(-1)
        ego_boost = self.ego_boost_proj(torch.cat([ego_surge17.to(dt), ego_crisp14.to(dt), corridor4.to(dt), e_seam, e_macro], dim=-1))
        if self.use_loc:
            y0 = origin[:, 1:2]
            four = [f(2.0 * math.pi * y0 / L) for L in (24.0, 48.0, 96.0, 160.0, 256.0, 384.0, 512.0, 1024.0) for f in (torch.sin, torch.cos)]
            site = vmeta[:, 0, 2:3].float()
            ego_boost = ego_boost + self.loc_mlp(torch.cat([origin[:, 0:1] / 25.0, y0 / 600.0, site] + four, dim=-1).to(dt))
        tok49 = torch.cat([(tok49[:, 0] + ego_boost).unsqueeze(1), tok49[:, 1:]], dim=1)

        pair10 = self._pair_galilean10(p_ag0, v_inst, a_inst, dlane0, vlen).to(dt)
        for blk in self.scene_blks:
            tok49 = blk(tok49, tok49, pair10, exist)

        tok17_ctx = tok49.gather(1, ag17[:, :, None].expand(B, 17, self.D))
        p17_0 = p_ag0.gather(1, ag17[:, :, None].expand(B, 17, 2))
        v17_0 = v_inst.gather(1, ag17[:, :, None].expand(B, 17, 2))
        a17_raw = a_inst.gather(1, ag17[:, :, None].expand(B, 17, 2))
        len17 = vlen.gather(1, ag17[:, :, None].expand(B, 17, 1))

        ic4 = self.ic17_head(tok17_ctx).float()
        dv17_0 = torch.stack([torch.tanh(ic4[..., 0] / 1.5) * 1.5, torch.tanh(ic4[..., 1] / 2.8) * 2.8], dim=-1)
        a17_eff = torch.stack([
            (0.35 * a17_raw[..., 0] + torch.tanh(ic4[..., 2] / 3.0) * 3.0).clamp(-4.0, 4.0),
            (0.45 * a17_raw[..., 1] + torch.tanh(ic4[..., 3] / 5.5) * 5.5).clamp(-7.5, 4.5),
        ], dim=-1)
        v17_eff = v17_0 + dv17_0

        qm = self.mode_q.expand(B, -1, -1) + tok49[:, 0:1]
        ego_pair = pair10[:, 0:1, :, :].expand(B, self.M, A, 10)
        qm = self.mode_cross(qm, tok49, ego_pair, exist)
        qm = self.mode_self(qm)
        j_ego_m = torch.tanh(self.ego_mode_jerk(qm).float().view(B, self.M, NF, 2) / 6.5) * 6.5
        z_m = self.ego_mode_logit(qm).float().squeeze(-1)
        pi_m = F.softmax(z_m, dim=-1)
        Y_ego_m0 = integrate_jerk_trapezoid(
            p17_0[:, 0:1].expand(B, self.M, 2), v17_eff[:, 0:1].expand(B, self.M, 2),
            a17_eff[:, 0:1].expand(B, self.M, 2), j_ego_m
        )[0]
        Y_ego_0 = torch.einsum("bm,bmtd->btd", pi_m, Y_ego_m0)

        j_nb16 = torch.tanh(self.nbr16_jerk(tok17_ctx[:, 1:]).float().view(B, 16, NF, 2) / 6.5) * 6.5
        Y_nb16_0 = integrate_jerk_trapezoid(p17_0[:, 1:], v17_eff[:, 1:], a17_eff[:, 1:], j_nb16)[0]
        Y17_0 = torch.cat([Y_ego_0.unsqueeze(1), Y_nb16_0], dim=1)

        n_steps = n_flow_steps if n_flow_steps is not None else (self.flow_steps_train if self.training else self.flow_steps_eval)
        Y17_1, _, _ = self.integrate_flow17_heun(
            Y17_0, tok17_ctx, p17_0, v17_0, len17, ok17, seam_in, f_fut72, prof88_gal, ego_crisp14, corridor4, n_steps
        )

        pred_w = Y17_1[:, 0]
        base_w = Y_ego_0
        if lat_flip:
            def _fx(t): return torch.cat([-t[..., 0:1], t[..., 1:2]], dim=-1)
            pred_rel = _fx(pred_w); pred_base = _fx(base_w); Y_ego_m0_out = _fx(Y_ego_m0)
        else:
            pred_rel = pred_w; pred_base = base_w; Y_ego_m0_out = Y_ego_m0

        return {
            "pred_rel": pred_rel, "pred_base": pred_base, "Y_ego_m0": Y_ego_m0_out, "z_m": z_m,
            "Y17_0": Y17_0, "Y17_1": Y17_1, "tok17": tok17_ctx,
            "p17_0": p17_0, "v17_0": v17_0, "len17": len17, "ag17": ag17, "ok17": ok17,
            "f_fut72": f_fut72, "prof88_gal": prof88_gal, "ego_crisp14": ego_crisp14, "corridor4": corridor4,
            "seam_in": seam_in, "origin": origin, "lat_flip": lat_flip,
        }


def highway_objective(model, out, Y_abs, Y_nbr_abs, M_nbr, regime="mixed",
                           lam_cfm=1.15, lam_base=0.40, lam_wta=0.20, lam_nbr=0.50, gen=None):
    dev = Y_abs.device
    B = Y_abs.shape[0]
    ar = torch.arange(B, device=dev)
    origin = out["origin"]
    Y_rel = Y_abs.float() - origin.unsqueeze(1)

    idx16 = out["ag17"][:, 1:] - 1
    Yn16_rel = Y_nbr_abs.float().gather(1, idx16[:, :, None, None].expand(B, 16, NF, 2)) - origin[:, None, None, :]
    Mn16 = M_nbr.gather(1, idx16[:, :, None].expand(B, 16, NF)) & out["ok17"][:, 1:, None]
    if out["lat_flip"]:
        Y_rel_w = torch.cat([-Y_rel[..., 0:1], Y_rel[..., 1:2]], dim=-1)
        Yn16_w = torch.cat([-Yn16_rel[..., 0:1], Yn16_rel[..., 1:2]], dim=-1)
    else:
        Y_rel_w, Yn16_w = Y_rel, Yn16_rel
    Y17_gt_w = torch.cat([Y_rel_w.unsqueeze(1), Yn16_w], dim=1)
    M17_gt = torch.cat([torch.ones((B, 1, NF), device=dev, dtype=torch.bool), Mn16], dim=1)

    t_scale = torch.linspace(0.11, 5.80, NF, device=dev).view(1, NF)
    t_sec = (torch.arange(1, NF + 1, device=dev, dtype=torch.float32) * DT).view(1, NF)
    thr_r = 22.0 + 6.0 * t_sec
    thr_sq = thr_r ** 2
    def _guard(sq):
        return torch.where(sq <= thr_sq, sq, thr_sq + 2.0 * thr_r * (sq.clamp(min=1e-8).sqrt() - thr_r))

    sq_ego = _guard(((out["pred_rel"].float() - Y_rel) ** 2).sum(dim=-1))
    sq_base = _guard(((out["pred_base"].float() - Y_rel) ** 2).sum(dim=-1))

    ref_t = torch.tensor(HORIZON_REFERENCE.get(regime, HORIZON_REFERENCE["mixed"]), device=dev, dtype=torch.float32)
    h_boost = torch.tensor([3.20, 3.10, 3.60, 1.35, 0.80], device=dev)
    b_rmse = (sq_ego[:, HZN].mean(dim=0) + 1e-5).sqrt()
    r_h = b_rmse / ref_t
    w_pd = 0.55 * h_boost + 0.45 * (F.softmax(4.2 * (r_h.detach() - 1.0), dim=0) * 5.0 * h_boost.mean())
    l_exact_rmse = (r_h * w_pd).mean()
    short_ref16 = torch.linspace(0.095, 1.34, 16, device=dev)
    l_short16 = (((sq_ego[:, :16].mean(dim=0) + 1e-5).sqrt()) / short_ref16).mean()
    l_ego = 0.52 * (sq_ego / t_scale).mean() + 2.25 * l_exact_rmse + 0.95 * l_short16 + 0.04 * sq_ego.mean()

    l_base = (sq_base / t_scale).mean() + 0.70 * (((sq_base[:, HZN].mean(dim=0) + 1e-5).sqrt() / ref_t) * h_boost).mean()

    sq_m = ((out["Y_ego_m0"].float() - Y_rel.unsqueeze(1)) ** 2).sum(dim=-1)
    cost_m = (sq_m / t_scale.unsqueeze(1)).mean(dim=-1)
    k_star = cost_m.argmin(dim=1)
    q_soft = F.softmax(-(sq_m.detach() + 1e-8).sqrt().mean(-1) / 0.55, dim=-1)
    l_wta = cost_m[ar, k_star].mean() + 0.30 * (-(q_soft * F.log_softmax(out["z_m"].float(), dim=-1)).sum(-1).mean())

    sq_nb = (((out["Y17_1"][:, 1:].float() - Yn16_w) ** 2).sum(dim=-1) / t_scale.unsqueeze(1)).clamp(max=45.0)
    mn_f = Mn16.float()
    w_nb_t = torch.ones((1, 1, NF), device=dev); w_nb_t[:, :, :16] = 1.90
    l_nbr = (sq_nb * mn_f * w_nb_t).sum() / (mn_f * w_nb_t).sum().clamp(min=1.0)

    u1 = torch.rand((B,), device=dev, generator=gen)
    u2 = torch.rand((B,), device=dev, generator=gen)
    tau = (0.5 * (u1 + u2)).clamp(0.02, 0.98)
    Y17_0_det = out["Y17_0"].detach().float()
    Y17_tgt = torch.where(M17_gt.unsqueeze(-1), Y17_gt_w, out["Y17_1"].detach().float())
    Y17_tau = (1.0 - tau.view(B, 1, 1, 1)) * Y17_0_det + tau.view(B, 1, 1, 1) * Y17_tgt
    v_pred_tau, vh_tau, lvh_tau = model.flow17(
        Y17_tau, tau, out["tok17"], out["p17_0"], out["v17_0"], out["len17"], out["ok17"],
        out["seam_in"], out["f_fut72"], out["prof88_gal"], out["ego_crisp14"], out["corridor4"]
    )
    v_tgt = Y17_tgt - Y17_0_det
    s_norm = t_scale.sqrt().unsqueeze(1)
    err_cfm = F.smooth_l1_loss(v_pred_tau / s_norm.unsqueeze(-1), v_tgt / s_norm.unsqueeze(-1), beta=0.45, reduction="none").sum(dim=-1)
    w_ag = torch.ones((1, 17, 1), device=dev); w_ag[:, 0, :] = 4.0
    w_t_cfm = torch.ones((1, 1, NF), device=dev); w_t_cfm[:, :, :16] = 1.75
    m17_w = M17_gt.float() * w_ag * w_t_cfm
    l_cfm = (err_cfm * m17_w).sum() / m17_w.sum().clamp(min=1.0)
    l_sub_v = 0.0
    for vh, lvh in zip(vh_tau, lvh_tau):
        sq_vh = (((vh - v_tgt[:, 0]) ** 2).sum(-1) / t_scale).clamp(max=15.0)
        l_sub_v = l_sub_v + (1.0 / len(vh_tau)) * (0.35 * sq_vh.mean() + 0.05 * (torch.exp(-lvh.squeeze(-1)) * sq_vh.detach() + lvh.squeeze(-1)).mean())

    tot = l_ego + lam_base * l_base + lam_wta * l_wta + lam_nbr * l_nbr + lam_cfm * l_cfm + 0.25 * l_sub_v
    with torch.no_grad():
        r1 = float(sq_ego[:, HZN[0]].mean().sqrt().item())
        r2 = float(sq_ego[:, HZN[1]].mean().sqrt().item())
        r3 = float(sq_ego[:, HZN[2]].mean().sqrt().item())
        r5 = float(sq_ego[:, HZN[4]].mean().sqrt().item())
    return tot, {
        "tot": float(tot.item()), "r1": round(r1, 4), "r2": round(r2, 4), "r3": round(r3, 4), "r5": round(r5, 4),
        "cfm": round(float(l_cfm.item()), 4), "base": round(float(l_base.item()), 4), "nbr": round(float(l_nbr.item()), 4),
    }
