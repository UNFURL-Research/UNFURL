"""Urban predictor: noise gate, lane-frame smoother, map-anchored proposals and few-step transport."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (DT, FUT, HIST, MK, N_OCLS, PERMS5_NP, HybridAgentEncoder, HybridLaneEncoder,
                     RelValueCrossBlock, SwiGLU, amp_ctx, compute_state_gpu, extract_static_map_landmarks6,
                     mirror_batch, ols5_velocity_gpu, rotate_batch, se2_rel_features, unit_heading)


class LaneFrameSmootherBase(nn.Module):
    def __init__(self, hp):
        super().__init__()
        self.register_buffer("tau", torch.tensor(float(hp["tau"]), dtype=torch.float32))
        self.register_buffer("t_grid", torch.tensor([-2.0, -1.5, -1.0, -0.5, 0.0], dtype=torch.float32))
        t = torch.tensor([-2.0, -1.5, -1.0, -0.5, 0.0], dtype=torch.float32)
        self.register_buffer("X3", torch.stack([torch.ones_like(t), t, 0.5 * t * t], dim=-1))
        self.register_buffer("X2", torch.stack([torch.ones_like(t), t], dim=-1))
        self.log_lam_d0 = nn.Parameter(torch.tensor(math.log(1.65)))
        self.log_lam_vd = nn.Parameter(torch.tensor(math.log(5.50)))
        self.log_lam_vs = nn.Parameter(torch.tensor(math.log(0.28)))
        self.log_lam_as = nn.Parameter(torch.tensor(math.log(2.20)))
        self.log_plat_w = nn.Parameter(torch.tensor(math.log(0.55)))

    def _estimate_scene_s2(self, H5):
        xy = H5[..., :2].float()
        ok = H5[..., 2].float() > 0.5
        ok3 = ok[:, :, 2:] & ok[:, :, 1:-1] & ok[:, :, :-2]
        d2 = xy[:, :, 2:] - 2.0 * xy[:, :, 1:-1] + xy[:, :, :-2]
        e2 = (d2.pow(2).sum(dim=-1) / 12.0)
        n_ok = ok.sum(dim=-1)
        has5 = (n_ok == 5)
        c3 = torch.tensor([-1.0, 2.0, 0.0, -2.0, 1.0], device=xy.device, dtype=torch.float32) / math.sqrt(10.0)
        c4 = torch.tensor([1.0, -4.0, 6.0, -4.0, 1.0], device=xy.device, dtype=torch.float32) / math.sqrt(70.0)
        r3 = torch.einsum("batc,t->bac", xy, c3).pow(2).sum(-1)
        r4 = torch.einsum("batc,t->bac", xy, c4).pow(2).sum(-1)
        s2_a = (r3 + r4) / 4.0
        w5 = has5.float()
        w5_sum = w5.sum(dim=1).clamp(min=1.0)
        s2_scene = (s2_a.clamp(max=2.5) * w5).sum(dim=1) / w5_sum
        d2_cnt = ok3.float().sum(dim=(1, 2)).clamp(min=1.0)
        s2_fb = (e2.clamp(max=2.5) * ok3.float()).sum(dim=(1, 2)) / d2_cnt
        s2_raw = torch.where(w5.sum(dim=1) > 0.5, s2_scene, s2_fb)
        tau_val = self.tau.clamp(min=0.015)
        s2_hat = F.relu(s2_raw - tau_val)
        return s2_hat

    def forward(self, H5, AS, Ln, LM):
        with torch.amp.autocast(device_type=H5.device.type, enabled=False):
            return self._forward_fp32(H5, AS, Ln, LM)

    def _forward_fp32(self, H5, AS, Ln, LM):
        B, A, T, _ = H5.shape
        dev = H5.device
        xy = H5[..., :2].float()
        ok = H5[..., 2].float() > 0.5
        okf = ok.float()
        n_ok = okf.sum(dim=-1)
        s2_hat = self._estimate_scene_s2(H5)
        is_noisy = (s2_hat > 0.0)

        p_mean = (xy * okf.unsqueeze(-1)).sum(dim=2) / n_ok.clamp(min=1.0).unsqueeze(-1)
        idx_t = torch.arange(T, device=dev).view(1, 1, T)
        t_first = torch.where(ok, idx_t, torch.full_like(idx_t, T)).min(dim=-1).values.clamp(0, T - 1)
        t_last = torch.where(ok, idx_t, torch.full_like(idx_t, -1)).max(dim=-1).values.clamp(0, T - 1)
        p_first = xy.gather(2, t_first[:, :, None, None].expand(B, A, 1, 2)).squeeze(2)
        p_last = xy.gather(2, t_last[:, :, None, None].expand(B, A, 1, 2)).squeeze(2)
        dt_span = ((t_last - t_first).float() * DT).clamp(min=DT)
        v_rough = (p_last - p_first) / dt_span.unsqueeze(-1)
        sp_rough = (v_rough.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()
        h_ch = H5[:, :, -1, 3:5].float()
        h_ch_n = (h_ch.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()
        u_agent = torch.where(h_ch_n > 0.2, h_ch / h_ch_n.clamp(min=1e-6),
                              torch.where(sp_rough > 1.0, v_rough / sp_rough.clamp(min=1e-6),
                                          torch.tensor([1.0, 0.0], device=dev).view(1, 1, 2).expand(B, A, 2)))
        u_ego = torch.tensor([1.0, 0.0], device=dev).view(1, 1, 2).expand(B, 1, 2)
        u_agent = torch.cat([u_ego, u_agent[:, 1:]], dim=1)

        K_L = Ln.shape[1]
        l_pts = Ln[:, :, ::2, :2].float().reshape(B, K_L * 5, 2)
        l_dir = Ln[:, :, ::2, 2:4].float().reshape(B, K_L * 5, 2)
        l_tan = l_dir / (l_dir.pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
        l_ok = LM.unsqueeze(-1).expand(B, K_L, 5).reshape(B, K_L * 5)

        diff = l_pts[:, None, :, :] - p_mean[:, :, None, :]
        dist2 = diff.pow(2).sum(dim=-1)
        cos_a = (u_agent[:, :, None, :] * l_tan[:, None, :, :]).sum(dim=-1).clamp(-1.0, 1.0)
        score = dist2 + 6.0 * (1.0 - cos_a)
        score = score.masked_fill(~l_ok[:, None, :], 1e6)
        best_p = score.argmin(dim=-1)

        c_a = l_pts.gather(1, best_p[:, :, None].expand(B, A, 2))
        tau_a = l_tan.gather(1, best_p[:, :, None].expand(B, A, 2))
        d_min = (dist2.gather(2, best_p.unsqueeze(-1)).squeeze(-1).clamp(min=0.0) + 1e-6).sqrt()
        cos_min = cos_a.gather(2, best_p.unsqueeze(-1)).squeeze(-1)
        has_lane = l_ok.any(dim=-1, keepdim=True)
        gamma_a = (torch.sigmoid((3.5 - d_min) / 0.65) * (cos_min > 0.45).float() * has_lane.float())
        tau_use = torch.where(gamma_a.unsqueeze(-1) > 0.15, tau_a, u_agent)
        tau_use = tau_use / (tau_use.pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
        nor_use = torch.stack([-tau_use[..., 1], tau_use[..., 0]], dim=-1)

        anchor_a = torch.where(gamma_a.unsqueeze(-1) > 0.15, c_a, p_mean)
        rel_xy = (xy - anchor_a.unsqueeze(2)) * okf.unsqueeze(-1)
        s_obs = (rel_xy * tau_use.unsqueeze(2)).sum(dim=-1)
        d_obs = (rel_xy * nor_use.unsqueeze(2)).sum(dim=-1)

        s2_scale = (s2_hat / 0.36).clamp(0.0, 2.5).view(B, 1)
        lam_vs = self.log_lam_vs.exp().clamp(0.05, 4.0) * (0.3 + 0.7 * s2_scale)
        lam_as_base = self.log_lam_as.exp().clamp(0.3, 25.0)
        lam_as = torch.where(n_ok <= 3.5, lam_as_base * 12.0, lam_as_base) * (0.4 + 0.6 * s2_scale)

        X3 = self.X3
        XtWX3 = torch.einsum("bat,ti,tj->baij", okf, X3, X3)
        reg3 = torch.zeros_like(XtWX3)
        reg3[..., 0, 0] = 1e-4
        reg3[..., 1, 1] = lam_vs
        reg3[..., 2, 2] = lam_as
        rhs3 = torch.einsum("bat,ti,bat->bai", okf, X3, s_obs)
        beta_s = torch.linalg.solve(XtWX3 + reg3, rhs3.unsqueeze(-1)).squeeze(-1)

        lam_d0 = self.log_lam_d0.exp().clamp(0.1, 12.0) * gamma_a * s2_scale
        lam_vd = self.log_lam_vd.exp().clamp(0.3, 25.0) * (0.25 + 0.75 * gamma_a) * s2_scale
        X2 = self.X2
        XtWX2 = torch.einsum("bat,ti,tj->baij", okf, X2, X2)
        reg2 = torch.zeros_like(XtWX2)
        reg2[..., 0, 0] = lam_d0 + 1e-4
        reg2[..., 1, 1] = lam_vd + 1e-3
        rhs2 = torch.einsum("bat,ti,bat->bai", okf, X2, d_obs)
        beta_d = torch.linalg.solve(XtWX2 + reg2, rhs2.unsqueeze(-1)).squeeze(-1)

        nb_rel = p_mean[:, 1:] - p_mean[:, 0:1]
        nb_lon = (nb_rel * tau_use[:, 0:1]).sum(dim=-1)
        nb_lat = (nb_rel * nor_use[:, 0:1]).sum(dim=-1).abs()
        nb_cos = (tau_use[:, 1:] * tau_use[:, 0:1]).sum(dim=-1)
        nb_ok_plat = (n_ok[:, 1:] >= 4.0) & (nb_lat < 4.5) & (nb_lon > -25.0) & (nb_lon < 45.0) & (nb_cos > 0.70)
        nb_vs = beta_s[:, 1:, 1].clamp(0.0, 28.0)
        w_plat = nb_ok_plat.float() * torch.exp(-nb_lon.abs() / 22.0)
        has_plat = w_plat.sum(dim=1) > 0.1
        v_plat = (nb_vs * w_plat).sum(dim=1) / w_plat.sum(dim=1).clamp(min=1e-4)
        short_ego = (n_ok[:, 0] <= 3.5).float() * has_plat.float() * is_noisy.float()
        alpha_p = torch.sigmoid(self.log_plat_w) * short_ego * 0.55
        vs_ego_fused = (1.0 - alpha_p) * beta_s[:, 0, 1] + alpha_p * v_plat
        beta_s = torch.cat([
            torch.stack([beta_s[:, 0, 0], vs_ego_fused, beta_s[:, 0, 2]], dim=-1).unsqueeze(1),
            beta_s[:, 1:]
        ], dim=1)

        s_hat = torch.einsum("ti,bai->bat", X3, beta_s)
        d_hat = torch.einsum("ti,bai->bat", X2, beta_d)
        xy_fr = anchor_a.unsqueeze(2) + s_hat.unsqueeze(-1) * tau_use.unsqueeze(2) + d_hat.unsqueeze(-1) * nor_use.unsqueeze(2)
        xy_fr = torch.where(ok.unsqueeze(-1), xy_fr, torch.zeros_like(xy_fr))

        noisy_m = is_noisy.view(B, 1, 1, 1)
        xy_out = torch.where(noisy_m, xy_fr, xy)
        H_out = H5.float().clone()
        H_out[..., :2] = xy_out

        loc_est = torch.where(is_noisy.unsqueeze(-1), xy_fr[:, 0, -1, :], xy[:, 0, -1, :])
        inv_par = 1.0 / (n_ok.clamp(min=1.0) * 0.4 + 0.2)
        inv_perp = 1.0 / (n_ok.clamp(min=1.0) * 0.6 + lam_d0 + 0.2)
        sig_par = (s2_hat.view(B, 1).detach() * inv_par + 1e-6).sqrt()
        sig_perp = (s2_hat.view(B, 1).detach() * inv_perp + 1e-6).sqrt()

        frenet_feat = torch.stack([
            (beta_d[..., 0] / 3.0).clamp(-3.0, 3.0),
            (beta_s[..., 1] / 12.0).clamp(-3.0, 3.0),
            (beta_d[..., 1] / 4.0).clamp(-3.0, 3.0),
            (beta_s[..., 2] / 5.0).clamp(-3.0, 3.0),
            gamma_a,
            (sig_par / 0.8).clamp(0.0, 3.0),
            (sig_perp / 0.8).clamp(0.0, 3.0),
            is_noisy.float().view(B, 1).expand(B, A),
        ], dim=-1) * (n_ok > 0.5).float().unsqueeze(-1)

        v_ag_vec = beta_s[..., 1:2] * tau_use + beta_d[..., 1:2] * nor_use
        v_raw = ols5_velocity_gpu(H5.float().reshape(B * A, T, 5)).view(B, A, 2)
        v_ag_out = torch.where(is_noisy.view(B, 1, 1), v_ag_vec, v_raw)
        return H_out, loc_est, frenet_feat, v_ag_out, s2_hat


class SinusoidalTimeEmbed(nn.Module):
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


class WaypointMapQuery(nn.Module):
    def __init__(self, d_out):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(18, d_out), nn.SiLU(), nn.Linear(d_out, d_out))

    def forward(self, Y_tau, Ln, LM, LX, ME, MEF, MEM):
        B, K, T, _ = Y_tau.shape
        dev = Y_tau.device
        dt = self.proj[0].weight.dtype
        Yf = Y_tau.float()

        v_step = torch.cat([Yf[:, :, 1:2] - Yf[:, :, 0:1], Yf[:, :, 1:] - Yf[:, :, :-1]], dim=2) / DT
        a_step = torch.cat([v_step[:, :, 1:2] - v_step[:, :, 0:1], v_step[:, :, 1:] - v_step[:, :, :-1]], dim=2) / DT
        sp = (v_step.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()
        u_vel = v_step / sp.clamp(min=0.5)
        t_norm = (torch.arange(1, T + 1, device=dev, dtype=torch.float32) / float(T)).view(1, 1, T, 1).expand(B, K, T, 1)

        KL = Ln.shape[1]
        lp = Ln[:, :, ::2, :2].float().reshape(B, KL * 5, 2)
        ld = Ln[:, :, ::2, 2:4].float().reshape(B, KL * 5, 2)
        lt = ld / (ld.pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
        lw = LX[:, :, 0:1].float().unsqueeze(2).expand(B, KL, 5, 1).reshape(B, KL * 5, 1)
        lok = LM.unsqueeze(-1).expand(B, KL, 5).reshape(B, KL * 5)

        Y_flat = Yf.reshape(B, K * T, 2)
        dL = lp[:, None, :, :] - Y_flat[:, :, None, :]
        dist2_L = dL.pow(2).sum(dim=-1).masked_fill(~lok[:, None, :], 1e6)
        idx_L = dist2_L.argmin(dim=-1)
        p_near = lp.gather(1, idx_L[:, :, None].expand(B, K * T, 2)).view(B, K, T, 2)
        t_near = lt.gather(1, idx_L[:, :, None].expand(B, K * T, 2)).view(B, K, T, 2)
        w_near = lw.gather(1, idx_L[:, :, None].expand(B, K * T, 1)).view(B, K, T, 1)
        has_L = lok.any(dim=-1).float().view(B, 1, 1, 1).expand(B, K, T, 1)

        rel_L = p_near - Yf
        n_near = torch.stack([-t_near[..., 1], t_near[..., 0]], dim=-1)
        s_off = (rel_L * t_near).sum(dim=-1, keepdim=True)
        d_lat = (rel_L * n_near).sum(dim=-1, keepdim=True)
        d_L = (rel_L.pow(2).sum(dim=-1, keepdim=True) + 1e-4).sqrt()
        cos_t = (u_vel * t_near).sum(dim=-1, keepdim=True)
        sin_t = (u_vel * n_near).sum(dim=-1, keepdim=True)

        if ME is not None and ME.shape[1] > 0:
            KM = ME.shape[1]
            mp = ME[:, :, ::5, :2].float().reshape(B, KM * 2, 2)
            mok = MEM.unsqueeze(-1).expand(B, KM, 2).reshape(B, KM * 2)
            m_stop = MEF[:, :, :2].float().max(dim=-1, keepdim=True).values.unsqueeze(2).expand(B, KM, 2, 1).reshape(B, KM * 2, 1)
            dM = mp[:, None, :, :] - Y_flat[:, :, None, :]
            dist2_M = dM.pow(2).sum(dim=-1).masked_fill(~mok[:, None, :], 1e6)
            idx_M = dist2_M.argmin(dim=-1)
            mp_near = mp.gather(1, idx_M[:, :, None].expand(B, K * T, 2)).view(B, K, T, 2)
            ms_near = m_stop.gather(1, idx_M[:, :, None].expand(B, K * T, 1)).view(B, K, T, 1)
            has_M = mok.any(dim=-1).float().view(B, 1, 1, 1).expand(B, K, T, 1)
            rel_M = (mp_near - Yf) * has_M
            d_M = (rel_M.pow(2).sum(dim=-1, keepdim=True) + 1e-4).sqrt() * has_M
        else:
            rel_M = torch.zeros_like(Yf)
            d_M = torch.zeros((B, K, T, 1), device=dev)
            ms_near = torch.zeros((B, K, T, 1), device=dev)
            has_M = torch.zeros((B, K, T, 1), device=dev)

        feat18 = torch.cat([
            (v_step / 12.0).clamp(-3.5, 3.5),
            (a_step / 6.0).clamp(-3.5, 3.5),
            (sp / 12.0).clamp(0.0, 3.5),
            t_norm,
            (s_off / 5.0).clamp(-4.0, 4.0) * has_L,
            (d_lat / 4.0).clamp(-4.0, 4.0) * has_L,
            (d_L / 8.0).clamp(0.0, 4.0) * has_L,
            cos_t * has_L,
            sin_t * has_L,
            (w_near / 5.0).clamp(0.0, 3.0) * has_L,
            has_L,
            (rel_M / 8.0).clamp(-4.0, 4.0),
            (d_M / 10.0).clamp(0.0, 4.0),
            ms_near * has_M,
            has_M,
        ], dim=-1)
        return self.proj(feat18.to(dt))


class MapQueryVelocityField(nn.Module):
    def __init__(self, D, heads=8, drop=0.10, drop_path=0.16):
        super().__init__()
        self.D = D
        self.t_embed = SinusoidalTimeEmbed(D)
        self.s_embed = nn.Sequential(nn.Linear(2, D), nn.SiLU(), nn.Linear(D, D))
        self.wp_query = WaypointMapQuery(D)
        self.tconv1 = nn.Conv1d(D, D, 3, padding=1)
        self.tconv2 = nn.Conv1d(D, D, 3, padding=1)
        self.tnorm1 = nn.LayerNorm(D)
        self.tnorm2 = nn.LayerNorm(D)
        self.adaln = nn.Linear(D, 3 * D)
        nn.init.zeros_(self.adaln.weight)
        nn.init.zeros_(self.adaln.bias)
        self.scene_cross = RelValueCrossBlock(D, heads, c_rel=6, drop=drop, drop_path=drop_path)
        self.mode_self = RelValueCrossBlock(D, heads, c_rel=6, drop=drop, drop_path=drop_path)
        self.fuse_wp = nn.Sequential(nn.Linear(2 * D, D), nn.SiLU(), nn.Dropout(drop), nn.Linear(D, D))
        self.vel_head = nn.Linear(D, 2)
        nn.init.zeros_(self.vel_head.weight)
        nn.init.zeros_(self.vel_head.bias)

    def forward(self, Y_tau, tau, q_mode, scene_tok, scene_pos, scene_head, scene_valid,
                Ln, LM, LX, ME, MEF, MEM, s2_hat):
        B, K, T, _ = Y_tau.shape
        dt = q_mode.dtype
        t_emb = self.t_embed(tau)
        s_feat = torch.stack([(s2_hat.detach().float().clamp(0.0, 2.0) + 1e-6).sqrt(), (s2_hat > 0).float()], dim=-1).to(dt)
        cond = q_mode + (t_emb + self.s_embed(s_feat)).unsqueeze(1)

        hw = self.wp_query(Y_tau, Ln, LM, LX, ME, MEF, MEM)
        shift, scale, gate = self.adaln(cond).chunk(3, dim=-1)
        hw = hw * (1.0 + scale.unsqueeze(2)) + shift.unsqueeze(2)
        h_c = hw.reshape(B * K, T, self.D).permute(0, 2, 1)
        h_c = h_c + F.silu(self.tconv1(self.tnorm1(h_c.permute(0, 2, 1)).permute(0, 2, 1)))
        h_c = h_c + F.silu(self.tconv2(self.tnorm2(h_c.permute(0, 2, 1)).permute(0, 2, 1)))
        hw = h_c.permute(0, 2, 1).view(B, K, T, self.D)

        qm = cond + hw.mean(dim=2)
        p_end = Y_tau[:, :, -1, :].float()
        h_end = unit_heading(Y_tau[:, :, -1, :].float() - Y_tau[:, :, -2, :].float())
        rel_ms = se2_rel_features(p_end, h_end, scene_pos, scene_head).to(dt)
        qm = self.scene_cross(qm, scene_tok, rel_ms, scene_valid)
        rel_mm = se2_rel_features(p_end, h_end, p_end, h_end).to(dt)
        qm = self.mode_self(qm, qm, rel_mm, torch.ones((B, K), device=Y_tau.device, dtype=torch.bool))

        h_out = self.fuse_wp(torch.cat([hw, qm.unsqueeze(2).expand(B, K, T, self.D)], dim=-1))
        h_out = h_out * (1.0 + torch.tanh(gate).unsqueeze(2))
        vel = self.vel_head(h_out).float()
        return vel, qm


class EndpointScoreHead(nn.Module):
    def __init__(self, D, heads=4, drop=0.10):
        super().__init__()
        self.traj_enc = nn.Sequential(nn.Linear(FUT * 2 + 6, D), nn.SiLU(), nn.Linear(D, D))
        self.attn = nn.MultiheadAttention(D, heads, dropout=drop, batch_first=True)
        self.norm1 = nn.LayerNorm(D)
        self.norm2 = nn.LayerNorm(D)
        self.ff = SwiGLU(D, 2 * D, drop=drop)
        self.head = nn.Sequential(nn.Linear(D + 5, D // 2), nn.SiLU(), nn.Linear(D // 2, 1))

    def forward(self, q5, Y5_w, map_lm6):
        B, K, T, _ = Y5_w.shape
        dt = q5.dtype
        Yf = Y5_w.float()
        d_mat = ((Yf[:, :, None] - Yf[:, None, :]).pow(2).sum(dim=-1) + 1e-6).sqrt()
        ade_m = d_mat.mean(dim=-1)
        fde_m = d_mat[..., -1]
        y_flat = torch.cat([
            (Yf.reshape(B, K, T * 2) / 25.0).clamp(-4.0, 4.0),
            map_lm6.float().unsqueeze(1).expand(B, K, 6),
        ], dim=-1).to(dt)
        h = q5 + self.traj_enc(y_flat)
        hn = self.norm1(h)
        a_out, _ = self.attn(hn, hn, hn, need_weights=False)
        h = h + a_out
        h = h + self.ff(self.norm2(h))
        eye = torch.eye(K, device=Y5_w.device, dtype=torch.bool).unsqueeze(0)
        ade_o = ade_m.masked_fill(eye, 1e4)
        summ5 = torch.stack([
            ade_m.mean(-1) / 10.0,
            fde_m.mean(-1) / 20.0,
            ade_o.min(-1).values / 10.0,
            (Yf.pow(2).sum(dim=-1) + 1e-6).sqrt().mean(-1) / 25.0,
            (Yf[:, :, -1].pow(2).sum(dim=-1) + 1e-6).sqrt() / 40.0,
        ], dim=-1).clamp(-4.0, 4.0).to(dt)
        z = self.head(torch.cat([h, summ5], dim=-1)).squeeze(-1).float()
        return F.log_softmax(z, dim=-1)


class UrbanBackbone(nn.Module):
    def __init__(self, hp, D=160, L_enc=3, heads=8, drop=0.12, drop_path=0.20,
                 flow_steps_train=2, flow_steps_eval=4, prob_loss="boltzmann"):
        super().__init__()
        self.D = D
        self.flow_steps_train = flow_steps_train
        self.flow_steps_eval = flow_steps_eval
        self.prob_loss = prob_loss
        self.register_buffer("perms5", torch.tensor(PERMS5_NP, dtype=torch.long))

        self.denoiser = LaneFrameSmootherBase(hp)

        self.ag_enc = HybridAgentEncoder(D)
        self.frenet_proj = nn.Sequential(nn.Linear(8, D), nn.SiLU(), nn.Linear(D, D))
        self.ln_enc = HybridLaneEncoder(10, D)
        self.lx_proj = nn.Sequential(nn.Linear(2, D), nn.SiLU(), nn.Linear(D, D))
        self.me_enc = nn.Sequential(nn.Linear(15, D), nn.SiLU(), nn.Linear(D, D))
        self.ob_enc = nn.Sequential(nn.Linear(6 + N_OCLS, D), nn.SiLU(), nn.Linear(D, D))
        self.tok_type = nn.Embedding(4, D)

        self.enc_blks = nn.ModuleList([
            RelValueCrossBlock(D, heads, c_rel=6, drop=drop, drop_path=drop_path * (i + 1) / L_enc)
            for i in range(L_enc)
        ])

        self.mode_queries = nn.Parameter(torch.randn(1, 5, D) * 0.04)
        self.base_cross1 = RelValueCrossBlock(D, heads, c_rel=6, drop=drop, drop_path=drop_path * 0.6)
        self.base_self = RelValueCrossBlock(D, heads, c_rel=6, drop=drop, drop_path=drop_path * 0.6)
        self.base_cross2 = RelValueCrossBlock(D, heads, c_rel=6, drop=drop, drop_path=drop_path * 0.8)
        self.bary_q = nn.Linear(D, D)
        self.bary_k = nn.Linear(D, D)
        self.base_delta = nn.Sequential(nn.Linear(D + 6, D), nn.SiLU(), nn.Dropout(drop), nn.Linear(D, FUT * 2))

        self.flow_vf = MapQueryVelocityField(D, heads=heads, drop=drop, drop_path=drop_path)

        self.prob_head = EndpointScoreHead(D, heads=4, drop=drop)

        self.nbr_fut_head = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, FUT * 2))

    def align_5modes_exact(self, Y_ref, Y_cand, extra=None):
        B = Y_ref.shape[0]
        dist = ((Y_ref[:, :, None] - Y_cand[:, None, :]).pow(2).sum(dim=-1) + 1e-6).sqrt().mean(dim=-1)
        p = self.perms5
        ar5 = torch.arange(5, device=Y_ref.device).view(1, 5).expand(120, 5)
        cost = dist[:, ar5, p].sum(dim=-1)
        best_p = p[cost.argmin(dim=-1)]
        Y_al = Y_cand.gather(1, best_p[:, :, None, None].expand(B, 5, FUT, 2))
        if extra is None:
            return Y_al
        ex_al = extra.gather(1, best_p[:, :, None].expand(B, 5, extra.shape[-1]))
        return Y_al, ex_al

    def encode_scene(self, H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME, MEF, MEM, LX):
        B = H5.shape[0]
        dev = H5.device
        dt = self.mode_queries.dtype

        H_fr, loc_est, frenet_feat, v_fr_ego, s2_hat = self.denoiser(H5, AS, Ln, LM)

        H_w = H_fr.clone()
        ok_h = H_fr[..., 2] > 0.5
        H_w[..., :2] = torch.where(ok_h.unsqueeze(-1), H_fr[..., :2] - loc_est[:, None, None, :], torch.zeros_like(H_fr[..., :2]))
        L_w = Ln.float().clone()
        L_w[..., :2] = torch.where(LM[:, :, None, None], L_w[..., :2] - loc_est[:, None, None, :], torch.zeros_like(L_w[..., :2]))
        O_w = O.float().clone()
        O_w[..., :2] = torch.where(OM[:, :, None], O_w[..., :2] - loc_est[:, None, :], torch.zeros_like(O_w[..., :2]))
        ME_w = None
        if ME is not None:
            ME_w = ME.float().clone()
            ME_w[..., :2] = torch.where(MEM[:, :, None, None], ME_w[..., :2] - loc_est[:, None, None, :], torch.zeros_like(ME_w[..., :2]))

        ag_pos = H_w[:, :, -1, :2]
        ag_valid = ok_h.any(dim=-1)
        ag_valid[:, 0] = True
        ag_head = unit_heading(H_w[:, :, -1, 3:5])
        ag_head[:, 0] = torch.tensor([1.0, 0.0], device=dev)
        H_w_det = H_w.detach()
        state_w = compute_state_gpu(H_w_det)
        noise_lvl = (s2_hat.detach().clamp(0.0, 2.0) + 1e-6).sqrt()
        ag_tok, _, _ = self.ag_enc(H_w_det.to(dt), AS.to(dt), state_w.to(dt), v_fr_ego.detach().to(dt), noise_lvl.to(dt))
        ag_tok = ag_tok + self.frenet_proj(frenet_feat.to(dt)) + self.tok_type.weight[0].view(1, 1, -1)

        ln_tok, ln_pos, ln_head = self.ln_enc(L_w.to(dt), LF.to(dt))
        if LX is not None:
            ln_tok = ln_tok + self.lx_proj((LX.float() / 5.0).clamp(-3.0, 3.0).to(dt))
        ln_tok = ln_tok + self.tok_type.weight[1].view(1, 1, -1)

        toks = [ag_tok, ln_tok]
        poss = [ag_pos, ln_pos]
        heads = [ag_head, ln_head]
        valids = [ag_valid, LM]

        if ME_w is not None and ME_w.shape[1] > 0:
            me_mid = ME_w[:, :, 4, :2]
            me_dir = ME_w[:, :, -1, :2] - ME_w[:, :, 0, :2]
            me_head = unit_heading(me_dir)
            me_len = ((me_dir.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt() / 20.0).clamp(0.0, 4.0)
            me_in = torch.cat([
                (me_mid / 30.0).clamp(-4.0, 4.0),
                me_head,
                me_len,
                MEF[:, :, :10].float().clamp(-4.0, 4.0),
            ], dim=-1).to(dt)
            me_tok = self.me_enc(me_in) + self.tok_type.weight[2].view(1, 1, -1)
            toks.append(me_tok); poss.append(me_mid); heads.append(me_head); valids.append(MEM)

        ob_oh = F.one_hot(OC.long().clamp(0, N_OCLS - 1), N_OCLS).float()
        ob_in = torch.cat([
            (O_w[..., :2] / 30.0).clamp(-4.0, 4.0),
            O_w[..., 2:6].clamp(-4.0, 4.0),
            ob_oh,
        ], dim=-1).to(dt)
        ob_tok = self.ob_enc(ob_in) + self.tok_type.weight[3].view(1, 1, -1)
        ob_head = torch.tensor([1.0, 0.0], device=dev).view(1, 1, 2).expand(B, O.shape[1], 2)
        toks.append(ob_tok); poss.append(O_w[..., :2]); heads.append(ob_head); valids.append(OM)

        x = torch.cat(toks, dim=1)
        pos = torch.cat(poss, dim=1)
        hd = torch.cat(heads, dim=1)
        val = torch.cat(valids, dim=1)

        rel_all = se2_rel_features(pos, hd, pos, hd).to(dt)
        for blk in self.enc_blks:
            x = blk(x, x, rel_all, val)

        K_A = H5.shape[1]
        K_L = Ln.shape[1]
        x_ag = x[:, :K_A]
        x_ln = x[:, K_A:K_A + K_L]
        map_lm6 = extract_static_map_landmarks6(ME_w, MEF, MEM, LX, LM, torch.tensor([1.0, 0.0], device=dev).view(1, 2).expand(B, 2)) if ME_w is not None else torch.zeros((B, 6), device=dev)

        return {
            "x": x, "pos": pos, "hd": hd, "val": val,
            "x_ag": x_ag, "x_ln": x_ln, "L_w": L_w, "ME_w": ME_w,
            "loc_est": loc_est, "s2_hat": s2_hat, "map_lm6": map_lm6,
            "H_w": H_w, "v_fr_ego": v_fr_ego,
        }

    def decode_base_proposals(self, enc, LM, MEF, MEM, LX):
        B = enc["x"].shape[0]
        dev = enc["x"].device
        dt = enc["x"].dtype

        q = self.mode_queries.expand(B, 5, self.D) + enc["x_ag"][:, 0:1, :]
        p_ego = enc["H_w"][:, 0, -1, :2]
        h_ego = torch.tensor([1.0, 0.0], device=dev).view(1, 1, 2).expand(B, 5, 2)
        p_q = p_ego.unsqueeze(1).expand(B, 5, 2)

        rel_qs = se2_rel_features(p_q, h_ego, enc["pos"], enc["hd"]).to(dt)
        q = self.base_cross1(q, enc["x"], rel_qs, enc["val"])
        rel_qq = se2_rel_features(p_q, h_ego, p_q, h_ego).to(dt)
        q = self.base_self(q, q, rel_qq, torch.ones((B, 5), device=dev, dtype=torch.bool))
        q = self.base_cross2(q, enc["x"], rel_qs, enc["val"])

        attn_l = torch.einsum("bkd,bld->bkl", self.bary_q(q).float(), self.bary_k(enc["x_ln"]).float()) / math.sqrt(self.D)
        has_ln = LM.any(dim=1)
        attn_l = attn_l.masked_fill(~LM.unsqueeze(1), -1e4)
        w_l = F.softmax(attn_l, dim=-1)
        ln_mid = enc["L_w"][:, :, 4, :2]
        anchor_map = torch.einsum("bkl,blc->bkc", w_l, ln_mid)
        anchor = torch.where(has_ln.view(B, 1, 1), anchor_map, p_q)

        q_in = torch.cat([q, enc["map_lm6"].to(dt).unsqueeze(1).expand(B, 5, 6)], dim=-1)
        dY = self.base_delta(q_in).float().view(B, 5, FUT, 2)
        t_ramp = torch.linspace(0.15, 1.0, FUT, device=dev).view(1, 1, FUT, 1)
        Y0_w = (1.0 - t_ramp) * p_ego[:, None, None, :] + t_ramp * anchor.unsqueeze(2) + dY
        return Y0_w, q

    def integrate_flow_heun(self, Y0_w, q_base, enc, LM, MEF, MEM, LX, n_steps):
        B = Y0_w.shape[0]
        dev = Y0_w.device
        h = 1.0 / float(n_steps)
        Y = Y0_w
        qm = q_base
        for s in range(n_steps):
            tau1 = torch.full((B,), s * h, device=dev, dtype=torch.float32)
            v1, qm1 = self.flow_vf(
                Y, tau1, q_base, enc["x"], enc["pos"], enc["hd"], enc["val"],
                enc["L_w"], LM, LX, enc["ME_w"], MEF, MEM, enc["s2_hat"]
            )
            Y_mid = Y + h * v1
            tau2 = torch.full((B,), (s + 1) * h, device=dev, dtype=torch.float32)
            v2, qm2 = self.flow_vf(
                Y_mid, tau2, q_base, enc["x"], enc["pos"], enc["hd"], enc["val"],
                enc["L_w"], LM, LX, enc["ME_w"], MEF, MEM, enc["s2_hat"]
            )
            Y = Y + 0.5 * h * (v1 + v2)
            qm = 0.5 * (qm1 + qm2)
        return Y, qm

    def forward_full(self, H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME=None, MEF=None, MEM=None, LX=None,
                     n_flow_steps=None):
        enc = self.encode_scene(H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME, MEF, MEM, LX)
        Y0_w, q_base = self.decode_base_proposals(enc, LM, MEF, MEM, LX)
        n_steps = n_flow_steps if n_flow_steps is not None else (self.flow_steps_train if self.training else self.flow_steps_eval)
        Y1_w, q_end = self.integrate_flow_heun(Y0_w, q_base, enc, LM, MEF, MEM, LX, n_steps=n_steps)

        z_raw = self.prob_head(q_end, Y1_w, enc["map_lm6"])
        logp = F.log_softmax(z_raw.float(), dim=-1)

        order = logp.argsort(dim=1, descending=True)
        B = H5.shape[0]
        Y1_sorted_w = Y1_w.gather(1, order[:, :, None, None].expand(B, 5, FUT, 2))
        Y0_sorted_w = Y0_w.gather(1, order[:, :, None, None].expand(B, 5, FUT, 2))
        logp_sorted = logp.gather(1, order)

        loc_est = enc["loc_est"]
        pred = Y1_sorted_w + loc_est[:, None, None, :]
        pred0 = Y0_sorted_w + loc_est[:, None, None, :]

        p_w = logp_sorted.exp()
        d55 = ((pred[:, :, None] - pred[:, None, :]).pow(2).sum(dim=-1) + 1e-6).sqrt()
        mbr_r5 = ((d55.mean(-1) + 0.24 * d55[..., -1]) * p_w[:, None, :]).sum(dim=-1)

        nbr_rel = self.nbr_fut_head(enc["x_ag"][:, 1:]).float().view(B, H5.shape[1] - 1, FUT, 2)
        nbr_pred = nbr_rel + enc["H_w"][:, 1:, -1:, :2] + loc_est[:, None, None, :]

        return {
            "pred": pred,
            "pred0": pred0,
            "Y0_w": Y0_w,
            "Y1_w": Y1_w,
            "q_base": q_base,
            "logit": logp_sorted,
            "logit_unsorted": logp,
            "P_all": pred,
            "z_all": logp_sorted,
            "mbr_r5": mbr_r5,
            "loc_est": loc_est,
            "s2_hat": enc["s2_hat"],
            "nbr_pred": nbr_pred,
            "enc": enc,
        }

    def forward(self, H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME=None, MEF=None, MEM=None, LX=None):
        out = self.forward_full(H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME, MEF, MEM, LX)
        return out["pred"], out["logit"]


class LaneFrameSmoother(LaneFrameSmootherBase):
    def __init__(self, hp):
        super().__init__(hp)
        self.register_buffer("tau_ls", torch.tensor(float(hp.get("tau_ls", 0.085)) * 1.18, dtype=torch.float32))
        self.register_buffer("q0_ls", torch.tensor(float(hp.get("q0_ls", 0.004)), dtype=torch.float32))
        self.register_buffer("tau_lin3", torch.tensor(float(hp.get("tau_lin3", 0.30)), dtype=torch.float32))
        self.register_buffer("q0_lin3", torch.tensor(float(hp.get("q0_lin3", 0.02)), dtype=torch.float32))
        self.log_lam_as_v71 = nn.Parameter(torch.tensor(math.log(6.5)))
        self.log_plat_all = nn.Parameter(torch.tensor(-3.5))

    def _estimate_scene_s2(self, H5, AS=None):
        B, A, T, _ = H5.shape
        xy = H5[..., :2].double()
        ok = H5[..., 2].float() > 0.5
        n_ok = ok.sum(dim=-1)

        has5 = (n_ok == 5)
        c3 = torch.tensor([-1.0, 2.0, 0.0, -2.0, 1.0], device=xy.device, dtype=torch.float64) / math.sqrt(10.0)
        c4 = torch.tensor([1.0, -4.0, 6.0, -4.0, 1.0], device=xy.device, dtype=torch.float64) / math.sqrt(70.0)
        r3 = torch.einsum("batc,t->bac", xy, c3).pow(2).sum(-1)
        r4 = torch.einsum("batc,t->bac", xy, c4).pow(2).sum(-1)
        s2_a = (r3 + r4) / 4.0
        w5 = has5.double()
        s2_ols_raw = (s2_a.clamp(max=2.5) * w5).sum(dim=1) / w5.sum(dim=1).clamp(min=1.0)
        tau_val = float(self.tau.clamp(min=0.015).item())
        act_ols = (w5.sum(dim=1) > 0.5) & (s2_ols_raw > tau_val)
        s2_ols = (s2_ols_raw - tau_val).clamp(min=0.0)

        u_all = H5[..., 3:5].double()
        un = u_all.norm(dim=-1, keepdim=True)
        def_u = torch.zeros_like(u_all); def_u[..., 0] = 1.0
        u = torch.where(un > 0.25, u_all / un.clamp(min=1e-8), def_u)
        ok_p = ok[:, :, 1:] & ok[:, :, :-1]
        is_veh = (AS[..., 1] > 1.5).unsqueeze(-1) if AS is not None else torch.ones((B, A, 1), dtype=torch.bool, device=xy.device)
        val_ls = ok_p & ((u[:, :, 1:] * u[:, :, :-1]).sum(-1) > 0.80) & is_veh
        um = u[:, :, 1:] + u[:, :, :-1]
        um = um / um.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        nm = torch.stack([-um[..., 1], um[..., 0]], dim=-1)
        lat = ((xy[:, :, 1:] - xy[:, :, :-1]) * nm).sum(-1)
        nd_ls = val_ls.sum((1, 2))
        S_ls = torch.where(nd_ls > 0, torch.where(val_ls, (lat ** 2) / 2.0, 0.0).sum((1, 2)) / nd_ls.clamp(min=1).double(), torch.zeros(B, dtype=torch.float64, device=xy.device))
        act_ls = (nd_ls > 0) & (S_ls > float(self.tau_ls.item()))
        s2_ls = (S_ls - float(self.q0_ls.item())).clamp(min=0.0)

        ok3 = ok[:, :, 4] & ok[:, :, 3] & ok[:, :, 2]
        is_veh2 = (AS[..., 1] > 1.5) if AS is not None else torch.ones((B, A), dtype=torch.bool, device=xy.device)
        val_l3 = ok3 & ((u[:, :, 4] * u[:, :, 2]).sum(-1) > 0.88) & is_veh2
        um3 = u[:, :, 4] + u[:, :, 2]
        um3 = um3 / um3.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        d2_lon = ((xy[:, :, 4] - 2.0 * xy[:, :, 3] + xy[:, :, 2]) * um3).sum(-1)
        nd_l3 = val_l3.sum(1)
        S_l3 = torch.where(nd_l3 > 0, torch.where(val_l3, (d2_lon ** 2) / 6.0, 0.0).sum(1) / nd_l3.clamp(min=1).double(), torch.zeros(B, dtype=torch.float64, device=xy.device))
        act_l3 = (w5.sum(dim=1) <= 0.5) & (nd_l3 > 0) & (S_l3 > float(self.tau_lin3.item()))
        s2_l3 = (S_l3 - float(self.q0_lin3.item())).clamp(min=0.0)

        active = act_ols | act_ls | act_l3
        w_o = w5.sum(dim=1) * 4.0
        w_l = nd_ls.double()
        s2_comb = torch.where((w_o + w_l) > 0, (w_o * s2_ols + w_l * s2_ls) / (w_o + w_l).clamp(min=1.0), s2_l3)
        s2_comb = torch.where(s2_comb > 0, s2_comb, s2_l3)
        s2_hat = torch.where(active, torch.where(act_ols & (w5.sum(dim=1) >= 2.0), s2_ols, s2_comb), torch.zeros(B, dtype=torch.float64, device=xy.device))
        return s2_hat.float()

    def _forward_fp32(self, H5, AS, Ln, LM):
        B, A, T, _ = H5.shape
        dev = H5.device
        xy = H5[..., :2].float()
        ok = H5[..., 2].float() > 0.5
        okf = ok.float()
        n_ok = okf.sum(dim=-1)
        s2_hat = self._estimate_scene_s2(H5, AS)
        is_noisy = (s2_hat > 0.0)

        if not bool(is_noisy.any()):
            return super()._forward_fp32(H5, AS, Ln, LM)

        p_mean = (xy * okf.unsqueeze(-1)).sum(dim=2) / n_ok.clamp(min=1.0).unsqueeze(-1)
        idx_t = torch.arange(T, device=dev).view(1, 1, T)
        t_first = torch.where(ok, idx_t, torch.full_like(idx_t, T)).min(dim=-1).values.clamp(0, T - 1)
        t_last = torch.where(ok, idx_t, torch.full_like(idx_t, -1)).max(dim=-1).values.clamp(0, T - 1)
        p_first = xy.gather(2, t_first[:, :, None, None].expand(B, A, 1, 2)).squeeze(2)
        p_last = xy.gather(2, t_last[:, :, None, None].expand(B, A, 1, 2)).squeeze(2)
        dt_span = ((t_last - t_first).float() * DT).clamp(min=DT)
        v_rough = (p_last - p_first) / dt_span.unsqueeze(-1)
        sp_rough = (v_rough.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()
        h_ch = H5[:, :, -1, 3:5].float()
        h_ch_n = (h_ch.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()
        u_agent = torch.where(
            h_ch_n > 0.2, h_ch / h_ch_n.clamp(min=1e-6),
            torch.where(sp_rough > 1.0, v_rough / sp_rough.clamp(min=1e-6),
                        torch.tensor([1.0, 0.0], device=dev).view(1, 1, 2).expand(B, A, 2))
        )
        u_ego = torch.tensor([1.0, 0.0], device=dev).view(1, 1, 2).expand(B, 1, 2)
        u_agent = torch.cat([u_ego, u_agent[:, 1:]], dim=1)

        K_L = Ln.shape[1]
        l_pts = Ln[:, :, ::2, :2].float().reshape(B, K_L * 5, 2)
        l_dir = Ln[:, :, ::2, 2:4].float().reshape(B, K_L * 5, 2)
        l_tan = l_dir / (l_dir.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt()
        l_ok = LM.unsqueeze(-1).expand(B, K_L, 5).reshape(B, K_L * 5)
        diff_al = p_mean[:, :, None, :] - l_pts[:, None, :, :]
        dist2 = diff_al.pow(2).sum(dim=-1)
        cos_a = (u_agent[:, :, None, :] * l_tan[:, None, :, :]).sum(dim=-1)
        score = (dist2 + 6.0 * (1.0 - cos_a)).masked_fill(~l_ok[:, None, :], 1e6)
        best_p = score.argmin(dim=-1)

        c_a = l_pts.gather(1, best_p[:, :, None].expand(B, A, 2))
        tau_a = l_tan.gather(1, best_p[:, :, None].expand(B, A, 2))
        d_min = (dist2.gather(2, best_p.unsqueeze(-1)).squeeze(-1).clamp(min=0.0) + 1e-6).sqrt()
        cos_min = cos_a.gather(2, best_p.unsqueeze(-1)).squeeze(-1)
        has_lane = l_ok.any(dim=-1, keepdim=True)
        gamma_a = torch.sigmoid((3.5 - d_min) / 0.65) * (cos_min > 0.45).float() * has_lane.float()
        tau_use = torch.where(gamma_a.unsqueeze(-1) > 0.15, tau_a, u_agent)
        tau_use = tau_use / (tau_use.pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
        nor_use = torch.stack([-tau_use[..., 1], tau_use[..., 0]], dim=-1)

        anchor_a = torch.where(gamma_a.unsqueeze(-1) > 0.15, c_a, p_mean)
        rel_xy = (xy - anchor_a.unsqueeze(2)) * okf.unsqueeze(-1)
        s_obs = (rel_xy * tau_use.unsqueeze(2)).sum(dim=-1)
        d_obs = (rel_xy * nor_use.unsqueeze(2)).sum(dim=-1)

        s2_scale = (s2_hat / 0.36).clamp(0.0, 2.5).view(B, 1)
        lam_vs = self.log_lam_vs.exp().clamp(0.05, 4.0) * (0.3 + 0.7 * s2_scale)
        lam_as_base = self.log_lam_as_v71.exp().clamp(1.0, 40.0)
        lam_as = torch.where(n_ok <= 3.5, lam_as_base * 16.0, lam_as_base) * (0.4 + 0.6 * s2_scale)

        X3 = self.X3
        XtWX3 = torch.einsum("bat,ti,tj->baij", okf, X3, X3)
        reg3 = torch.zeros_like(XtWX3)
        reg3[..., 0, 0] = 1e-4
        reg3[..., 1, 1] = lam_vs
        reg3[..., 2, 2] = lam_as
        rhs3 = torch.einsum("bat,ti,bat->bai", okf, X3, s_obs)
        beta_s = torch.linalg.solve(XtWX3 + reg3, rhs3.unsqueeze(-1)).squeeze(-1)

        lam_d0 = self.log_lam_d0.exp().clamp(0.1, 15.0) * gamma_a * s2_scale
        lam_vd = self.log_lam_vd.exp().clamp(0.3, 25.0) * (0.25 + 0.75 * gamma_a) * s2_scale
        X2 = self.X2
        XtWX2 = torch.einsum("bat,ti,tj->baij", okf, X2, X2)
        reg2 = torch.zeros_like(XtWX2)
        reg2[..., 0, 0] = lam_d0 + 1e-4
        reg2[..., 1, 1] = lam_vd + 1e-3
        rhs2 = torch.einsum("bat,ti,bat->bai", okf, X2, d_obs)
        beta_d = torch.linalg.solve(XtWX2 + reg2, rhs2.unsqueeze(-1)).squeeze(-1)

        nb_rel = p_mean[:, 1:] - p_mean[:, 0:1]
        nb_lon = (nb_rel * tau_use[:, 0:1]).sum(dim=-1)
        nb_lat = (nb_rel * nor_use[:, 0:1]).sum(dim=-1).abs()
        nb_cos = (tau_use[:, 1:] * tau_use[:, 0:1]).sum(dim=-1)
        nb_ok_plat = (n_ok[:, 1:] >= 4.0) & (nb_lat < 4.0) & (nb_lon > -25.0) & (nb_lon < 45.0) & (nb_cos > 0.75)
        nb_vs = beta_s[:, 1:, 1].clamp(0.0, 28.0)
        w_plat = nb_ok_plat.float() * torch.exp(-nb_lon.abs() / 22.0)
        has_plat = w_plat.sum(dim=1) > 0.1
        v_plat = (nb_vs * w_plat).sum(dim=1) / w_plat.sum(dim=1).clamp(min=1e-4)
        nf_ego = n_ok[:, 0]
        short_w = torch.where(nf_ego <= 2.5, 0.58, torch.where(nf_ego <= 3.5, 0.36, 0.14))
        alpha_p = torch.sigmoid(self.log_plat_all) * short_w * has_plat.float() * is_noisy.float()
        vs_raw = beta_s[:, 0, 1].clamp(min=0.0)
        vs_ego_fused = (1.0 - alpha_p) * vs_raw + alpha_p * v_plat
        t_vals = torch.tensor([-2.0, -1.5, -1.0, -0.5, 0.0], device=dev)
        t_bar = (okf[:, 0] * t_vals[None, :]).sum(-1) / nf_ego.clamp(min=1.0)
        s0_adj = beta_s[:, 0, 0] - t_bar * (vs_ego_fused - beta_s[:, 0, 1])
        beta_s = torch.cat([
            torch.stack([s0_adj, vs_ego_fused, beta_s[:, 0, 2]], dim=-1).unsqueeze(1),
            beta_s[:, 1:]
        ], dim=1)

        s_hat = torch.einsum("ti,bai->bat", X3, beta_s)
        d_hat = torch.einsum("ti,bai->bat", X2, beta_d)
        xy_fr = anchor_a.unsqueeze(2) + s_hat.unsqueeze(-1) * tau_use.unsqueeze(2) + d_hat.unsqueeze(-1) * nor_use.unsqueeze(2)
        xy_fr = torch.where(ok.unsqueeze(-1), xy_fr, torch.zeros_like(xy_fr))

        noisy_m = is_noisy.view(B, 1, 1, 1)
        xy_out = torch.where(noisy_m, xy_fr, xy)
        H_out = H5.float().clone()
        H_out[..., :2] = xy_out
        loc_est = torch.where(is_noisy.unsqueeze(-1), xy_fr[:, 0, -1, :], xy[:, 0, -1, :])

        inv_par = 1.0 / (n_ok.clamp(min=1.0) * 0.4 + 0.2)
        inv_perp = 1.0 / (n_ok.clamp(min=1.0) * 0.6 + lam_d0 + 0.2)
        sig_par = (s2_hat.view(B, 1).detach() * inv_par + 1e-6).sqrt()
        sig_perp = (s2_hat.view(B, 1).detach() * inv_perp + 1e-6).sqrt()
        frenet_feat_n = torch.stack([
            (beta_d[..., 0] / 3.0).clamp(-3.0, 3.0),
            (beta_s[..., 1] / 12.0).clamp(-3.0, 3.0),
            (beta_d[..., 1] / 4.0).clamp(-3.0, 3.0),
            (beta_s[..., 2] / 5.0).clamp(-3.0, 3.0),
            gamma_a,
            (sig_par / 0.8).clamp(0.0, 3.0),
            (sig_perp / 0.8).clamp(0.0, 3.0),
            is_noisy.float().view(B, 1).expand(B, A),
        ], dim=-1) * (n_ok > 0.5).float().unsqueeze(-1)

        if bool((~is_noisy).any()):
            _, _, ff_clean, _, _ = super()._forward_fp32(H5, AS, Ln, LM)
            frenet_feat = torch.where(is_noisy.view(B, 1, 1), frenet_feat_n, ff_clean)
        else:
            frenet_feat = frenet_feat_n

        v_ag_vec = beta_s[..., 1:2] * tau_use + beta_d[..., 1:2] * nor_use
        v_raw = ols5_velocity_gpu(H5.float().reshape(B * A, T, 5)).view(B, A, 2)
        v_ag_out = torch.where(is_noisy.view(B, 1, 1), v_ag_vec, v_raw)
        return H_out, loc_est, frenet_feat, v_ag_out, s2_hat


class OriginCorrection(nn.Module):
    def __init__(self, D, heads=4, drop=0.08):
        super().__init__()
        self.ego_in = nn.Sequential(nn.Linear(5 * 5 + 8 + 8 + 6 + 2, D), nn.SiLU(), nn.Linear(D, D))
        self.ln_in = nn.Sequential(nn.Linear(10 * 4 + 10, D), nn.SiLU(), nn.Linear(D, D))
        self.nb_in = nn.Sequential(nn.Linear(5 * 5 + 8, D), nn.SiLU(), nn.Linear(D, D))
        self.cross = nn.MultiheadAttention(D, heads, dropout=drop, batch_first=True)
        self.norm_q = nn.LayerNorm(D)
        self.norm_kv = nn.LayerNorm(D)
        self.out_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, 4))
        nn.init.zeros_(self.out_head[-1].weight)
        nn.init.zeros_(self.out_head[-1].bias)

    def forward(self, H_w, Ln_w, LF, LM, ME_w, MEF, MEM, LX, frenet_feat, s2_hat, gate_noise):
        B, A, T, _ = H_w.shape
        dev = H_w.device
        dt = self.ego_in[0].weight.dtype
        gn = gate_noise.float()
        if not bool((gn > 1e-4).any()):
            z2 = torch.zeros((B, 2), device=dev, dtype=torch.float32)
            return z2, z2

        h0 = unit_heading(H_w[:, 0, -1, 3:5].float())
        n0 = torch.stack([-h0[:, 1], h0[:, 0]], dim=-1)
        map_lm6 = extract_static_map_landmarks6(ME_w, MEF, MEM, LX, LM, h0)
        e_hist = (H_w[:, 0].float() / torch.tensor([10., 10., 1., 1., 1.], device=dev)).flatten(1)
        nf_e = (H_w[:, 0, :, 2] > 0.5).float().sum(-1, keepdim=True) / 5.0
        nb_ok = (H_w[:, 1:, -1, 2] > 0.5).float()
        nb_p = H_w[:, 1:, -1, :2].float()
        nb_d = (nb_p.pow(2).sum(-1) + 1e-4).sqrt()
        w_nb = nb_ok * torch.exp(-nb_d / 20.0)
        w_sum = w_nb.sum(-1, keepdim=True).clamp(min=1e-4)
        nb_v_par = (frenet_feat[:, 1:, 1] * w_nb).sum(-1, keepdim=True) / w_sum
        nb_v_lat = (frenet_feat[:, 1:, 2] * w_nb).sum(-1, keepdim=True) / w_sum
        nb_cnt = (nb_ok.sum(-1, keepdim=True) / 10.0).clamp(max=2.0)
        ln_d = torch.where(LM, (Ln_w[:, :, 4, :2].float().pow(2).sum(-1) + 1e-4).sqrt(), torch.full_like(LM, 50.0, dtype=torch.float32)).min(dim=1).values.unsqueeze(-1) / 10.0
        extra8 = torch.cat([nf_e, nb_v_par, nb_v_lat, nb_cnt, ln_d, torch.log1p(s2_hat[:, None] / 0.05), gn[:, None], (s2_hat[:, None] / 0.36).clamp(max=2.5)], dim=-1)
        q = self.ego_in(torch.cat([e_hist, frenet_feat[:, 0], extra8, map_lm6, h0], dim=-1).to(dt)).unsqueeze(1)

        K_l = min(16, Ln_w.shape[1])
        d_l = torch.where(LM, (Ln_w[:, :, 4, :2].float().pow(2).sum(-1) + 1e-4).sqrt(), torch.full_like(LM, 1e6, dtype=torch.float32))
        _, il = d_l.topk(K_l, dim=1, largest=False)
        ln_k = Ln_w.gather(1, il[:, :, None, None].expand(B, K_l, 10, 4)).float()
        lf_k = LF.gather(1, il[:, :, None].expand(B, K_l, LF.shape[-1])).float()
        lm_k = LM.gather(1, il)
        ln_flat = torch.cat([(ln_k[..., :2] / 20.0).reshape(B, K_l, 20), ln_k[..., 2:4].reshape(B, K_l, 20), lf_k[:, :, :10]], dim=-1).to(dt)
        k_ln = self.ln_in(ln_flat)

        K_n = min(12, A - 1)
        d_n = torch.where(H_w[:, 1:, -1, 2] > 0.5, nb_d, torch.full_like(nb_d, 1e6))
        _, inb = d_n.topk(K_n, dim=1, largest=False)
        hn_k = H_w[:, 1:].gather(1, inb[:, :, None, None].expand(B, K_n, T, 5)).float()
        fn_k = frenet_feat[:, 1:].gather(1, inb[:, :, None].expand(B, K_n, 8)).float()
        nm_k = (hn_k[:, :, -1, 2] > 0.5)
        nb_flat = torch.cat([(hn_k / torch.tensor([20., 20., 1., 1., 1.], device=dev)).reshape(B, K_n, 25), fn_k], dim=-1).to(dt)
        k_nb = self.nb_in(nb_flat)

        kv = torch.cat([k_ln, k_nb], dim=1)
        kv_valid = torch.cat([lm_k, nm_k], dim=1)
        has_any = kv_valid.any(dim=1, keepdim=True)
        kpm = ~torch.where(has_any, kv_valid, torch.ones_like(kv_valid))
        h_att, _ = self.cross(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv), key_padding_mask=kpm, need_weights=False)
        out = self.out_head((q + h_att).squeeze(1)).float()
        ds = gn * torch.tanh(out[:, 0] / 1.40) * 1.40
        dd = gn * torch.tanh(out[:, 1] / 1.00) * 1.00
        dvs = gn * torch.tanh(out[:, 2] / 2.50) * 2.50
        dvd = gn * torch.tanh(out[:, 3] / 1.20) * 1.20
        d_loc = ds[:, None] * h0 + dd[:, None] * n0
        d_vel = dvs[:, None] * h0 + dvd[:, None] * n0
        return d_loc, d_vel


class GatedTokenResidual(nn.Module):
    def __init__(self, D, heads=8, drop=0.08):
        super().__init__()
        self.blk = RelValueCrossBlock(D, heads, c_rel=6, drop=drop, drop_path=0.0)
        self.out_proj = nn.Sequential(nn.LayerNorm(D + 2), nn.Linear(D + 2, D), nn.SiLU(), nn.Linear(D, D))
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

    def forward(self, x, pos, hd, val, s2_hat, gate_noise):
        gn = gate_noise.float()
        if not bool((gn > 1e-4).any()):
            return x
        B, L, D = x.shape
        dt = x.dtype
        rel6 = se2_rel_features(pos, hd, pos, hd).to(dt)
        xh = self.blk(x, x, rel6, val)
        nl = torch.stack([torch.log1p(s2_hat / 0.05), gn], dim=-1)[:, None, :].expand(B, L, 2).to(dt)
        return x + gn.to(dt)[:, None, None] * self.out_proj(torch.cat([xh - x, nl], dim=-1))


class GatedVelocityResidual(nn.Module):
    def __init__(self, D, heads=8, drop=0.08):
        super().__init__()
        self.t_emb = SinusoidalTimeEmbed(D)
        self.traj_enc = nn.Sequential(nn.Linear(FUT * 2 + 4, D), nn.SiLU(), nn.Linear(D, D))
        self.cross_sc = RelValueCrossBlock(D, heads, c_rel=6, drop=drop, drop_path=0.0)
        self.self_m = RelValueCrossBlock(D, min(heads, 4), c_rel=6, drop=drop, drop_path=0.0)
        self.vel_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.SiLU(), nn.Linear(D, FUT * 2))
        nn.init.zeros_(self.vel_head[-1].weight)
        nn.init.zeros_(self.vel_head[-1].bias)
        self.dq_head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D))
        nn.init.zeros_(self.dq_head[-1].weight)
        nn.init.zeros_(self.dq_head[-1].bias)

    def forward(self, Y_tau, tau, q_mode, scene_tok, scene_pos, scene_head, scene_valid, s2_hat, gate_noise):
        gn = gate_noise.float()
        if not bool((gn > 1e-4).any()):
            return torch.zeros_like(Y_tau), torch.zeros_like(q_mode)
        B, M, _, _ = Y_tau.shape
        dev = Y_tau.device
        dt = scene_tok.dtype
        p_end = Y_tau[:, :, -1, :].float()
        d_end = p_end - Y_tau[:, :, -3, :].float()
        dn = (d_end.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt()
        h_end = torch.where(dn > 0.2, d_end / dn, torch.tensor([1.0, 0.0], device=dev).view(1, 1, 2).expand(B, M, 2))
        nl = torch.stack([torch.log1p(s2_hat / 0.05), gn, tau, 1.0 - tau], dim=-1)[:, None, :].expand(B, M, 4)
        q = q_mode + self.t_emb(tau).to(dt).unsqueeze(1) + self.traj_enc(torch.cat([Y_tau.float().reshape(B, M, FUT * 2) / 20.0, nl], dim=-1).to(dt))
        rel_sc = se2_rel_features(p_end, h_end, scene_pos, scene_head).to(dt)
        q = self.cross_sc(q, scene_tok, rel_sc, scene_valid)
        rel_mm = se2_rel_features(p_end, h_end, p_end, h_end).to(dt)
        q = self.self_m(q, q, rel_mm, torch.ones((B, M), dtype=torch.bool, device=dev))
        dv = gn[:, None, None, None] * (torch.tanh(self.vel_head(q).float().view(B, M, FUT, 2) / 5.0) * 5.0)
        dq = gn.to(dt)[:, None, None] * self.dq_head(q)
        return dv, dq


class GatedEndpointResidual(nn.Module):
    def __init__(self, D, heads=4, drop=0.08):
        super().__init__()
        self.slot_emb = nn.Embedding(5, D)
        self.in_proj = nn.Sequential(nn.Linear(FUT * 2 + 12, D), nn.SiLU(), nn.Linear(D, D))
        self.self_m = RelValueCrossBlock(D, heads, c_rel=6, drop=drop, drop_path=0.0)
        self.anc0_head = nn.Sequential(nn.LayerNorm(D + 10), nn.Linear(D + 10, D), nn.SiLU(), nn.Dropout(drop), nn.Linear(D, FUT * 2))
        nn.init.zeros_(self.anc0_head[-1].weight); nn.init.zeros_(self.anc0_head[-1].bias)
        self.sec4_kin = nn.Sequential(nn.LayerNorm(D * 2 + 11), nn.Linear(D * 2 + 11, D), nn.SiLU(), nn.Dropout(drop), nn.Linear(D, 5))
        nn.init.zeros_(self.sec4_kin[-1].weight); nn.init.zeros_(self.sec4_kin[-1].bias)
        self.sec4_curve = nn.Sequential(nn.LayerNorm(D * 2 + 11), nn.Linear(D * 2 + 11, D), nn.SiLU(), nn.Dropout(drop), nn.Linear(D, FUT * 2))
        nn.init.zeros_(self.sec4_curve[-1].weight); nn.init.zeros_(self.sec4_curve[-1].bias)
        self.dq_proj = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D))
        nn.init.zeros_(self.dq_proj[-1].weight); nn.init.zeros_(self.dq_proj[-1].bias)
        self.dlogit = nn.Sequential(nn.LayerNorm(D + 10), nn.Linear(D + 10, D // 2), nn.SiLU(), nn.Linear(D // 2, 1))
        nn.init.zeros_(self.dlogit[-1].weight); nn.init.zeros_(self.dlogit[-1].bias)

    def forward(self, Y5_w, q_end, z_prior, frenet_ego8, s2_hat, gate_noise):
        gn = gate_noise.float()
        if not bool((gn > 1e-4).any()):
            return Y5_w, q_end, torch.zeros_like(z_prior)
        B = Y5_w.shape[0]
        dev = Y5_w.device
        dt = q_end.dtype
        ord0 = z_prior.argsort(dim=1, descending=True)
        inv_ord = ord0.argsort(dim=1)
        Y_s = Y5_w.gather(1, ord0[:, :, None, None].expand(B, 5, FUT, 2)).float()
        Q_s = q_end.gather(1, ord0[:, :, None].expand(B, 5, q_end.shape[-1]))

        ctx10 = torch.cat([frenet_ego8.float(), torch.log1p(s2_hat[:, None] / 0.05), gn[:, None]], dim=-1)
        d0 = (Y_s - Y_s[:, 0:1]).norm(dim=-1)
        st2 = torch.stack([d0.mean(-1) / 10.0, d0[..., -1] / 20.0], dim=-1)
        q = Q_s + self.slot_emb(torch.arange(5, device=dev))[None, :, :] + self.in_proj(
            torch.cat([Y_s.reshape(B, 5, FUT * 2) / 18.0, ctx10[:, None, :].expand(B, 5, 10), st2], dim=-1).to(dt)
        )
        p_end = Y_s[:, :, -1, :]
        h_e = torch.tensor([1.0, 0.0], device=dev).view(1, 1, 2).expand(B, 5, 2)
        rel_mm = se2_rel_features(p_end, h_e, p_end, h_e).to(dt)
        q = self.self_m(q, q, rel_mm, torch.ones((B, 5), dtype=torch.bool, device=dev))

        p_s = F.softmax(z_prior.gather(1, ord0), dim=-1)
        y_wmean = (Y_s * p_s[:, :, None, None]).sum(dim=1)
        dy0_raw = torch.tanh(self.anc0_head(torch.cat([q[:, 0], ctx10.to(dt)], dim=-1)).float().view(B, FUT, 2) / 3.2) * 3.2
        dy0 = gn[:, None, None] * (dy0_raw + 0.15 * (y_wmean - Y_s[:, 0]))

        q0_exp = q[:, 0:1].expand(B, 4, -1)
        s_idx = (torch.arange(1, 5, device=dev, dtype=dt).view(1, 4, 1).expand(B, 4, 1) / 4.0)
        c4_in = torch.cat([q[:, 1:], q0_exp, ctx10[:, None, :].expand(B, 4, 10).to(dt), s_idx], dim=-1)
        kin5 = self.sec4_kin(c4_in).float()
        tt = (torch.arange(1, FUT + 1, device=dev, dtype=torch.float32) * DT).view(1, 1, FUT)
        t_eff = tt / (1.0 + 0.06 * tt)
        dx_k = torch.tanh(kin5[..., 0:1] / 1.8) * 1.8 + (torch.tanh(kin5[..., 2:3] / 2.2) * 2.2) * t_eff + 0.5 * (torch.tanh(kin5[..., 4:5] / 0.8) * 0.8) * (t_eff ** 2) * 0.35
        dy_k = torch.tanh(kin5[..., 1:2] / 1.0) * 1.0 + (torch.tanh(kin5[..., 3:4] / 0.8) * 0.8) * t_eff
        c4 = torch.tanh(self.sec4_curve(c4_in).float().view(B, 4, FUT, 2) / 2.2) * 2.2
        dy4 = gn[:, None, None, None] * torch.stack([dx_k + c4[..., 0], dy_k + c4[..., 1]], dim=-1)

        Y_s_new = Y_s + torch.cat([dy0.unsqueeze(1), dy4], dim=1)
        Q_s_new = Q_s + gn.to(dt)[:, None, None] * self.dq_proj(q - Q_s)
        dz_s = gn[:, None] * self.dlogit(torch.cat([Q_s_new, ctx10[:, None, :].expand(B, 5, 10).to(dt)], dim=-1)).float().squeeze(-1)

        Y_out = Y_s_new.gather(1, inv_ord[:, :, None, None].expand(B, 5, FUT, 2))
        Q_out = Q_s_new.gather(1, inv_ord[:, :, None].expand(B, 5, q_end.shape[-1]))
        dz_out = dz_s.gather(1, inv_ord)
        return Y_out, Q_out, dz_out


class UrbanUNFURL(UrbanBackbone):
    def __init__(self, hp, D=160, L_enc=3, heads=8, drop=0.12, drop_path=0.20,
                 flow_steps_train=2, flow_steps_eval=4, prob_loss="boltzmann"):
        super().__init__(hp, D=D, L_enc=L_enc, heads=heads, drop=drop, drop_path=drop_path,
                         flow_steps_train=flow_steps_train, flow_steps_eval=flow_steps_eval, prob_loss=prob_loss)
        self.denoiser = LaneFrameSmoother(hp)
        self.neural_loc = OriginCorrection(D, heads=4, drop=0.08)
        self.tok_denoise_v71 = GatedTokenResidual(D, heads=heads, drop=0.08)
        self.flow_vf_noisy = GatedVelocityResidual(D, heads=heads, drop=0.08)
        self.ep_cover_v71 = GatedEndpointResidual(D, heads=4, drop=0.08)

    def v71_trainable_module_names(self):
        return ("denoiser", "neural_loc", "tok_denoise_v71", "flow_vf_noisy", "ep_cover_v71")

    def freeze_clean_backbone(self):
        prefs = self.v71_trainable_module_names()
        n_tr, n_fr = 0, 0
        for name, p in self.named_parameters():
            if any(name == pr or name.startswith(pr + ".") for pr in prefs) and (not name.startswith("denoiser.") or name == "denoiser.log_lam_as_v71"):
                p.requires_grad_(True)
                n_tr += p.numel()
            else:
                p.requires_grad_(False)
                n_fr += p.numel()
        return n_tr, n_fr

    def set_phase2_train_mode(self):
        self.eval()
        for pref in self.v71_trainable_module_names():
            mod = getattr(self, pref, None)
            if mod is not None:
                mod.train()

    def encode_scene(self, H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME, MEF, MEM, LX):
        B = H5.shape[0]
        dev = H5.device
        dt = self.mode_queries.dtype

        H_fr, loc_rts, frenet_feat, v_fr_ag, s2_hat = self.denoiser(H5, AS, Ln, LM)
        gate_noise = torch.tanh((s2_hat / 0.04).clamp(min=0.0))
        has_noisy = bool((gate_noise > 1e-4).any())

        if not has_noisy:
            enc = super().encode_scene(H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME, MEF, MEM, LX)
            enc["loc_rts"] = enc["loc_est"]
            enc["v_ego_ref"] = v_fr_ag[:, 0, :]
            enc["gate_noise"] = gate_noise
            enc["frenet_feat"] = frenet_feat
            return enc

        ok_h = H_fr[..., 2] > 0.5
        H_w = H_fr.clone()
        H_w[..., :2] = torch.where(ok_h.unsqueeze(-1), H_fr[..., :2] - loc_rts[:, None, None, :], torch.zeros_like(H_fr[..., :2]))
        L_w = Ln.float().clone()
        L_w[..., :2] = torch.where(LM[:, :, None, None], L_w[..., :2] - loc_rts[:, None, None, :], torch.zeros_like(L_w[..., :2]))
        O_w = O.float().clone()
        O_w[..., :2] = torch.where(OM[:, :, None], O_w[..., :2] - loc_rts[:, None, :], torch.zeros_like(O_w[..., :2]))
        ME_w = None
        if ME is not None:
            ME_w = ME.float().clone()
            ME_w[..., :2] = torch.where(MEM[:, :, None, None], ME_w[..., :2] - loc_rts[:, None, None, :], torch.zeros_like(ME_w[..., :2]))

        d_loc, d_vel = self.neural_loc(H_w, L_w, LF, LM, ME_w, MEF, MEM, LX, frenet_feat, s2_hat, gate_noise)
        loc_est = loc_rts + d_loc
        d_loc_d = d_loc.detach()
        H_w = H_w.clone()
        H_w[..., :2] = torch.where(ok_h.unsqueeze(-1), H_w[..., :2] - d_loc_d[:, None, None, :], torch.zeros_like(H_w[..., :2]))
        L_w = L_w.clone()
        L_w[..., :2] = torch.where(LM[:, :, None, None], L_w[..., :2] - d_loc_d[:, None, None, :], torch.zeros_like(L_w[..., :2]))
        O_w = O_w.clone()
        O_w[..., :2] = torch.where(OM[:, :, None], O_w[..., :2] - d_loc_d[:, None, :], torch.zeros_like(O_w[..., :2]))
        if ME_w is not None:
            ME_w = ME_w.clone()
            ME_w[..., :2] = torch.where(MEM[:, :, None, None], ME_w[..., :2] - d_loc_d[:, None, None, :], torch.zeros_like(ME_w[..., :2]))
        v_fr_ag = v_fr_ag.clone()
        v_fr_ag[:, 0, :] = v_fr_ag[:, 0, :] + d_vel

        ag_pos = H_w[:, :, -1, :2]
        ag_valid = ok_h[:, :, -1].clone(); ag_valid[:, 0] = True
        ag_head = unit_heading(H_w[:, :, -1, 3:5])
        H_w_det = H_w.detach()
        state_w = compute_state_gpu(H_w_det)
        noise_lvl = (s2_hat.detach().clamp(0.0, 2.0) + 1e-6).sqrt()
        ag_tok, _, _ = self.ag_enc(H_w_det.to(dt), AS.to(dt), state_w.to(dt), v_fr_ag.detach().to(dt), noise_lvl.to(dt))
        ag_tok = ag_tok + self.frenet_proj(frenet_feat.to(dt)) + self.tok_type.weight[0].view(1, 1, -1)

        ln_tok, ln_pos, ln_head = self.ln_enc(L_w.to(dt), LF.to(dt))
        if LX is not None:
            ln_tok = ln_tok + self.lx_proj((LX.float() / 5.0).clamp(-3.0, 3.0).to(dt))
        ln_tok = ln_tok + self.tok_type.weight[1].view(1, 1, -1)

        toks = [ag_tok, ln_tok]; poss = [ag_pos, ln_pos]; heads = [ag_head, ln_head]; valids = [ag_valid, LM]
        if ME_w is not None and ME_w.shape[1] > 0:
            me_mid = ME_w[:, :, 4, :2]
            me_dir = ME_w[:, :, -1, :2] - ME_w[:, :, 0, :2]
            me_head = unit_heading(me_dir)
            me_len = ((me_dir.pow(2).sum(dim=-1, keepdim=True) + 1e-6).sqrt() / 20.0).clamp(0.0, 4.0)
            me_in = torch.cat([(me_mid / 30.0).clamp(-4.0, 4.0), me_head, me_len, MEF[:, :, :10].float().clamp(-4.0, 4.0)], dim=-1).to(dt)
            me_tok = self.me_enc(me_in) + self.tok_type.weight[2].view(1, 1, -1)
            toks.append(me_tok); poss.append(me_mid); heads.append(me_head); valids.append(MEM)

        ob_oh = F.one_hot(OC.long().clamp(0, N_OCLS - 1), N_OCLS).float()
        ob_in = torch.cat([(O_w[..., :2] / 30.0).clamp(-4.0, 4.0), O_w[..., 2:6].clamp(-4.0, 4.0), ob_oh], dim=-1).to(dt)
        ob_tok = self.ob_enc(ob_in) + self.tok_type.weight[3].view(1, 1, -1)
        ob_head = torch.tensor([1.0, 0.0], device=dev).view(1, 1, 2).expand(B, O.shape[1], 2)
        toks.append(ob_tok); poss.append(O_w[..., :2]); heads.append(ob_head); valids.append(OM)

        x = torch.cat(toks, dim=1)
        pos = torch.cat(poss, dim=1)
        hd = torch.cat(heads, dim=1)
        val = torch.cat(valids, dim=1)

        rel_all = se2_rel_features(pos, hd, pos, hd).to(dt)
        for blk in self.enc_blks:
            x = blk(x, x, rel_all, val)
        x = self.tok_denoise_v71(x, pos, hd, val, s2_hat, gate_noise)

        K_A, K_L = H5.shape[1], Ln.shape[1]
        map_lm6 = extract_static_map_landmarks6(ME_w, MEF, MEM, LX, LM, torch.tensor([1.0, 0.0], device=dev).view(1, 2).expand(B, 2)) if ME_w is not None else torch.zeros((B, 6), device=dev)
        return {
            "x": x, "x_ag": x[:, :K_A], "x_ln": x[:, K_A:K_A + K_L],
            "pos": pos, "hd": hd, "val": val,
            "H_w": H_w, "L_w": L_w, "O_w": O_w, "ME_w": ME_w,
            "loc_est": loc_est, "loc_rts": loc_rts, "v_ego_ref": v_fr_ag[:, 0, :], "v_fr_ego": v_fr_ag,
            "s2_hat": s2_hat, "gate_noise": gate_noise, "frenet_feat": frenet_feat,
            "map_lm6": map_lm6,
        }

    def eval_total_vf(self, Y, tau, q_base, enc, LM, MEF, MEM, LX):
        v_clean, qm = self.flow_vf(
            Y, tau, q_base, enc["x"], enc["pos"], enc["hd"], enc["val"],
            enc["L_w"], LM, LX, enc["ME_w"], MEF, MEM, enc["s2_hat"]
        )
        dv_n, dq_n = self.flow_vf_noisy(
            Y, tau, q_base, enc["x"], enc["pos"], enc["hd"], enc["val"],
            enc["s2_hat"], enc["gate_noise"]
        )
        return v_clean + dv_n, qm + dq_n

    def integrate_flow_heun(self, Y0_w, q_base, enc, LM, MEF, MEM, LX, n_steps):
        B = Y0_w.shape[0]
        dev = Y0_w.device
        h = 1.0 / float(n_steps)
        Y = Y0_w
        qm = q_base
        for s in range(n_steps):
            tau1 = torch.full((B,), s * h, device=dev, dtype=torch.float32)
            v1, qm1 = self.eval_total_vf(Y, tau1, q_base, enc, LM, MEF, MEM, LX)
            Y_mid = Y + h * v1
            tau2 = torch.full((B,), (s + 1) * h, device=dev, dtype=torch.float32)
            v2, qm2 = self.eval_total_vf(Y_mid, tau2, q_base, enc, LM, MEF, MEM, LX)
            Y = Y + 0.5 * h * (v1 + v2)
            qm = 0.5 * (qm1 + qm2)
        return Y, qm

    def forward_full(self, H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME=None, MEF=None, MEM=None, LX=None,
                     n_flow_steps=None):
        enc = self.encode_scene(H5, AS, state, O, OC, OM, Ln, LF, LM, LE, ME, MEF, MEM, LX)
        Y0_w, q_base = self.decode_base_proposals(enc, LM, MEF, MEM, LX)
        n_steps = n_flow_steps if n_flow_steps is not None else (self.flow_steps_train if self.flow_vf_noisy.training else self.flow_steps_eval)
        Y1_w, q_end = self.integrate_flow_heun(Y0_w, q_base, enc, LM, MEF, MEM, LX, n_steps=n_steps)

        z_prior = self.prob_head(q_end, Y1_w, enc["map_lm6"]).float()
        if bool((enc["gate_noise"] > 1e-4).any()):
            Y1_w, q_end, dz_n = self.ep_cover_v71(Y1_w, q_end, z_prior, enc["frenet_feat"][:, 0], enc["s2_hat"], enc["gate_noise"])
            z_raw = self.prob_head(q_end, Y1_w, enc["map_lm6"]).float() + dz_n
        else:
            z_raw = z_prior
        logp = F.log_softmax(z_raw, dim=-1)

        order = logp.argsort(dim=1, descending=True)
        B = H5.shape[0]
        Y1_sorted_w = Y1_w.gather(1, order[:, :, None, None].expand(B, 5, FUT, 2))
        Y0_sorted_w = Y0_w.gather(1, order[:, :, None, None].expand(B, 5, FUT, 2))
        logp_sorted = logp.gather(1, order)

        loc_est = enc["loc_est"]
        pred = Y1_sorted_w + loc_est[:, None, None, :]
        pred0 = Y0_sorted_w + loc_est[:, None, None, :]

        p_w = logp_sorted.exp()
        d55 = ((pred[:, :, None] - pred[:, None, :]).pow(2).sum(dim=-1) + 1e-6).sqrt()
        mbr_r5 = ((d55.mean(-1) + 0.24 * d55[..., -1]) * p_w[:, None, :]).sum(dim=-1)
        nbr_rel = self.nbr_fut_head(enc["x_ag"][:, 1:]).float().view(B, H5.shape[1] - 1, FUT, 2)
        nbr_pred = nbr_rel + enc["H_w"][:, 1:, -1:, :2] + loc_est[:, None, None, :]

        return {
            "pred": pred, "pred0": pred0, "Y0_w": Y0_w, "Y1_w": Y1_w, "q_base": q_base,
            "logit": logp_sorted, "logit_unsorted": logp, "P_all": pred, "z_all": logp_sorted,
            "mbr_r5": mbr_r5, "loc_est": loc_est, "s2_hat": enc["s2_hat"],
            "nbr_pred": nbr_pred, "enc": enc,
        }


@torch.no_grad()
def predict_multiview(model, b, n_views=4, use_bf16=True):
    B = b["H5"].shape[0]
    dev = b["H5"].device
    ctx = amp_ctx(dev, use_bf16)
    views = [("id", 0.0, False)]
    if n_views >= 2:
        views.append(("mir", 0.0, True))
    if n_views >= 4:
        ang = 10.0 * math.pi / 180.0
        views.extend([("rot_p", ang, False), ("rot_m", -ang, False)])

    Y_views, P_views = [], []
    for v_idx, (_, ang, is_mir) in enumerate(views):
        bv = b
        if is_mir:
            bv = mirror_batch(bv, torch.ones(B, dtype=torch.bool, device=dev))
        if abs(ang) > 1e-6:
            bv = rotate_batch(bv, torch.full((B,), ang, device=dev, dtype=torch.float32))
        with ctx:
            ov = model.forward_full(*[bv[k] for k in MK])
        Yv = ov["pred"].float().clone()
        pv = ov["logit"].float().exp()
        if abs(ang) > 1e-6:
            c, s = math.cos(-ang), math.sin(-ang)
            Yv = torch.stack([c * Yv[..., 0] - s * Yv[..., 1], s * Yv[..., 0] + c * Yv[..., 1]], dim=-1)
        if is_mir:
            Yv[..., 1] = -Yv[..., 1]
        if v_idx == 0:
            Y_views.append(Yv); P_views.append(pv)
        else:
            Yv_al, pv_al = model.align_5modes_exact(Y_views[0], Yv, pv.unsqueeze(-1))
            Y_views.append(Yv_al); P_views.append(pv_al.squeeze(-1))

    Y_stack = torch.stack(Y_views, dim=0)
    Y5 = Y_stack.mean(dim=0)
    if len(Y_views) > 1:
        r_pre = ((Y_stack[:, :, 1:] - Y_stack[:, :, 0:1]).pow(2).sum(-1) + 1e-6).sqrt().mean(dim=0)
        diff_avg = Y5[:, 1:] - Y5[:, 0:1]
        r_avg = (diff_avg.pow(2).sum(-1) + 1e-6).sqrt()
        scale_v = (r_pre / r_avg.clamp(min=0.20)).clamp(1.0, 1.24).unsqueeze(-1)
        Y5 = torch.cat([Y5[:, 0:1], Y5[:, 0:1] + scale_v * diff_avg], dim=1)

    p5_avg = torch.stack(P_views, dim=0).mean(dim=0)
    p5_avg = p5_avg / p5_avg.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    logp5 = torch.log(p5_avg.clamp(min=1e-8))
    order = logp5.argsort(dim=1, descending=True)
    Y5 = Y5.gather(1, order[:, :, None, None].expand(B, 5, FUT, 2))
    logits5 = logp5.gather(1, order)
    d55 = (Y5[:, :, None] - Y5[:, None, :]).norm(dim=-1)
    mbr_r5 = ((d55.mean(-1) + 0.24 * d55[..., -1]) * logits5.exp()[:, None, :]).sum(dim=-1)
    return Y5, logits5, mbr_r5
