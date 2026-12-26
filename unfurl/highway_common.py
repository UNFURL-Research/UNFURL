"""Highway window construction, context fields and shared layers."""
import contextlib
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TH, TF, DS, DT, DT10 = 30, 50, 2, 0.2, 0.1
NH, NH10, NF = 16, 31, 25
HZN = [4, 9, 14, 19, 24]
K_LOC, K_FAR = 24, 24
K_TOT = K_LOC + K_FAR
N_EB72 = 72
N_SM80 = 112
SM_MIN = -16.0
C_SEAM = 12
PREF_STEP = 20
N_YBIN_PREF = 768
N_BINS88 = 88
HORIZON_REFERENCE = {
    "mixed": [0.34, 0.80, 1.23, 1.98, 2.75],
    "i80_to_us101": [0.36, 0.92, 1.40, 2.24, 3.21],
    "us101_to_i80": [0.35, 0.93, 1.37, 2.21, 3.18],
}


def lane_kernel_average(cnt_3n, vsum_3n, asum_3n, n_bins, bin_w, v_prior_ego):
    B = cnt_3n.shape[0]
    dev = cnt_3n.device
    c = cnt_3n.view(B * 3, 1, n_bins)
    vs = vsum_3n.view(B * 3, 1, n_bins)
    as_ = asum_3n.view(B * 3, 1, n_bins)

    d1 = torch.arange(-4, 5, device=dev, dtype=torch.float32)
    k1 = torch.exp(-0.5 * (d1 / 1.6) ** 2); k1 = (k1 / k1.sum()).view(1, 1, 9)
    d2 = torch.arange(-11, 12, device=dev, dtype=torch.float32)
    k2 = torch.exp(-0.5 * (d2 / 5.5) ** 2); k2 = (k2 / k2.sum()).view(1, 1, 23)

    c_loc = F.conv1d(c, k1, padding=4)
    v_loc = F.conv1d(vs, k1, padding=4)
    a_loc = F.conv1d(as_, k1, padding=4)

    c_far = F.conv1d(c, k2, padding=11)
    v_far = F.conv1d(vs, k2, padding=11)
    a_far = F.conv1d(as_, k2, padding=11)

    vp_ego = v_prior_ego.clamp(0.0, 38.0).view(B, 1, 1).expand(B, 3, 1).reshape(B * 3, 1, 1)
    corr_tot_c = c.sum(dim=-1, keepdim=True)
    corr_mean_v = torch.where(corr_tot_c > 0.5, vs.sum(dim=-1, keepdim=True) / corr_tot_c.clamp(min=1.0), vp_ego)
    v_cont = (v_far + 0.04 * corr_mean_v) / (c_far + 0.04)
    v_sph = (v_loc + 0.08 * v_cont) / (c_loc + 0.08)
    a_cont = a_far / (c_far + 0.12)
    a_sph = (a_loc + 0.10 * a_cont) / (c_loc + 0.10)
    oc_sph = torch.log1p(c_loc * 3.0) / 1.8
    return v_sph.view(B, 3 * n_bins), a_sph.view(B, 3 * n_bins), oc_sph.view(B, 3 * n_bins)


class NGSIMWindows:
    def __init__(self, data_dir, device, regime="mixed"):
        p = Path(data_dir)
        pos = [np.load(p / f"sess{i}_pos.npy") for i in range(6)]
        lane = [np.load(p / f"sess{i}_lane.npy") for i in range(6)]
        veh = [np.load(p / f"sess{i}_veh.npy") for i in range(6)]

        self.Fm = max(x.shape[0] for x in pos)
        self.Vm = max(x.shape[1] for x in pos)
        s_pos = np.full((6, self.Fm, self.Vm, 2), np.nan, dtype=np.float32)
        s_lane = np.zeros((6, self.Fm, self.Vm), dtype=np.int8)
        s_veh = np.zeros((6, self.Vm, 2), dtype=np.float32)
        for i in range(6):
            f, v = pos[i].shape[:2]
            s_pos[i, :f, :v] = pos[i]
            s_lane[i, :f, :v] = lane[i]
            s_veh[i, :v] = veh[i][:, 1:3]

        self.device = device
        self.s_pos = torch.from_numpy(s_pos).to(device)
        self.s_lane = torch.from_numpy(s_lane).to(device)
        self.s_veh = torch.from_numpy(s_veh).to(device)
        self.idx = {}
        for s in ("train", "dev"):
            A = np.load(p / f"index_{s}.npy")
            if regime == "i80_to_us101":
                keep = np.isin(A[:, 0], [0, 1, 2] if s == "train" else [3, 4, 5])
                A = A[keep]
            elif regime == "us101_to_i80":
                keep = np.isin(A[:, 0], [3, 4, 5] if s == "train" else [0, 1, 2])
                A = A[keep]
            gid = A[:, 0].astype(np.int32) * 100000 + A[:, 2].astype(np.int32)
            self.idx[s] = (
                torch.from_numpy(A[:, 0].astype(np.int64)).to(device),
                torch.from_numpy(A[:, 1].astype(np.int64)).to(device),
                torch.from_numpy(A[:, 2].astype(np.int64)).to(device),
                gid,
            )

        self.ar_h5 = torch.arange(-TH, 1, DS, device=device)
        self.ar_h10 = torch.arange(-TH, 1, 1, device=device)
        self.ar_f = torch.arange(DS, TF + 1, DS, device=device)

        dv_gid = self.idx["dev"][3]
        uv = np.unique(dv_gid)
        sel_v = np.random.RandomState(7).permutation(uv)[:max(1, len(uv) // 5)]
        msel = np.isin(dv_gid, sel_v)
        self.dev_sel = torch.as_tensor(np.where(msel)[0], device=device)
        self.dev_rest = torch.as_tensor(np.where(~msel)[0], device=device)

        n_bkt = (self.Fm // PREF_STEP) + 2
        pref = torch.zeros((6, n_bkt, N_YBIN_PREF, 5), dtype=torch.float32, device=device)
        with torch.no_grad():
            f_abs = (torch.arange(6, self.Fm, device=device, dtype=torch.long) // PREF_STEP + 1).clamp(1, n_bkt - 1)
            for si in range(6):
                ys = self.s_pos[si, :, :, 1]
                pc, p1, p6 = ys[6:], ys[5:-1], ys[:-6]
                okp = (~torch.isnan(pc)) & (~torch.isnan(p1)) & (~torch.isnan(p6))
                ybi = torch.floor(torch.nan_to_num(pc, nan=-1.0)).long()
                val_m = okp & (ybi >= 0) & (ybi < N_YBIN_PREF)
                if bool(val_m.any()):
                    b_grid = f_abs.unsqueeze(1).expand_as(pc)
                    flat_idx = (b_grid[val_m] * N_YBIN_PREF + ybi[val_m])
                    dv_v = ((pc[val_m] - p1[val_m]) / 0.1 - (pc[val_m] - p6[val_m]) / 0.6).clamp(-14.0, 14.0)
                    vals5 = torch.stack([
                        torch.ones_like(dv_v), dv_v, dv_v.abs(), (dv_v < -1.6).float(), (dv_v > 1.6).float()
                    ], dim=-1)
                    delta_tbl = torch.zeros((n_bkt * N_YBIN_PREF, 5), dtype=torch.float32, device=device)
                    delta_tbl.index_add_(0, flat_idx, vals5)
                    pref[si] = torch.cumsum(delta_tbl.view(n_bkt, N_YBIN_PREF, 5), dim=0)
        self.pref_seam = pref
        self.n_pref_bkt = n_bkt

    def n(self, split):
        return int(self.idx[split][0].shape[0])

    @torch.no_grad()
    def get(self, split, ids, with_nbr_fut=False):
        sess_arr, t_arr, tgt_arr, _ = self.idx[split]
        sb, tb, tg = sess_arr[ids], t_arr[ids], tgt_arr[ids]
        B = sb.shape[0]
        dev = self.device
        ar_b = torch.arange(B, device=dev)

        pos_all0 = self.s_pos[sb, tb]
        lane_all0 = self.s_lane[sb, tb].long()
        ok_all0 = ~torch.isnan(pos_all0[..., 0])
        p_ego0 = pos_all0[ar_b, tg]
        l_ego0 = lane_all0[ar_b, tg]

        ok_nb0 = ok_all0.clone()
        ok_nb0[ar_b, tg] = False

        dp0 = torch.nan_to_num(pos_all0 - p_ego0[:, None, :], nan=0.0)
        dx0, ds0 = dp0[..., 0], dp0[..., 1]

        iso_d = torch.hypot(dx0, ds0)
        d_loc, idx_loc = torch.where(ok_nb0 & (iso_d <= 100.0), iso_d, torch.full_like(iso_d, 1e6)).topk(K_LOC, dim=1, largest=False)
        ok_loc = d_loc < 1e5

        rem_nb = ok_nb0.clone()
        rem_nb.scatter_(1, idx_loc, False)
        has_l0 = (l_ego0[:, None] > 0) & (lane_all0 > 0)
        dl0 = torch.where(has_l0, lane_all0 - l_ego0[:, None], torch.round(dx0 / 3.7).long())
        aniso_d = torch.hypot(torch.where(ds0 >= 0.0, ds0 / 3.0, (-ds0) / 0.9), (dx0.abs() / 1.7) + dl0.abs().float() * 2.2)
        in_far = rem_nb & (ds0 >= -45.0) & (ds0 <= 175.0) & (dx0.abs() <= 16.0)
        d_far, idx_far = torch.where(in_far, aniso_d, torch.full_like(aniso_d, 1e6)).topk(K_FAR, dim=1, largest=False)
        ok_far = d_far < 1e5

        ag = torch.cat([tg.unsqueeze(1), idx_loc, idx_far], dim=1)
        ag_ok = torch.cat([torch.ones((B, 1), device=dev, dtype=torch.bool), ok_loc, ok_far], dim=1)

        t_h10 = tb[:, None] + self.ar_h10[None, :]
        H10_raw = self.s_pos[sb[:, None, None], t_h10[:, :, None], ag[:, None, :]]
        v_all10 = (~torch.isnan(H10_raw[..., 0])) & ag_ok[:, None, :]
        H_all10_rel = torch.nan_to_num(H10_raw - p_ego0[:, None, None, :], nan=0.0) * v_all10.unsqueeze(-1).float()

        H = torch.nan_to_num(H10_raw[:, ::2], nan=0.0) * v_all10[:, ::2].unsqueeze(-1).float()
        valid = v_all10[:, ::2]
        t_h5 = tb[:, None] + self.ar_h5[None, :]
        hlane = self.s_lane[sb[:, None, None], t_h5[:, :, None], ag[:, None, :]].long().clamp(0, 9) * valid.long()
        vmeta = self.s_veh[sb[:, None], ag] * ag_ok.unsqueeze(-1).float()
        site = (sb >= 3).float()
        vmeta = torch.cat([vmeta, site[:, None, None].expand(-1, K_TOT + 1, 1)], dim=-1)

        ok_ve0 = v_all10[:, 30, 0] & v_all10[:, 24, 0]
        v_ego0_prior = torch.where(ok_ve0, (H_all10_rel[:, 30, 0, 1] - H_all10_rel[:, 24, 0, 1]) / 0.6, torch.zeros((B,), device=dev))

        SCALE_E = 65536.0
        euler_slices = []
        sm_cnt_acc = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_sig_acc = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_abs_acc = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_stl_acc = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_all_cnt = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_all_vsum = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_stop_cnt = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_ego_cnt = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_ego_vsum = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)
        sm_ego_stop = torch.zeros((B, N_SM80), device=dev, dtype=torch.int64)

        for lag in (30, 25, 20, 15, 10, 5, 0):
            tc = (tb - lag).clamp(min=6)
            tc_m1 = (tc - 1).clamp(min=0)
            tc_m6 = (tc - 6).clamp(min=0)
            p_c = self.s_pos[sb, tc]
            p_1 = self.s_pos[sb, tc_m1]
            p_6 = self.s_pos[sb, tc_m6]
            l_c = self.s_lane[sb, tc].long()
            ok6 = (~torch.isnan(p_c[..., 0])) & (~torch.isnan(p_1[..., 0])) & (~torch.isnan(p_6[..., 0]))
            v01 = torch.where(ok6, (p_c[..., 1] - p_1[..., 1]) / 0.1, torch.zeros_like(p_c[..., 1]))
            v06 = torch.where(ok6, (p_c[..., 1] - p_6[..., 1]) / 0.6, torch.zeros_like(p_c[..., 1]))
            v_prev5 = torch.where(ok6, (p_1[..., 1] - p_6[..., 1]) / 0.5, v06)
            acc_e = ((v01 - v_prev5) / 0.30).clamp(-12.0, 10.0)
            dv_sm = (v01 - v06).clamp(-14.0, 14.0)

            dp_c = torch.nan_to_num(p_c - p_ego0[:, None, :], nan=0.0)
            dlc = torch.where((l_ego0[:, None] > 0) & (l_c > 0), l_c - l_ego0[:, None], torch.round(dp_c[..., 0] / 3.7).long())

            sb_idx = torch.floor(dp_c[..., 1] - SM_MIN).long()
            in_any = ok6 & (sb_idx >= 0) & (sb_idx < N_SM80)
            sbc = sb_idx.clamp(0, N_SM80 - 1)
            w_any = in_any.long()
            v06_q = torch.round(v06.clamp(-1.0, 38.0) * SCALE_E).long()
            sm_all_cnt.scatter_add_(1, sbc, w_any)
            sm_all_vsum.scatter_add_(1, sbc, w_any * v06_q)
            sm_stop_cnt.scatter_add_(1, sbc, (in_any & (v06 < 0.45)).long())
            in_ego_c = in_any & (dlc == 0)
            w_ego_c = in_ego_c.long()
            sm_ego_cnt.scatter_add_(1, sbc, w_ego_c)
            sm_ego_vsum.scatter_add_(1, sbc, w_ego_c * v06_q)
            sm_ego_stop.scatter_add_(1, sbc, (in_ego_c & (v06 < 0.45)).long())

            in_sm = in_any & (v06 > 1.5)
            w_sm = in_sm.long()
            is_stall = (in_sm & (v01 < 0.25 * v06) & (v06 > 2.0)).long()
            sm_cnt_acc.scatter_add_(1, sbc, w_sm)
            sm_sig_acc.scatter_add_(1, sbc, w_sm * torch.round(dv_sm * SCALE_E).long())
            sm_abs_acc.scatter_add_(1, sbc, w_sm * torch.round(dv_sm.abs() * SCALE_E).long())
            sm_stl_acc.scatter_add_(1, sbc, is_stall)

            b_idx = torch.floor((dp_c[..., 1] + 15.0) / 2.5).long()
            in_b = ok6 & (b_idx >= 0) & (b_idx < N_EB72)
            bc = b_idx.clamp(0, N_EB72 - 1)
            ws_i = (in_b & (v06 > 1.0)).long()
            sc_cnt = torch.zeros((B, N_EB72), device=dev, dtype=torch.int64).scatter_add_(1, bc, ws_i).float()
            sc_sum = torch.zeros((B, N_EB72), device=dev, dtype=torch.int64).scatter_add_(
                1, bc, ws_i * torch.round(dv_sm * SCALE_E).long()
            ).float() / SCALE_E
            sm_ch = (torch.where(sc_cnt > 0, sc_sum / sc_cnt.clamp(min=1.0), torch.zeros_like(sc_cnt)) / 3.0).clamp(-3.0, 3.0).unsqueeze(-1)

            in3 = in_b & (dlc.abs() <= 1)
            flat3 = ((dlc + 1).clamp(0, 2) * N_EB72 + bc)
            w3_i = in3.long()
            c3 = torch.zeros((B, 3 * N_EB72), device=dev, dtype=torch.int64).scatter_add_(1, flat3, w3_i).float()
            vs3 = torch.zeros((B, 3 * N_EB72), device=dev, dtype=torch.int64).scatter_add_(
                1, flat3, w3_i * torch.round(v06.clamp(-2.0, 38.0) * SCALE_E).long()
            ).float() / SCALE_E
            as3 = torch.zeros((B, 3 * N_EB72), device=dev, dtype=torch.int64).scatter_add_(
                1, flat3, w3_i * torch.round(acc_e * SCALE_E).long()
            ).float() / SCALE_E
            vm3_raw, am3_raw, oc3 = lane_kernel_average(c3, vs3, as3, N_EB72, 2.5, v_ego0_prior)
            vm3 = (vm3_raw / 20.0).clamp(-0.2, 2.0)
            am3 = (am3_raw / 8.0).clamp(-2.0, 2.0)
            corr9 = torch.stack([vm3, am3, oc3], dim=-1).view(B, 3, N_EB72, 3).permute(0, 2, 1, 3).reshape(B, N_EB72, 9)
            euler_slices.append(torch.cat([corr9, sm_ch], dim=-1))

        for lag_s in (27, 18, 8):
            tc = (tb - lag_s).clamp(min=6)
            p_c = self.s_pos[sb, tc]
            p_1 = self.s_pos[sb, (tc - 1).clamp(min=0)]
            p_6 = self.s_pos[sb, (tc - 6).clamp(min=0)]
            l_cs = self.s_lane[sb, tc].long()
            ok6 = (~torch.isnan(p_c[..., 0])) & (~torch.isnan(p_1[..., 0])) & (~torch.isnan(p_6[..., 0]))
            v01 = torch.where(ok6, (p_c[..., 1] - p_1[..., 1]) / 0.1, torch.zeros_like(p_c[..., 1]))
            v06 = torch.where(ok6, (p_c[..., 1] - p_6[..., 1]) / 0.6, torch.zeros_like(p_c[..., 1]))
            dv_sm = (v01 - v06).clamp(-14.0, 14.0)
            dp_cs = torch.nan_to_num(p_c - p_ego0[:, None, :], nan=-999.0)
            dlcs = torch.where((l_ego0[:, None] > 0) & (l_cs > 0), l_cs - l_ego0[:, None], torch.round(dp_cs[..., 0] / 3.7).long())
            sb_idx = torch.floor(dp_cs[..., 1] - SM_MIN).long()
            in_any = ok6 & (sb_idx >= 0) & (sb_idx < N_SM80)
            sbc = sb_idx.clamp(0, N_SM80 - 1)
            w_any = in_any.long()
            v06_qs = torch.round(v06.clamp(-1.0, 38.0) * SCALE_E).long()
            sm_all_cnt.scatter_add_(1, sbc, w_any)
            sm_all_vsum.scatter_add_(1, sbc, w_any * v06_qs)
            sm_stop_cnt.scatter_add_(1, sbc, (in_any & (v06 < 0.45)).long())
            in_ego_cs = in_any & (dlcs == 0)
            w_ego_cs = in_ego_cs.long()
            sm_ego_cnt.scatter_add_(1, sbc, w_ego_cs)
            sm_ego_vsum.scatter_add_(1, sbc, w_ego_cs * v06_qs)
            sm_ego_stop.scatter_add_(1, sbc, (in_ego_cs & (v06 < 0.45)).long())

            in_sm = in_any & (v06 > 1.5)
            w_sm = in_sm.long()
            is_stall = (in_sm & (v01 < 0.25 * v06) & (v06 > 2.0)).long()
            sm_cnt_acc.scatter_add_(1, sbc, w_sm)
            sm_sig_acc.scatter_add_(1, sbc, w_sm * torch.round(dv_sm * SCALE_E).long())
            sm_abs_acc.scatter_add_(1, sbc, w_sm * torch.round(dv_sm.abs() * SCALE_E).long())
            sm_stl_acc.scatter_add_(1, sbc, is_stall)

        sm_cnt_f = sm_cnt_acc.float()
        sm_all_cf = sm_all_cnt.float()
        sm_all_vf = sm_all_vsum.float() / SCALE_E
        sm_ego_cf = sm_ego_cnt.float()
        sm_ego_vf = sm_ego_vsum.float() / SCALE_E
        d_sp = torch.arange(-18, 19, device=dev, dtype=torch.float32)
        k_sp = torch.exp(-0.5 * (d_sp / 7.5) ** 2); k_sp = (k_sp / k_sp.sum()).view(1, 1, 37)
        c_bg_all = F.conv1d(sm_all_cf.unsqueeze(1), k_sp, padding=18).squeeze(1)
        v_bg_all = F.conv1d(sm_all_vf.unsqueeze(1), k_sp, padding=18).squeeze(1) / c_bg_all.clamp(min=1.0)
        v_1m_all = torch.where(sm_all_cf > 0, sm_all_vf / sm_all_cf.clamp(min=1.0), v_bg_all)
        stop_q_all = torch.where(sm_all_cf > 0, sm_stop_cnt.float() / sm_all_cf.clamp(min=1.0), torch.zeros_like(sm_all_cf))

        c_bg_ego = F.conv1d(sm_ego_cf.unsqueeze(1), k_sp, padding=18).squeeze(1)
        vp_col = v_ego0_prior.clamp(0.0, 38.0).unsqueeze(1).expand_as(c_bg_ego)
        v_bg_ego = torch.where(c_bg_ego > 0.25, F.conv1d(sm_ego_vf.unsqueeze(1), k_sp, padding=18).squeeze(1) / c_bg_ego.clamp(min=0.25), vp_col)
        d_loc = torch.arange(-4, 5, device=dev, dtype=torch.float32)
        k_loc = torch.exp(-0.5 * (d_loc / 1.8) ** 2); k_loc = (k_loc / k_loc.sum()).view(1, 1, 9)
        c_loc_ego = F.conv1d(sm_ego_cf.unsqueeze(1), k_loc, padding=4).squeeze(1)
        v_loc_ego = F.conv1d(sm_ego_vf.unsqueeze(1), k_loc, padding=4).squeeze(1)
        s_loc_ego = F.conv1d(sm_ego_stop.float().unsqueeze(1), k_loc, padding=4).squeeze(1)
        v_1m_ego = torch.where(c_loc_ego > 0.15, v_loc_ego / c_loc_ego.clamp(min=0.15), v_bg_ego)
        sp_vdip_ego = (torch.where(c_loc_ego > 0.15, (v_1m_ego - v_bg_ego) / 3.0, torch.zeros_like(v_1m_ego))).clamp(-3.5, 3.5)
        stop_q_ego = (torch.where(c_loc_ego > 0.15, s_loc_ego / c_loc_ego.clamp(min=0.15), torch.zeros_like(c_loc_ego))).clamp(0.0, 1.0)
        has_both = (c_loc_ego > 0.15) & (c_bg_all > 0.5)
        corr_shear_1m = (torch.where(has_both, (v_1m_ego - v_1m_all) / 8.0, torch.zeros_like(v_1m_ego))).clamp(-3.0, 3.0)
        adj_stop_diff = (torch.where(has_both, stop_q_ego - stop_q_all, torch.zeros_like(stop_q_ego))).clamp(-1.0, 1.0)

        b_q = (tb // PREF_STEP).clamp(0, self.n_pref_bkt - 1)
        pref_row = self.pref_seam[sb, b_q]
        yb_off = torch.arange(N_SM80, device=dev, dtype=torch.long).view(1, N_SM80) + int(SM_MIN)
        yb_q = torch.floor(p_ego0[:, 1:2]).long() + yb_off
        yb_valid = ((yb_q >= 0) & (yb_q < N_YBIN_PREF)).float()
        yb_qc = yb_q.clamp(0, N_YBIN_PREF - 1)
        pf_g = pref_row.gather(1, yb_qc.unsqueeze(-1).expand(B, N_SM80, 5))
        pf_cnt = pf_g[..., 0] * yb_valid
        pf_conf = pf_cnt / (pf_cnt + 25.0)
        pf_den = pf_cnt.clamp(min=1.0)
        pf_dv = ((pf_g[..., 1] / pf_den) / 1.5).clamp(-3.5, 3.5) * pf_conf
        pf_abs = ((pf_g[..., 2] / pf_den) / 1.5).clamp(0.0, 4.0) * pf_conf
        pf_dip = ((pf_g[..., 3] / pf_den) * 5.0).clamp(0.0, 4.0) * pf_conf
        pf_srg = ((pf_g[..., 4] / pf_den) * 5.0).clamp(0.0, 4.0) * pf_conf

        seam80 = torch.stack([
            (torch.where(sm_cnt_f > 0, (sm_sig_acc.float() / SCALE_E) / sm_cnt_f.clamp(min=1.0), torch.zeros_like(sm_cnt_f)) / 3.0).clamp(-3.5, 3.5),
            (torch.where(sm_cnt_f > 0, (sm_abs_acc.float() / SCALE_E) / sm_cnt_f.clamp(min=1.0), torch.zeros_like(sm_cnt_f)) / 3.0).clamp(0.0, 4.0),
            torch.where(sm_cnt_f > 0, sm_stl_acc.float() / sm_cnt_f.clamp(min=1.0), torch.zeros_like(sm_cnt_f)),
            torch.log1p(sm_all_cf) / 3.0,
            sp_vdip_ego,
            stop_q_ego,
            pf_dv,
            pf_abs,
            pf_dip,
            pf_srg,
            corr_shear_1m,
            adj_stop_diff,
        ], dim=-1)

        macro_feat = torch.stack(euler_slices, dim=1)

        t_f = tb[:, None] + self.ar_f[None, :]
        Y = self.s_pos[sb[:, None], t_f, tg[:, None]]
        Y_nbr, M_nbr, V_euler_gt, M_euler_gt = None, None, None, None
        if with_nbr_fut:
            Yn = self.s_pos[sb[:, None, None], t_f[:, :, None], ag[:, None, 1:]]
            Mn = (~torch.isnan(Yn[..., 0])) & ag_ok[:, None, 1:]
            Y_nbr = torch.nan_to_num(Yn, nan=0.0).permute(0, 2, 1, 3)
            M_nbr = Mn.permute(0, 2, 1)

            d_gt = torch.arange(-3, 4, device=dev, dtype=torch.float32)
            k_gt = torch.exp(-0.5 * (d_gt / 1.4) ** 2); k_gt = (k_gt / k_gt.sum()).view(1, 1, 7)
            vf_list, mf_list = [], []
            for f_off in (10, 20, 30, 40, 50):
                tf_c = (tb + f_off).clamp(max=self.Fm - 1)
                tf_m4 = (tf_c - 4).clamp(min=0)
                pf_c = self.s_pos[sb, tf_c]
                pf_4 = self.s_pos[sb, tf_m4]
                lf_c = self.s_lane[sb, tf_c].long()
                ok_f = (~torch.isnan(pf_c[..., 0])) & (~torch.isnan(pf_4[..., 0])) & (tf_c > tf_m4)[:, None]
                vf = torch.where(ok_f, (pf_c[..., 1] - pf_4[..., 1]) / 0.4, torch.zeros_like(pf_c[..., 1])).clamp(-2.0, 38.0)
                dp_f = torch.nan_to_num(pf_c - p_ego0[:, None, :], nan=0.0)
                dlf = torch.where((l_ego0[:, None] > 0) & (lf_c > 0), lf_c - l_ego0[:, None], torch.round(dp_f[..., 0] / 3.7).long())
                bf_idx = torch.floor((dp_f[..., 1] + 15.0) / 2.5).long()
                in_3f = ok_f & (bf_idx >= 0) & (bf_idx < N_EB72) & (dlf.abs() <= 1)
                flat3f = ((dlf + 1).clamp(0, 2) * N_EB72 + bf_idx.clamp(0, N_EB72 - 1))
                w3f = in_3f.long()
                cf3 = torch.zeros((B, 3 * N_EB72), device=dev, dtype=torch.int64).scatter_add_(1, flat3f, w3f).float()
                vsf3 = torch.zeros((B, 3 * N_EB72), device=dev, dtype=torch.int64).scatter_add_(
                    1, flat3f, w3f * torch.round(vf * SCALE_E).long()
                ).float() / SCALE_E
                cf_sm = F.conv1d(cf3.view(B * 3, 1, N_EB72), k_gt, padding=3).view(B, 3, N_EB72)
                vs_sm = F.conv1d(vsf3.view(B * 3, 1, N_EB72), k_gt, padding=3).view(B, 3, N_EB72)
                vmf3 = torch.where(cf_sm > 0.05, vs_sm / cf_sm.clamp(min=0.05), torch.zeros_like(cf_sm)).permute(0, 2, 1)
                mkf3 = (cf_sm / (cf_sm + 0.20)).permute(0, 2, 1) * (cf_sm.permute(0, 2, 1) > 0.05).float()
                vf_list.append(vmf3)
                mf_list.append(mkf3)
            V_euler_gt = torch.stack(vf_list, dim=1)
            M_euler_gt = torch.stack(mf_list, dim=1)

        return H, valid, hlane, vmeta, H_all10_rel, v_all10, macro_feat, seam80, Y, Y_nbr, M_nbr, V_euler_gt, M_euler_gt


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


class SelfAttnBlock(nn.Module):
    def __init__(self, d, heads, drop=0.0, drop_path=0.0):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = SwiGLU(d, drop=drop)
        self.dp = DropPath(drop_path)

    def forward(self, x):
        B, N, D = x.shape
        xn = self.n1(x)
        q, k, v = self.qkv(xn).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + self.dp(self.o(y))
        x = x + self.dp(self.ff(self.n2(x)))
        return x


class RelValueCrossBlock(nn.Module):
    def __init__(self, d, heads, c_rel, drop=0.0, drop_path=0.0, self_mode=False):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.scale = self.dh ** -0.5
        self.self_mode = self_mode
        self.n1 = nn.LayerNorm(d)
        self.nm = None if self_mode else nn.LayerNorm(d)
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
        mn = xn if self.self_mode else self.nm(mem)
        rg = rel_geom.to(xn.dtype)
        q = self.q(xn).view(B, Q, self.h, self.dh).transpose(1, 2)
        k, v = self.kv(mn).view(B, K, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        b_logit = self.bias_mlp(rg).permute(0, 3, 1, 2)
        scores = (torch.matmul(q, k.transpose(-2, -1)) * self.scale + b_logit).masked_fill(~kmask[:, None, None, :], -1e4)
        attn = F.softmax(scores.float(), dim=-1).to(xn.dtype)
        y_sem = torch.matmul(attn, v).transpose(1, 2).reshape(B, Q, D)
        y_rel = torch.einsum("bhqk,bqkc->bqhc", attn, rg).reshape(B, Q, -1)
        x = x + self.dp(self.o(y_sem) + self.rel_v_proj(y_rel))
        x = x + self.dp(self.ff(self.n2(x)))
        return x


class ResDilatedConv1d(nn.Module):
    def __init__(self, d, dilation=1, drop=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(d, d, kernel_size=3, padding=dilation, dilation=dilation),
            nn.SiLU(),
            nn.Dropout(drop) if drop > 0 else nn.Identity(),
            nn.Conv1d(d, d, kernel_size=3, padding=1),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.net(x))


def robust_kinematics_10hz(H10_rel, v10, macro_feat=None):
    p30 = H10_rel[:, 30]
    def sv(hi, lo):
        ok = (v10[:, hi] & v10[:, lo]).unsqueeze(-1)
        return torch.where(ok, (H10_rel[:, hi] - H10_rel[:, lo]) / ((hi - lo) * DT10), torch.zeros_like(p30)), ok

    v01, ok01 = sv(30, 29)
    u0, oku0 = sv(30, 28)
    u1, oku1 = sv(28, 26)
    u2, oku2 = sv(26, 24)
    u3, oku3 = sv(24, 22)
    u4, oku4 = sv(22, 20)
    v04, ok04 = sv(30, 26)
    v08, ok08 = sv(30, 22)
    v16, ok16 = sv(30, 14)

    u1_f = torch.where(oku1, u1, u0)
    u2_f = torch.where(oku2, u2, u1_f)
    u3_f = torch.where(oku3, u3, u2_f)
    u4_f = torch.where(oku4, u4, u3_f)
    v_med5 = torch.stack([u0, u1_f, u2_f, u3_f, u4_f], dim=-1).median(dim=-1).values
    v_raw = torch.where(ok01 & ok04, 0.22 * v01 + 0.43 * u0 + 0.35 * v04, torch.where(ok01, 0.40 * v01 + 0.60 * u0, torch.where(oku0, u0, v04)))
    seam_imp = v_raw - v_med5

    lo_bnd = torch.tensor([-1.80, -3.60], device=H10_rel.device, dtype=v_raw.dtype)
    hi_bnd = torch.tensor([+1.80, +2.25], device=H10_rel.device, dtype=v_raw.dtype)
    v_clean = v_med5 + torch.minimum(torch.maximum(seam_imp, lo_bnd), hi_bnd)

    ok_c4 = (v10[:, 30] & v10[:, 26]).unsqueeze(-1)
    cum_surge04 = torch.where(ok_c4, (H10_rel[:, 30] - H10_rel[:, 26]) - 0.40 * v_med5, torch.zeros_like(p30))
    dv01_surge = torch.where(ok01, v01 - v_med5, torch.zeros_like(p30))

    uprev, okup = sv(27, 25)
    a_raw = torch.where(oku0 & okup, (v_clean - uprev) / 0.3, (v04 - v08) / 0.4)
    a_lo = torch.tensor([-4.0, -8.8], device=H10_rel.device, dtype=v_raw.dtype)
    a_hi = torch.tensor([+4.0, +4.2], device=H10_rel.device, dtype=v_raw.dtype)
    a_clean = torch.minimum(torch.maximum(a_raw, a_lo), a_hi)
    a_med = torch.where(ok04 & ok16, (v_med5 - v16) / 0.8, torch.zeros_like(a_clean)).clamp(-7.0, 5.0)

    ms_kin = torch.cat([
        v_clean, v_med5, v04, v08, v16, a_clean, a_med,
        seam_imp.clamp(-10.0, 10.0), dv01_surge.clamp(-12.0, 12.0), cum_surge04.clamp(-4.0, 4.0),
    ], dim=-1)

    dv10_ego = (H10_rel[:, 1:, 0, 1] - H10_rel[:, :-1, 0, 1]) / DT10
    ok10_ego = v10[:, 1:, 0] & v10[:, :-1, 0]
    last12 = dv10_ego[:, -12:]
    ok12_e = ok10_ego[:, -12:].float()
    n12 = ok12_e.sum(dim=1, keepdim=True).clamp(min=1.0)
    mu12 = (last12 * ok12_e).sum(dim=1, keepdim=True) / n12
    std12 = (((last12 - mu12) ** 2 * ok12_e).sum(dim=1, keepdim=True) / n12 + 1e-6).sqrt()
    cv_lock = torch.exp(-std12 / 0.10) * (n12 >= 8.0).float()
    ddv11 = (last12[:, 1:] - last12[:, :-1]).abs()
    quant_lock = ((ddv11 < 0.025).float() * ok12_e[:, 1:]).sum(dim=1, keepdim=True) / (n12 - 1.0).clamp(min=1.0)
    ok30_f = ok10_ego.float()
    stop_dwell = ((dv10_ego.abs() < 0.18).float() * ok30_f).sum(dim=1, keepdim=True) / ok30_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    nb_ok0 = v10[:, -1, 1:]
    nb_dx0 = H10_rel[:, -1, 1:, 0].abs()
    nb_dy0 = H10_rel[:, -1, 1:, 1].abs()
    nb_dv0 = (v_clean[:, 0:1, 1] - v_clean[:, 1:, 1]).abs()
    overlap_bypass = (nb_ok0 & (nb_dx0 < 2.20) & (nb_dy0 < 3.40) & (nb_dv0 > 1.8) & (v_clean[:, 0:1, 1] > 1.5)).any(dim=1, keepdim=True).float()

    last6 = dv10_ego[:, -6:]
    ok6_e = ok10_ego[:, -6:].float()
    n6 = ok6_e.sum(dim=1, keepdim=True).clamp(min=1.0)
    mu6 = (last6 * ok6_e).sum(dim=1, keepdim=True) / n6
    std6 = (((last6 - mu6) ** 2 * ok6_e).sum(dim=1, keepdim=True) / n6 + 1e-6).sqrt()
    cv_lock6 = torch.exp(-std6 / 0.055) * (n6 >= 5.0).float() * (v_clean[:, 0, 1:2] > 0.35).float()
    flat_any = torch.maximum(cv_lock, cv_lock6)

    if macro_feat is not None:
        v_dn_bins = macro_feat[:, -1, 9:24, 3].float() * 20.0
        occ_dn_bins = (macro_feat[:, -1, 9:24, 5].float() > 0.05).float()
        occ_dn_sum = occ_dn_bins.sum(dim=1, keepdim=True)
        has_dn = (occ_dn_sum > 0.5).float()
        v_down_ego = torch.where(occ_dn_sum > 0.5, (v_dn_bins * occ_dn_bins).sum(dim=1, keepdim=True) / occ_dn_sum.clamp(min=1.0), v_clean[:, 0, 1:2])
    else:
        has_dn = torch.zeros_like(cv_lock)
        v_down_ego = v_clean[:, 0, 1:2]
    dv_down_ego = ((v_down_ego - v_clean[:, 0, 1:2]) / 8.0).clamp(-3.0, 3.0) * has_dn
    flat_snap_up = F.relu(dv_down_ego) * flat_any
    flat_snap_stop = F.relu(-dv_down_ego) * flat_any
    standstill_hold = (v_clean[:, 0, 1:2] < 0.28).float() * (stop_dwell > 0.65).float() * torch.sigmoid((4.5 - v_down_ego) / 1.2)

    es_dv = dv01_surge[:, 0, 1:2].clamp(-18.0, 18.0)
    es_cm = cum_surge04[:, 0, 1:2].clamp(-6.0, 6.0)
    ego_surge8 = torch.cat([
        torch.tanh(es_dv / 1.45),
        torch.tanh(es_cm / 0.45),
        torch.log1p(F.relu(es_dv - 1.55)) / 1.8,
        torch.log1p(F.relu(-es_dv - 1.85)) / 1.8,
        torch.log1p(F.relu(es_cm - 0.48)) / 1.2,
        torch.log1p(F.relu(-es_cm - 0.55)) / 1.2,
        torch.tanh(dv01_surge[:, 0, 0:1] / 1.20),
        torch.tanh(cum_surge04[:, 0, 0:1] / 0.40),
        cv_lock, quant_lock, stop_dwell, overlap_bypass,
        cv_lock6, dv_down_ego, flat_snap_up, flat_snap_stop, standstill_hold,
    ], dim=-1)
    return v_clean, a_clean, ms_kin, ego_surge8


def causal_deglitch_10hz(H10, v10):
    orig_shape = H10.shape
    H_f = H10.reshape(-1, NH10, 2).float()
    v_f = v10.reshape(-1, NH10)
    ok = v_f[:, 1:] & v_f[:, :-1]
    dv_raw = torch.where(ok.unsqueeze(-1), (H_f[:, 1:] - H_f[:, :-1]) / DT10, torch.zeros_like(H_f[:, 1:]))
    ok_26 = v_f[:, 28] & v_f[:, 24]
    ok_tail = ok[:, -8:].float().unsqueeze(-1)
    v_tail = (dv_raw[:, -8:] * ok_tail).sum(dim=1) / ok_tail.sum(dim=1).clamp(min=1.0)
    v_fb = torch.where(ok_26.unsqueeze(-1), (H_f[:, 28] - H_f[:, 24]) / (4.0 * DT10), v_tail)
    dv_filled = torch.where(ok.unsqueeze(-1), dv_raw, v_fb.unsqueeze(1))

    dv_pad = F.pad(dv_filled.permute(0, 2, 1), (4, 4), mode="replicate").permute(0, 2, 1)
    win9 = torch.stack([dv_pad[:, i:i + 30] for i in range(9)], dim=-1)
    dv_med = win9.median(dim=-1).values
    lo = torch.tensor([-1.80, -3.60], device=H10.device, dtype=torch.float32)
    hi = torch.tensor([+1.80, +2.35], device=H10.device, dtype=torch.float32)
    dv_clean = dv_med + torch.minimum(torch.maximum(dv_filled - dv_med, lo), hi)

    rev_cum = torch.cumsum(torch.flip(dv_clean * DT10, dims=[1]), dim=1)
    past30 = H_f[:, 30:31, :] - torch.flip(rev_cum, dims=[1])
    H_smooth = torch.cat([past30, H_f[:, 30:31, :]], dim=1)
    seam_res = (H_f - H_smooth) * v_f.unsqueeze(-1).float()
    return H_smooth.view(orig_shape), seam_res.view(orig_shape)


def road_profile_10hz(H10_rel, v10, dlane0):
    B, T, A, _ = H10_rel.shape
    dev = H10_rel.device
    ok01 = v10[:, 6:, 1:] & v10[:, 5:-1, 1:]
    ok06 = ok01 & v10[:, :-6, 1:]
    p_nb = H10_rel[:, 6:, 1:, :]
    v01 = torch.where(ok01, (H10_rel[:, 6:, 1:, 1] - H10_rel[:, 5:-1, 1:, 1]) / 0.1, torch.zeros_like(p_nb[..., 1]))
    v06 = torch.where(ok06, (H10_rel[:, 6:, 1:, 1] - H10_rel[:, :-6, 1:, 1]) / 0.6, v01)
    v_prev = torch.where(v10[:, 4:-2, 1:] & v10[:, :-6, 1:], (H10_rel[:, 4:-2, 1:, 1] - H10_rel[:, :-6, 1:, 1]) / 0.4, v06)
    acc = ((v01 - v_prev) / 0.3).clamp(-12.0, 10.0)
    dv_seam = (v01 - v06).clamp(-10.0, 10.0)

    dl = dlane0[:, None, 1:].expand(B, 25, A - 1)
    b_idx = torch.floor((p_nb[..., 1] + 16.0) / 2.0).long()
    in_b = ok06 & (b_idx >= 0) & (b_idx < N_BINS88)
    b_c = b_idx.clamp(0, N_BINS88 - 1)

    SCALE = 1048576.0
    ws_i = (in_b & (v06 > 1.0)).long().reshape(B, -1)
    bf = b_c.reshape(B, -1)
    s_cnt_i = torch.zeros((B, N_BINS88), device=dev, dtype=torch.int64).scatter_add_(1, bf, ws_i)
    s_dvs_i = torch.zeros((B, N_BINS88), device=dev, dtype=torch.int64).scatter_add_(
        1, bf, ws_i * torch.round(dv_seam.reshape(B, -1) * SCALE).long()
    )
    s_cnt = s_cnt_i.float()
    s_dvs = s_dvs_i.float() / SCALE
    seam_ch = torch.stack([
        (torch.where(s_cnt > 0, s_dvs / s_cnt.clamp(min=1.0), torch.zeros_like(s_cnt)) / 3.0).clamp(-3.0, 3.0),
        torch.log1p(s_cnt) / 3.0,
        (s_cnt > 0).float(),
    ], dim=-1)

    in_3 = in_b & (dl.abs() <= 1)
    flat3 = (((dl + 1).clamp(0, 2) * N_BINS88 + b_c)).reshape(B, -1)
    w3_i = in_3.long().reshape(B, -1)
    vf_i = torch.round(v06.clamp(-2.0, 38.0).reshape(B, -1) * SCALE).long() * w3_i
    af_i = torch.round(acc.reshape(B, -1) * SCALE).long() * w3_i
    c3 = torch.zeros((B, 3 * N_BINS88), device=dev, dtype=torch.int64).scatter_add_(1, flat3, w3_i).float()
    vs3 = torch.zeros((B, 3 * N_BINS88), device=dev, dtype=torch.int64).scatter_add_(1, flat3, vf_i).float() / SCALE
    as3 = torch.zeros((B, 3 * N_BINS88), device=dev, dtype=torch.int64).scatter_add_(1, flat3, af_i).float() / SCALE
    ok_e6 = v10[:, 30, 0] & v10[:, 24, 0]
    vp_e = torch.where(ok_e6, (H10_rel[:, 30, 0, 1] - H10_rel[:, 24, 0, 1]) / 0.6, torch.zeros((B,), device=dev))
    vm3_r, am3_r, oc3_r = lane_kernel_average(c3, vs3, as3, N_BINS88, 2.0, vp_e)
    vm3 = (vm3_r / 20.0).clamp(-0.2, 2.0)
    am3 = (am3_r / 8.0).clamp(-2.0, 2.0)
    corr9 = torch.stack([vm3, am3, oc3_r], dim=-1).view(B, 3, N_BINS88, 3).permute(0, 2, 1, 3).reshape(B, N_BINS88, 9)
    return torch.cat([corr9, seam_ch], dim=-1)


def query_grid_1d(field, s_pos, s_min, bin_w, n_bins):
    u = ((s_pos - s_min) / bin_w).clamp(0.0, float(n_bins - 1) - 1e-4)
    i0 = torch.floor(u).long().clamp(0, n_bins - 2)
    i1 = i0 + 1
    al = (u - i0.float()).unsqueeze(-1)
    if field.ndim == 3:
        B, _, C = field.shape
        f0 = field.gather(1, i0.unsqueeze(-1).expand(B, s_pos.shape[1], C))
        f1 = field.gather(1, i1.unsqueeze(-1).expand(B, s_pos.shape[1], C))
    else:
        B, T, _, C = field.shape
        f0 = field.gather(2, i0[:, :, None, None].expand(B, T, 1, C)).squeeze(2)
        f1 = field.gather(2, i1[:, :, None, None].expand(B, T, 1, C)).squeeze(2)
    return (1.0 - al) * f0 + al * f1


def ordered_corridor_10hz(H10_rel, v10, dlane0, vlen, is_moto=None):
    B, T, A, _ = H10_rel.shape
    ok_v = v10[:, 1:] & v10[:, :-1]
    vr = ((H10_rel[:, 1:] - H10_rel[:, :-1]) / DT10) * ok_v.unsqueeze(-1).float()
    vel10 = torch.cat([vr[:, :1], vr], dim=1)
    ar = ((vel10[:, 1:] - vel10[:, :-1]) / DT10).clamp(-12.0, 10.0)
    acc10 = torch.cat([ar[:, :1], ar], dim=1)

    p0 = H10_rel[:, -1, 1:, :]
    ok0 = v10[:, -1, 1:]
    dl = dlane0[:, 1:]
    s0 = p0[..., 1]
    tie_off = torch.arange(A - 1, device=H10_rel.device, dtype=s0.dtype).unsqueeze(0)

    def pick_k(mask, dist_val, k):
        d = torch.where(mask & ok0, dist_val, torch.full_like(dist_val, 1e6) + tie_off)
        vals, idx = d.topk(k, dim=1, largest=False)
        return idx, (vals < 1e5)

    len_nb0 = vlen[:, 1:, 0].float()
    len_ego0 = vlen[:, 0:1, 0].float()
    if is_moto is not None:
        lat_thr = torch.where(is_moto.view(B, 1) > 0.5, torch.full((B, 1), 1.08, device=H10_rel.device), torch.full((B, 1), 1.98, device=H10_rel.device))
    else:
        lat_thr = 1.98
    lat_block = (dl == 0) & (p0[..., 0].abs() < lat_thr)
    ahead_bumper = (s0 > 1.15) & ((s0 - len_nb0) > -0.45)
    behind_bumper = (s0 < -1.15) & (((-s0) - len_ego0) > -0.45)
    i_sl, ok_sl = pick_k(lat_block & ahead_bumper, s0, 7)
    i_sf, ok_sf = pick_k(lat_block & behind_bumper, -s0, 2)
    i_ll, ok_ll = pick_k((dl == -1) & (s0 > -3.0), s0 + 3.0, 2)
    i_lf, ok_lf = pick_k((dl == -1) & (s0 <= -3.0), -(s0 + 3.0), 1)
    i_rl, ok_rl = pick_k((dl == 1) & (s0 > -3.0), s0 + 3.0, 2)
    i_rf, ok_rf = pick_k((dl == 1) & (s0 <= -3.0), -(s0 + 3.0), 1)
    i_far, ok_far = pick_k((dl == 0) & (s0 > 60.0), s0, 1)

    idx16 = torch.cat([i_sl, i_sf, i_ll, i_lf, i_rl, i_rf, i_far], dim=1)
    ok16 = torch.cat([ok_sl, ok_sf, ok_ll, ok_lf, ok_rl, ok_rf, ok_far], dim=1)

    ag16 = idx16 + 1
    p16 = H10_rel.gather(2, ag16[:, None, :, None].expand(B, T, 16, 2))
    v16 = vel10.gather(2, ag16[:, None, :, None].expand(B, T, 16, 2))
    a16 = acc10.gather(2, ag16[:, None, :, None].expand(B, T, 16, 2))
    m16 = (v10.gather(2, ag16[:, None, :].expand(B, T, 16)) & ok16[:, None, :]).float()

    ego_v = vel10[:, :, 0:1, :]
    v_ego_ref0 = vel10[:, -1:, 0:1, :]
    t_p31 = (torch.arange(-T + 1, 1, device=H10_rel.device, dtype=torch.float32) * DT10).view(1, T, 1)
    dv16 = (v16 - ego_v) * m16.unsqueeze(-1)
    dv16_ref0 = (v16[..., 1:2] - v_ego_ref0[..., 1:2]) * m16.unsqueeze(-1)
    slot_feats = torch.cat([
        (p16[..., 0:1] / 4.0) * m16.unsqueeze(-1),
        ((p16[..., 1:2] - v_ego_ref0[..., 1:2] * t_p31.unsqueeze(-1)) / 40.0).clamp(-4.0, 4.0) * m16.unsqueeze(-1),
        (v16[..., 0:1] / 3.0).clamp(-4.0, 4.0) * m16.unsqueeze(-1),
        (dv16_ref0 / 10.0).clamp(-3.5, 3.5),
        (dv16[..., 1:2] / 10.0).clamp(-3.5, 3.5),
        (a16[..., 1:2] / 8.0).clamp(-3.5, 3.5) * m16.unsqueeze(-1),
        m16.unsqueeze(-1),
    ], dim=-1).reshape(B, T, 16 * 7)

    ego_feats = torch.cat([
        H10_rel[:, :, 0, 0:1] / 4.0,
        ((H10_rel[:, :, 0, 1:2] - v_ego_ref0[:, :, 0, 1:2] * t_p31) / 10.0).clamp(-4.0, 4.0),
        (vel10[:, :, 0, 0:1] / 3.0).clamp(-4.0, 4.0),
        ((vel10[:, :, 0, 1:2] - v_ego_ref0[:, :, 0, 1:2]) / 8.0).clamp(-3.5, 3.5),
        (acc10[:, :, 0, 0:1] / 6.0).clamp(-4.0, 4.0),
        (acc10[:, :, 0, 1:2] / 8.0).clamp(-4.0, 4.0),
        v10[:, :, 0:1].float(),
        ((p16[:, :, 0, 1:2] - H10_rel[:, :, 0, 1:2]) / 30.0).clamp(-2.0, 4.0) * m16[:, :, 0:1],
        (dv16[:, :, 0, 1:2] / 8.0).clamp(-3.5, 3.5) * m16[:, :, 0:1],
        ((p16[:, :, 1, 1:2] - H10_rel[:, :, 0, 1:2]) / 45.0).clamp(-2.0, 4.0) * m16[:, :, 1:2],
        (dv16[:, :, 1, 1:2] / 8.0).clamp(-3.5, 3.5) * m16[:, :, 1:2],
        m16[:, :, 0:1],
        m16[:, :, 1:2],
    ], dim=-1)

    lead9_idx = torch.cat([i_sl, i_ll[:, 0:1], i_rl[:, 0:1]], dim=1)
    lead9_ok = torch.cat([ok_sl, ok_ll[:, 0:1], ok_rl[:, 0:1]], dim=1)
    return torch.cat([ego_feats, slot_feats], dim=-1).permute(0, 2, 1), (lead9_idx, lead9_ok), (idx16, ok16)


@torch.no_grad()
def inject_tracker_artifacts(H, valid, H10_all_rel, v10_all, g, p_eiv=0.14):
    if p_eiv <= 0.0:
        return H, H10_all_rel
    B = H.shape[0]
    dev = H.device
    u = torch.rand((B,), device=dev, generator=g)
    m_step = u < (0.55 * p_eiv)
    m_frz = (u >= (0.55 * p_eiv)) & (u < p_eiv)
    if not bool((m_step | m_frz).any()):
        return H, H10_all_rel

    d10 = torch.zeros((B, NH10, 2), device=dev, dtype=torch.float32)
    if bool(m_step.any()):
        e1 = -torch.log(torch.rand((B, 1), device=dev, generator=g).clamp(min=1e-6))
        e2 = -torch.log(torch.rand((B, 1), device=dev, generator=g).clamp(min=1e-6))
        dy = (0.52 * (e1 - e2)).clamp(-3.2, 3.2)
        dx = (0.08 * torch.randn((B, 1), device=dev, generator=g)).clamp(-0.35, 0.35)
        d0_step = torch.cat([dx, dy], dim=-1) * m_step.float().unsqueeze(-1)
        k_sel = torch.randint(1, 4, (B, 1), device=dev, generator=g)
        d10[:, 30, :] = d10[:, 30, :] + d0_step
        d10[:, 29, :] = d10[:, 29, :] + d0_step * torch.where(k_sel == 2, 0.55, torch.where(k_sel == 3, 0.65, 0.0))
        d10[:, 28, :] = d10[:, 28, :] + d0_step * torch.where(k_sel == 3, 0.30, 0.0)

    if bool(m_frz.any()):
        ok_f = m_frz & v10_all[:, 27, 0] & v10_all[:, 28, 0] & v10_all[:, 29, 0] & v10_all[:, 30, 0]
        if bool(ok_f.any()):
            two_f = (torch.rand((B, 1), device=dev, generator=g) < 0.45).float()
            f_m = ok_f.float().unsqueeze(-1)
            p27, p28, p29 = H10_all_rel[:, 27, 0, :].float(), H10_all_rel[:, 28, 0, :].float(), H10_all_rel[:, 29, 0, :].float()
            d10[:, 28, :] = d10[:, 28, :] + f_m * two_f * (p27 - p28)
            d10[:, 29, :] = d10[:, 29, :] + f_m * (two_f * (p27 - p29) + (1.0 - two_f) * (p28 - p29))
            d0_frz = (0.24 * torch.randn((B, 2), device=dev, generator=g)).clamp(-1.1, 1.1)
            d0_frz[:, 0] = d0_frz[:, 0] * 0.25
            d10[:, 30, :] = d10[:, 30, :] + f_m * d0_frz

    d10 = d10 * v10_all[:, :, 0:1].float()
    delta0 = d10[:, 30, :]

    H_out = H.clone()
    H_out[:, :, 0, :] = H_out[:, :, 0, :] + (d10[:, ::2, :] * valid[:, :, 0:1].float()).to(H_out.dtype)

    H10_out = H10_all_rel.clone()
    H10_out[:, :, 0, :] = ((H10_out[:, :, 0, :].float() + d10 - delta0.unsqueeze(1)) * v10_all[:, :, 0:1].float()).to(H10_out.dtype)
    H10_out[:, :, 1:, :] = ((H10_out[:, :, 1:, :].float() - delta0[:, None, None, :]) * v10_all[:, :, 1:, None].float()).to(H10_out.dtype)
    return H_out, H10_out
