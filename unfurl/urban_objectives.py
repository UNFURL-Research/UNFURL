"""Training objectives of the two urban stages."""
import torch
import torch.nn.functional as F

from .common import FUT


def backbone_objective(model, out, b, clean_out=None, clean_b=None,
                            boltz_tau=0.22, lam_cfm=2.2, lam_vf_cons=0.85,
                            lam_base=0.55, lam_top1=0.14, lam_nbr=0.25, lam_loc=4.5,
                            pair_consist=0.65, gen=None):
    dev = out["pred"].device
    B = out["pred"].shape[0]
    Y_gt = b["Y"].float()
    loc_est = out["loc_est"]
    Y_gt_w = Y_gt - loc_est[:, None, :]

    pred = out["pred"].float()
    d_end = ((pred - Y_gt[:, None]).pow(2).sum(dim=-1) + 1e-6).sqrt()
    ade_end = d_end.mean(dim=-1)
    fde_end = d_end[..., -1]
    score_k = ade_end + 0.30 * fde_end
    k_star = score_k.argmin(dim=1)
    ar = torch.arange(B, device=dev)
    y_best = pred[ar, k_star]
    l_set5 = (F.smooth_l1_loss(y_best, Y_gt, beta=0.45, reduction="none").sum(-1).mean(-1)
              + 0.35 * F.smooth_l1_loss(y_best[:, -1], Y_gt[:, -1], beta=0.60, reduction="none").sum(-1)).mean()

    logp = out["logit"].float()
    p = logp.exp()
    err_det = (ade_end + 0.28 * fde_end).detach()
    l_boltz = (p * err_det + boltz_tau * p * logp).sum(dim=-1).mean()
    l_nll = F.nll_loss(logp, k_star)
    l_prob = l_boltz + 0.18 * l_nll

    l_top1 = F.smooth_l1_loss(pred[:, 0], Y_gt, beta=0.80, reduction="none").sum(-1).mean(-1).mean()

    Y0_w = out["Y0_w"].float()
    d0 = ((Y0_w - Y_gt_w[:, None]).pow(2).sum(dim=-1) + 1e-6).sqrt()
    k0 = (d0.mean(-1) + 0.30 * d0[..., -1]).argmin(dim=1)
    l_base = F.smooth_l1_loss(Y0_w[ar, k0], Y_gt_w, beta=0.50, reduction="none").sum(-1).mean(-1).mean()

    u1 = torch.rand((B,), device=dev, generator=gen)
    u2 = torch.rand((B,), device=dev, generator=gen)
    tau = (0.5 * (u1 + u2)).clamp(0.02, 0.98)
    Y_target_5 = out["Y1_w"].detach().float().clone()
    Y_target_5[ar, k0] = Y_gt_w
    Y0_det = Y0_w.detach()
    jitter = torch.randn((B, FUT, 2), device=dev, generator=gen) * (0.14 * (tau * (1.0 - tau)).sqrt()).view(B, 1, 1)
    Y_tau = (1.0 - tau.view(B, 1, 1, 1)) * Y0_det + tau.view(B, 1, 1, 1) * Y_target_5
    Y_tau[ar, k0] = Y_tau[ar, k0] + jitter
    v_pred_tau, _ = model.flow_vf(
        Y_tau, tau, out["q_base"],
        out["enc"]["x"], out["enc"]["pos"], out["enc"]["hd"], out["enc"]["val"],
        out["enc"]["L_w"], b["LM"], b.get("LX"), out["enc"]["ME_w"], b.get("MEF"), b.get("MEM"),
        out["s2_hat"],
    )
    v_gt_oracle = (Y_gt_w - Y0_det[ar, k0])
    l_cfm = F.smooth_l1_loss(v_pred_tau[ar, k0], v_gt_oracle, beta=0.50, reduction="none").sum(-1).mean(-1).mean()

    l_nbr = torch.zeros((), device=dev)
    if "YN" in b and "YM" in b:
        ym = b["YM"][:, 1:].float()
        yn_gt = b["YN"][:, 1:].float()
        if float(ym.sum().item()) > 0.5:
            l_nbr = (F.smooth_l1_loss(out["nbr_pred"], yn_gt, beta=0.60, reduction="none").sum(-1) * ym).sum() / ym.sum().clamp(min=1.0)

    l_loc = torch.zeros((), device=dev)
    noisy_mask = b.get("is_noisy", torch.zeros(B, dtype=torch.bool, device=dev))
    if bool(noisy_mask.any()) and "off_true" in b:
        ot = b["off_true"].float()
        l_loc = F.smooth_l1_loss(loc_est[noisy_mask], -ot[noisy_mask], beta=0.25)

    l_cons = torch.zeros((), device=dev)
    if clean_out is not None and clean_b is not None and bool(noisy_mask.any()) and (pair_consist > 0.0 or lam_vf_cons > 0.0):
        idx_n = noisy_mask.nonzero(as_tuple=False).squeeze(-1)
        ot_n = b["off_true"][idx_n].float()
        Y_c = clean_out["pred"][idx_n].detach().float() - ot_n[:, None, None, :]
        p_c = clean_out["logit"][idx_n].detach().float().exp()
        Y_n = pred[idx_n]
        logp_n = logp[idx_n]
        Y_c_al, p_c_al = model.align_5modes_exact(Y_n.detach(), Y_c, p_c.unsqueeze(-1))
        p_c_al = p_c_al.squeeze(-1).clamp(min=1e-6)
        l_ep_cons = F.smooth_l1_loss(Y_n, Y_c_al, beta=0.40, reduction="none").sum(-1).mean(-1).mean()
        l_kl_cons = (p_c_al * (p_c_al.log() - logp_n)).sum(dim=-1).mean()
        if lam_vf_cons > 0.0:
            with torch.no_grad():
                shift_to_clean = loc_est[idx_n].detach() + ot_n
                Y_tau_c = Y_tau[idx_n].detach() + shift_to_clean[:, None, None, :]
                c_enc = clean_out["enc"]
                v_clean_tau, _ = model.flow_vf(
                    Y_tau_c, tau[idx_n], clean_out["q_base"][idx_n].detach(),
                    c_enc["x"][idx_n].detach(), c_enc["pos"][idx_n].detach(),
                    c_enc["hd"][idx_n].detach(), c_enc["val"][idx_n].detach(),
                    c_enc["L_w"][idx_n].detach(), clean_b["LM"][idx_n],
                    clean_b["LX"][idx_n] if "LX" in clean_b else None,
                    c_enc["ME_w"][idx_n].detach() if c_enc["ME_w"] is not None else None,
                    clean_b["MEF"][idx_n] if "MEF" in clean_b else None,
                    clean_b["MEM"][idx_n] if "MEM" in clean_b else None,
                    c_enc["s2_hat"][idx_n].detach(),
                )
            l_vf = F.smooth_l1_loss(v_pred_tau[idx_n], v_clean_tau.detach(), beta=0.45, reduction="none").sum(-1).mean(-1).mean()
        else:
            l_vf = torch.zeros((), device=dev)
        l_cons = pair_consist * (l_ep_cons + 0.35 * l_kl_cons) + lam_vf_cons * l_vf

    tot = (l_set5 + 0.55 * l_prob + lam_top1 * l_top1 + lam_base * l_base
           + lam_cfm * l_cfm + lam_nbr * l_nbr + lam_loc * l_loc + l_cons)
    parts = {
        "tot": float(tot.item()), "set5": float(l_set5.item()), "prob": float(l_prob.item()),
        "cfm": float(l_cfm.item()), "base": float(l_base.item()), "top1": float(l_top1.item()),
        "loc": float(l_loc.item()), "cons": float(l_cons.item()),
    }
    return tot, parts


def noise_stage_objective(model, teacher, out, b, clean_out, clean_b,
                            boltz_tau=0.20, lam_cfm=1.4, lam_vf=1.1, lam_loc=6.0, lam_cons=1.15, gen=None):
    dev = out["pred"].device
    B = out["pred"].shape[0]
    ar = torch.arange(B, device=dev)
    Y_gt = b["Y"].float()
    loc_est = out["loc_est"]
    Y_gt_w = Y_gt - loc_est[:, None, :]

    pred = out["pred"].float()
    d_end = ((pred - Y_gt[:, None]).pow(2).sum(dim=-1) + 1e-6).sqrt()
    ade_end = d_end.mean(dim=-1)
    fde_end = d_end[..., -1]
    k_star = (ade_end + 0.24 * fde_end).argmin(dim=1)
    y_best = pred[ar, k_star]
    d_best = ((y_best - Y_gt).pow(2).sum(dim=-1) + 1e-4).sqrt()
    l_set5 = d_best.mean() + 0.20 * d_best[:, -1].mean()

    d_top1 = ((pred[:, 0] - Y_gt).pow(2).sum(dim=-1) + 1e-4).sqrt()
    l_top1 = d_top1.mean() + 0.16 * d_top1[:, -1].mean()

    logp = out["logit"].float()
    p = logp.exp()
    err_det = (ade_end + 0.26 * fde_end).detach()
    l_prob = (p * err_det + boltz_tau * p * logp).sum(dim=-1).mean() + 0.16 * F.nll_loss(logp, k_star)

    d44 = ((pred[:, 1:, None] - pred[:, None, 1:]).pow(2).sum(-1) + 1e-4).sqrt().mean(-1)
    eye4 = torch.eye(4, device=dev, dtype=torch.bool).unsqueeze(0)
    l_rep = F.relu(1.15 - d44).masked_fill(eye4, 0.0).sum((1, 2)).mean() / 12.0

    l_loc = torch.zeros((), device=dev)
    noisy_mask = b.get("is_noisy", torch.zeros(B, dtype=torch.bool, device=dev))
    if bool(noisy_mask.any()) and "off_true" in b:
        ot = b["off_true"].float()
        l_loc = (
            0.85 * F.smooth_l1_loss(loc_est[noisy_mask], -ot[noisy_mask], beta=0.15)
            + 0.35 * F.smooth_l1_loss(out["enc"]["loc_rts"][noisy_mask], -ot[noisy_mask], beta=0.20)
        )
        if "v0_clean" in b:
            v_est = out["enc"]["v_ego_ref"][noisy_mask, 0]
            l_loc = l_loc + 0.70 * F.smooth_l1_loss(v_est, b["v0_clean"][noisy_mask].float(), beta=0.25)

    Y0_w = out["Y0_w"].detach().float()
    d0 = ((Y0_w - Y_gt_w[:, None]).pow(2).sum(dim=-1) + 1e-6).sqrt()
    k0 = (d0.mean(-1) + 0.28 * d0[..., -1]).argmin(dim=1)
    u1 = torch.rand((B,), device=dev, generator=gen)
    u2 = torch.rand((B,), device=dev, generator=gen)
    tau = (0.5 * (u1 + u2)).clamp(0.02, 0.98)
    Y_tgt5 = out["Y1_w"].detach().float().clone()
    Y_tgt5[ar, k0] = Y_gt_w
    Y_tau = (1.0 - tau.view(B, 1, 1, 1)) * Y0_w + tau.view(B, 1, 1, 1) * Y_tgt5
    v_pred_tau, _ = model.eval_total_vf(Y_tau, tau, out["q_base"], out["enc"], b["LM"], b.get("MEF"), b.get("MEM"), b.get("LX"))
    l_cfm = F.smooth_l1_loss(v_pred_tau[ar, k0], Y_gt_w - Y0_w[ar, k0], beta=0.45, reduction="none").sum(-1).mean(-1).mean()

    l_vf = torch.zeros((), device=dev)
    l_cons = torch.zeros((), device=dev)
    tok_v, vf_v, top1_v = 0.0, 0.0, 0.0
    if clean_out is not None and bool(noisy_mask.any()):
        ni = noisy_mask.nonzero(as_tuple=False).squeeze(-1)
        ot_n = b["off_true"][ni].float()
        c_enc = clean_out["enc"]
        assert out["enc"]["x"].shape[1] == c_enc["x"].shape[1], "V71 token len mismatch"; L_t = out["enc"]["x"].shape[1]
        vt = out["enc"]["val"][ni, :L_t].float().unsqueeze(-1)
        xt_s = F.layer_norm(out["enc"]["x"][ni, :L_t].float(), (model.D,))
        xt_t = F.layer_norm(c_enc["x"][ni, :L_t].float(), (model.D,))
        l_tok = (F.smooth_l1_loss(xt_s, xt_t.detach(), beta=0.25, reduction="none") * vt).sum() / (vt.sum() * model.D).clamp(min=1.0)
        l_ego = F.smooth_l1_loss(
            F.layer_norm(out["enc"]["x_ag"][ni, 0].float(), (model.D,)),
            F.layer_norm(c_enc["x_ag"][ni, 0].float(), (model.D,)), beta=0.25
        )
        yt_top1 = clean_out["pred"][ni, 0].detach().float() - ot_n[:, None, :]
        l_top1_kl = ((pred[ni, 0] - yt_top1).pow(2).sum(-1) + 0.01).sqrt().mean()
        Y_c = clean_out["pred"][ni].detach().float() - ot_n[:, None, None, :]
        p_c = clean_out["logit"][ni].detach().float().exp()
        _, p_c_al = model.align_5modes_exact(pred[ni].detach(), Y_c, p_c.unsqueeze(-1))
        p_c_al = p_c_al.squeeze(-1).clamp(min=1e-6)
        l_kl = (p_c_al * (p_c_al.log() - logp[ni])).sum(dim=-1).mean()
        l_cons = 0.85 * l_tok + 0.65 * l_ego + 1.05 * l_top1_kl + 0.22 * l_kl
        tok_v, top1_v = float(l_tok.item()), float(l_top1_kl.item())

        with torch.no_grad():
            shift_to_clean = loc_est[ni].detach() + ot_n
            Y_tau_c = Y_tau[ni].detach() + shift_to_clean[:, None, None, :]
            v_clean_tau, _ = teacher.flow_vf(
                Y_tau_c, tau[ni], clean_out["q_base"][ni].detach(),
                c_enc["x"][ni].detach(), c_enc["pos"][ni].detach(), c_enc["hd"][ni].detach(), c_enc["val"][ni].detach(),
                c_enc["L_w"][ni].detach(), clean_b["LM"][ni],
                clean_b["LX"][ni] if "LX" in clean_b else None,
                c_enc["ME_w"][ni].detach() if c_enc["ME_w"] is not None else None,
                clean_b["MEF"][ni] if "MEF" in clean_b else None,
                clean_b["MEM"][ni] if "MEM" in clean_b else None,
                c_enc["s2_hat"][ni].detach(),
            )
        l_vf = F.smooth_l1_loss(v_pred_tau[ni], v_clean_tau.detach(), beta=0.45, reduction="none").sum(-1).mean(-1).mean()
        vf_v = float(l_vf.item())

    tot = (
        3.60 * l_set5 + 0.95 * l_prob + 2.40 * l_top1 + 0.16 * l_rep
        + lam_cfm * l_cfm + lam_vf * l_vf + lam_loc * l_loc + lam_cons * l_cons
    )
    parts = {
        "tot": float(tot.item()), "set5": float(l_set5.item()), "top1": float(l_top1.item()),
        "prob": float(l_prob.item()), "cfm": float(l_cfm.item()), "vf": vf_v,
        "loc": float(l_loc.item()), "tok": tok_v, "top1_kl": top1_v,
    }
    return tot, parts
