"""Reproduce the data figures of the paper from results/aggregate.json. Output: figures/*.pdf."""
import sys
import numpy as np
import matplotlib.lines
from scipy.stats import chi2
from style import *
R = results()
FDE1, ADE1, ADE5 = ["minFDE", ("1", "sub")], ["minADE", ("1", "sub")], ["minADE", ("5", "sub")]

def fig_gate():
    H = 179; fig = canvas(FULL, H); y0, h, w = 41, 98, 128; xs = (32, 206, 382)
    tau = 0.08045527516891167; r = np.linspace(0.3, 8, 400)
    ax = axes(fig, xs[0], y0, w, h)
    for n, c in ((1, GOLD), (5, BLUE), (20, INK)):
        ax.plot(r, chi2.sf(4 * n * tau / (.01 * r * r), 4 * n), color=c, lw=1.4); ax.plot(r, chi2.sf(4 * n * .015 / (.01 * r * r), 4 * n), color=c, lw=1.0, ls=(0, (3, 2)))
    ax.axvline(10 * np.sqrt(tau), color=GRAY, lw=0.8, ls=(0, (1, 1.5))); ax.set_xlim(0, 8); ax.set_ylim(0, 1.03); ax.set_xticks(range(0, 9, 2)); ax.set_yticks((0, .5, 1))
    rich(fig, xs[0] + w / 2, 19, "Noise level ρ"); rich(fig, 10, y0 + h / 2, "Opening probability", rot=90); panel(fig, xs[0] + w / 2, 5, "a")
    legend(fig, xs[0] + w / 2, 165, [("N = 1", dict(color=GOLD)), ("N = 5", dict(color=BLUE)), ("N = 20", dict(color=INK))], gap=7, handle=11)
    legend(fig, xs[0] + w / 2, 153, [("calibrated", dict(color=GRAY)), ("0.015 m² floor", dict(color=GRAY, ls=(0, (3, 2)), lw=1.0))], gap=8, handle=13)
    ax = axes(fig, xs[1], y0, w, h); a = np.linspace(0, 4, 200); rows = R["scalars"]["rows"]
    for rho, c in ((6, BLUE), (3, RED)):
        L = rows[str(rho)]["lateral"]; s = .1 * rho
        ax.plot(a, 0 * a + s, color=c, lw=0.9, ls=(0, (1, 1.5))); ax.plot(a, np.sqrt(.6 * s * s + (.25 * a) ** 2), color=c, lw=1.1, ls=(0, (4, 2))); ax.plot(a, np.sqrt(L["var"] * s * s + (L["arc_bias"] * a) ** 2), color=c, lw=1.5)
    ax.set_xlim(0, 4); ax.set_ylim(0, 1.25); ax.set_xticks(range(5)); ax.set_yticks((0, .5, 1))
    rich(fig, xs[1] + w / 2, 19, "Lateral acceleration κv² (m/s²)"); rich(fig, xs[1] - 21, y0 + h / 2, "Lateral error at t = 0 (m)", rot=90); panel(fig, xs[1] + w / 2, 5, "b")
    legend(fig, xs[1] + w / 2, 165, [("ρ = 6", dict(color=BLUE, patch=1)), ("ρ = 3", dict(color=RED, patch=1)), ("raw", dict(color=GRAY, ls=(0, (1, 1.5)), lw=1.0))], gap=9, handle=13)
    legend(fig, xs[1] + w / 2, 153, [("no penalty", dict(color=GRAY, ls=(0, (4, 2)), lw=1.1)), ("trained penalty", dict(color=GRAY, lw=1.5))], gap=8, handle=15)
    ax = axes(fig, xs[2], y0, w, h); nc = R["nus"]["noise_curve"]; x = [int(k) for k in nc]
    ax.axhline(0, color=GRAY, lw=0.7)
    for k, c, m, mf, ls in (("stage_a", GREEN, "s", "white", (0, (4, 2))), ("low_threshold", RED, "^", "white", (0, (1, 1.2))), ("calibrated_gate", BLUE, "o", BLUE, "-")):
        ax.plot(x, [nc[str(q)][k]["minFDE1"] - nc[str(q)]["gate_disabled"]["minFDE1"] for q in x], color=c, ls=ls, marker=m, ms=4, mfc=mf, mec=c, mew=0.9, lw=1.2)
    ax.set_xlim(-.3, 8.3); ax.set_ylim(-1.55, 0.15); ax.set_xticks(x); ax.set_yticks((-1.5, -1, -.5, 0))
    ins = axes(fig, xs[2] + 27, y0 + 12, 47, 40); ins.patch.set_alpha(0); ins.axhline(0, color=GRAY, lw=0.6)
    for k, c, m, mf, ls in (("stage_a", GREEN, "s", "white", (0, (4, 2))), ("low_threshold", RED, "^", "white", (0, (1, 1.2))), ("calibrated_gate", BLUE, "o", BLUE, "-")):
        ins.plot([0, 2, 3], [nc[str(q)][k]["minFDE1"] - nc[str(q)]["gate_disabled"]["minFDE1"] for q in (0, 2, 3)], color=c, ls=ls, marker=m, ms=3.4, mfc=mf, mec=c, mew=0.8, lw=1.0)
    ins.set_xlim(-.35, 3.35); ins.set_ylim(-.1, .062); ins.set_xticks((0, 2, 3)); ins.set_yticks((-.08, 0)); ins.set_yticklabels(("−0.08", "0")); ins.tick_params(labelsize=S_SUB, pad=1.5)
    rich(fig, xs[2] + w / 2, 19, "Noise level ρ"); rich(fig, xs[2] - 25, y0 + h / 2, ["Change in "] + FDE1 + [" (m)"], rot=90); panel(fig, xs[2] + w / 2, 5, "c")
    legend(fig, xs[2] + w / 2, 165, [("calibrated gate", dict(color=BLUE, marker="o"))], gap=8)
    legend(fig, xs[2] + w / 2, 153, [("low threshold", dict(color=RED, marker="^", mfc="white", ls=(0, (1, 1.2)))), ("stage A", dict(color=GREEN, marker="s", mfc="white", ls=(0, (4, 2))))], gap=8)
    save(fig, "fig_gate")

def fig_steps():
    H = 164; fig = canvas(FULL, H); y0, h, w = 41, 98, 128; xs = (32, 209, 382)
    c = R["theory"]["proposition_3_ode_convergence_vs_rk4_64"]; S = [1, 2, 4, 8, 16]
    ax = axes(fig, xs[0], y0, w, h)
    for k, col, m, mf in (("euler", RED, "s", "white"), ("heun", BLUE, "o", BLUE)): ax.plot(S, [c[k][str(s)] for s in S], color=col, marker=m, ms=4.2, mfc=mf, mec=col, mew=0.9, lw=1.3)
    ax.plot([4, 16], [.52, .52 / 16], color=GRAY, lw=0.9, ls=(0, (1, 1.5)))
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(S); ax.set_xticklabels([str(s) for s in S]); ax.set_yticks((.1, .3, 1, 2)); ax.set_yticklabels(("0.1", "0.3", "1", "2")); ax.minorticks_off(); ax.set_ylim(.09, 2.3); ax.set_xlim(.87, 18.5)
    rich(fig, xs[0] + w / 2, 19, "Solver steps S"); rich(fig, 9, y0 + h / 2, "Distance to reference (m)", rot=90); panel(fig, xs[0] + w / 2, 5, "a")
    legend(fig, xs[0] + w / 2, 147, [("Euler", dict(color=RED, marker="s", mfc="white")), ("Heun", dict(color=BLUE, marker="o")), ("order 2", dict(color=GRAY, ls=(0, (1, 1.5)), lw=0.9))], gap=8, handle=14)
    od = R["nus"]["ode_sweep"]; ax = axes(fig, xs[1], y0, w, h)
    ax.axhline(0, color=GRAY, lw=0.7); ax.axvline(4, color=GRAY, lw=0.8, ls=(0, (4, 2)))
    for reg, ls, off in (("clean", "-", 1.0), ("rho6", (0, (3, 1.6)), 1.0)):
        ref = od["heun_4"][reg]["minADE5"]
        for sv, st, col, m in (("euler", (2, 4, 8), RED, "s"), ("heun", (2, 4, 8), BLUE, "o")):
            xx = [od[f"{sv}_{s}"]["nfe"] for s in st]; yy = [1000 * (od[f"{sv}_{s}"][reg]["minADE5"] - ref) for s in st]
            ax.plot(xx, yy, color=col, ls=ls, marker=m, ms=4.2, mfc=col if reg == "clean" else "white", mec=col, mew=0.9, lw=1.2)
    ax.plot([8], [0], marker="o", ms=7, mfc=BLUE, mec="white", mew=0.8, zorder=6)
    ax.set_xscale("log", base=2); ax.set_xticks((2, 4, 8, 16)); ax.set_xticklabels(("2", "4", "8", "16")); ax.minorticks_off(); ax.set_xlim(1.75, 18.5); ax.set_ylim(-5, 43); ax.set_yticks((0, 10, 20, 30, 40))
    rich(fig, xs[1] + w / 2, 19, "Field evaluations"); rich(fig, xs[1] - 20, y0 + h / 2, ["Change in "] + ADE5 + [" (mm)"], rot=90); panel(fig, xs[1] + w / 2, 5, "b")
    legend(fig, xs[1] + w / 2, 147, [("clean", dict(color=GRAY, marker="o")), ("ρ = 6", dict(color=GRAY, ls=(0, (3, 1.6)), marker="o", mfc="white")), ("Euler", dict(color=RED, patch=1)), ("Heun", dict(color=BLUE, patch=1))], gap=7, handle=14)
    ab = R["ngsim"]["regimes"]["mixed"]["ablations"]; ax = axes(fig, xs[2], y0, w, h); g = lambda k: ab[k]["vec_rmse"][4]
    ax.axvline(4, color=GRAY, lw=0.8, ls=(0, (4, 2))); ax.plot([1, 2], [g("euler_1"), g("euler_2")], color=RED, marker="s", ms=4.2, mfc="white", mec=RED, mew=0.9, lw=1.3)
    ax.plot([4, 8, 16], [g("heun_2"), g("full_heun4_2v_ref_block"), g("heun_8")], color=BLUE, marker="o", ms=4.2, mec=BLUE, lw=1.3); ax.plot([8], [g("full_heun4_2v_ref_block")], marker="o", ms=7, mfc=BLUE, mec="white", mew=0.8, zorder=6)
    ax.set_xscale("log", base=2); ax.set_xticks((1, 2, 4, 8, 16)); ax.set_xticklabels(("1", "2", "4", "8", "16")); ax.minorticks_off(); ax.set_xlim(.87, 18.5); ax.set_ylim(2.58, 2.76); ax.set_yticks((2.6, 2.65, 2.7, 2.75))
    rich(fig, xs[2] + w / 2, 19, "Field evaluations"); rich(fig, xs[2] - 27, y0 + h / 2, "RMSE at 5 s (m)", rot=90); panel(fig, xs[2] + w / 2, 5, "c")
    legend(fig, xs[2] + w / 2, 147, [("Euler", dict(color=RED, marker="s", mfc="white")), ("Heun", dict(color=BLUE, marker="o")), ("training", dict(color=GRAY, ls=(0, (4, 2)), lw=0.9))], gap=6, handle=13)
    save(fig, "fig_steps")

def fig_continuation():
    H = 152; fig = canvas(FULL, H); P1, P2 = R["paired"]["paired"], R["paired"]["seed1_vs_others"]; y0, h, w = 41, 82, 126; xs = (124, 256, 388)
    rows = [(["Continued − frozen"], ["both 475 scenes"], P2, "500 continuations - frozen|"), (["660 − 475 scenes"], ["all runs"], P1, "700_100p-500_100p|"), (["660 − 475 scenes"], ["continued runs only"], P2, "700_100p-500_100p[continuations only]|")]
    lim = {"minADE5": (-.047, .027), "minADE1": (-.105, .085), "minFDE1": (-.215, .165)}; tk = {"minADE5": (-.04, -.02, 0, .02), "minADE1": (-.1, -.05, 0, .05), "minFDE1": (-.2, -.1, 0, .1)}
    for i, (m, lab) in enumerate((("minADE5", ADE5), ("minADE1", ADE1), ("minFDE1", FDE1))):
        ax = axes(fig, xs[i], y0, w - 12, h); ax.spines["left"].set_visible(False); ax.set_yticks([]); ax.axvline(0, color=GRAY, lw=0.8)
        for j in (0, 2): ax.axhspan(2 - j - .5, 2 - j + .5, color="#F1F4F8", lw=0, zorder=0)
        for j, (_, _, P, key) in enumerate(rows):
            for reg, c, mk, mf, dy in (("clean", BLUE, "o", BLUE, .17), ("rho6", RED, "s", "white", -.17)):
                q = P[key + reg][m]; y = 2 - j + dy; ax.plot(q["ci"], [y, y], color=c, lw=1.4, solid_capstyle="butt"); ax.plot([q["delta"]], [y], marker=mk, ms=4.6, mfc=mf, mec=c, mew=1.0, zorder=5)
        ax.set_xlim(*lim[m]); ax.set_ylim(-.5, 2.5); ax.set_xticks(tk[m]); ax.set_xticklabels([("−" if t < 0 else "") + (f"{abs(t):g}") for t in tk[m]])
        rich(fig, xs[i] + (w - 12) / 2, 19, ["Difference in "] + lab + [" (m)"]); panel(fig, xs[i] + (w - 12) / 2, 5, "abc"[i])
    for j, (a, b, _, _) in enumerate(rows):
        yc = y0 + h * (2 - j + .5) / 3; rich(fig, 112, yc + 1.5, a, ha="right"); rich(fig, 112, yc - 8.5, b, ha="right", color="#565C64", size=S_TICK)
    legend(fig, FULL / 2, 136, [("clean input", dict(color=BLUE, marker="o")), ("noise level ρ = 6", dict(color=RED, marker="s", mfc="white"))], gap=18)
    save(fig, "fig_continuation")

def fig_highway():
    H = 180; fig = canvas(FULL, H); y0, h, w = 41, 98, 128; xs = (30, 215, 384); q = R["ngsim"]["regimes"]["mixed"]; hs = range(1, 6)
    ax = axes(fig, xs[0], y0, w, h); st = {"sess0": (BLUE, "o"), "sess1": (BLUE, "s"), "sess2": (BLUE, "^"), "sess3": (RED, "o"), "sess4": (RED, "s"), "sess5": (RED, "^")}
    for k, (c, m) in st.items(): ax.plot(hs, q["test"]["per_session"][k]["vec_rmse"], color=c, ls="-" if c == BLUE else (0, (3, 1.6)), marker=m, ms=4.4, mfc=c if c == BLUE else "white", mec=c, mew=0.9, lw=1.0)
    ends = sorted((q["test"]["per_session"][k]["vec_rmse"][4], n) for k, n in zip(st, ("80-1", "80-2", "80-3", "101-1", "101-2", "101-3"))); yy = []
    for v, n in ends: yy.append(max(v * h / 3.4 - 2.8, (yy[-1] + 8.4) if yy else -99))
    sh = (sum(v for v, _ in ends) * h / 3.4 - 2.8 * 6 - sum(yy)) / 6
    for (v, n), y in zip(ends, yy):
        rich(fig, xs[0] + 119, y0 + y + sh, n, ha="left", size=S_SUB); fig.add_artist(matplotlib.lines.Line2D([(xs[0] + 105.5) / FULL, (xs[0] + 117.5) / FULL], [(y0 + v * h / 3.4) / H, (y0 + y + sh + 2.8) / H], color=GRAY, lw=0.5))
    ax.set_xlim(.8, 6.1); ax.spines["bottom"].set_bounds(.8, 5.2); ax.set_ylim(0, 3.4); ax.set_xticks(list(hs)); ax.set_yticks(range(4)); rich(fig, xs[0] + w / 2, 19, "Horizon (s)"); rich(fig, 11, y0 + h / 2, "RMSE (m)", rot=90); panel(fig, xs[0] + w / 2, 5, "a")
    legend(fig, xs[0] + w / 2 + 6, 166, [("I-80", dict(color=BLUE)), ("US-101", dict(color=RED, ls=(0, (3, 1.6))))], gap=12)
    legend(fig, xs[0] + w / 2 + 6, 154, [("recording 1", dict(color="none", marker="o", mfc=GRAY, mec=GRAY)), ("2", dict(color="none", marker="s", mfc=GRAY, mec=GRAY)), ("3", dict(color="none", marker="^", mfc=GRAY, mec=GRAY))], gap=9, handle=6)
    ax = axes(fig, xs[1], y0, w, h); rg = q["test"]["per_regime"]; v = [rg[k]["vec_rmse"][4] for k in rg]; n = [rg[k]["n"] for k in rg]
    bars = ax.bar(range(3), v, width=.58, color=["#D3E0F0", "#9DBDDF", BLUE], edgecolor=INK, linewidth=0.6)
    for i in range(3): rich(fig, xs[1] + w * (i + .5) / 3, y0 + 5, f"{100 * n[i] / sum(n):.1f}", size=S_TICK, color="white" if i == 2 else INK)
    ax.axhline(q["test"]["vec_rmse"][4], color=RED, lw=1.0, ls=(0, (4, 2)))
    ax.set_xlim(-.5, 2.5); ax.set_ylim(0, 5.9); ax.set_xticks(range(3)); ax.set_xticklabels(("< 8", "8 to < 16", "≥ 16")); ax.set_yticks((0, 2, 4))
    rich(fig, xs[1] + w / 2, 19, "Speed at t = 0 (m/s)"); rich(fig, xs[1] - 14, y0 + h / 2, "RMSE at 5 s (m)", rot=90); panel(fig, xs[1] + w / 2, 5, "b")
    legend(fig, xs[1] + w / 2, 154, [("all windows", dict(color=RED, ls=(0, (4, 2)), lw=1.0)), ("share of windows in %", dict(color="none"))], gap=2, handle=13)
    ab = q["ablations"]; ax = axes(fig, xs[2], y0, w, h); G = lambda k: ab[k]["vec_rmse"]
    ax.plot(hs, G("full_heun4_2v_ref_block"), color=INK, lw=1.4)
    for k, c, m, ls, mf in (("noise_rho3_wo_filter", GOLD, "s", (0, (3, 1.6)), "white"), ("noise_rho3", GOLD, "s", "-", GOLD), ("noise_rho6_wo_filter", RED, "o", (0, (3, 1.6)), "white"), ("noise_rho6", RED, "o", "-", RED)): ax.plot(hs, G(k), color=c, ls=ls, marker=m, ms=3.8, mfc=mf, mec=c, mew=0.8, lw=1.2)
    ax.set_xlim(.8, 5.25); ax.set_ylim(0, 7.5); ax.set_xticks(list(hs)); ax.set_yticks((0, 2, 4, 6)); rich(fig, xs[2] + w / 2, 19, "Horizon (s)"); rich(fig, xs[2] - 14, y0 + h / 2, "RMSE (m)", rot=90); panel(fig, xs[2] + w / 2, 5, "c")
    legend(fig, xs[2] + w / 2, 166, [("clean", dict(color=INK, lw=1.4)), ("ρ = 3", dict(color=GOLD, patch=1)), ("ρ = 6", dict(color=RED, patch=1))], gap=9, handle=13)
    legend(fig, xs[2] + w / 2, 154, [("filter on", dict(color=GRAY)), ("filter off", dict(color=GRAY, ls=(0, (3, 1.6))))], gap=9, handle=15)
    save(fig, "fig_highway")

if __name__ == "__main__":
    for f in (fig_gate, fig_steps, fig_continuation, fig_highway):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: f(); print(f.__name__)
