"""Print the main result tables from results/aggregate.json."""
import json
from pathlib import Path

R = json.load(open(Path(__file__).resolve().parents[1] / "results/aggregate.json"))
M = ("minADE5", "minADE1", "minFDE1")


def show(title, head, rows):
    print("\n" + title)
    cells = [head] + [[c if isinstance(c, str) else f"{c:.4f}" for c in r] for r in rows]
    w = [max(len(r[i]) for r in cells) for i in range(len(head))]
    for r in cells:
        print("  " + "  ".join(c.ljust(w[0]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r)))


co = R["paired"]["cohorts"]
names = {"500_100p": "475 scenes", "700_100p": "660 scenes", "500_60p": "285 scenes", "700_60p": "396 scenes"}
show("Urban cohorts, mean and standard deviation over three related runs (m)", ["cohort"] + [f"{m} {s}" for m in M for s in ("mean", "sd")],
     [[f"{names[c]}, {r}"] + [q[m][k] for m in M for k in ("window_mean", "window_sd")] for c, v in co.items() for r, q in v.items()])
show("Solver study, frozen urban model (m)", ["solver", "NFE"] + [f"{r} {m}" for r in ("clean", "rho6") for m in M],
     [[k, str(v["nfe"])] + [v[r][m] for r in ("clean", "rho6") for m in M] for k, v in R["nus"]["ode_sweep"].items()])
show("Noise study, frozen urban model (m)", ["rho / setting"] + list(M), [[f"{r} {s}"] + [q[m] for m in M] for r, v in R["nus"]["noise_curve"].items() for s, q in v.items()])
show("Highway test RMSE (m)", ["test"] + [f"{h} s" for h in range(1, 6)], [[k] + v["test"]["vec_rmse"] for k, v in R["ngsim"]["regimes"].items()])
show("Highway solver and component tests (m)", ["setting"] + [f"{h} s" for h in range(1, 6)], [[k] + v["vec_rmse"] for k, v in R["ngsim"]["regimes"]["mixed"]["ablations"].items()])
