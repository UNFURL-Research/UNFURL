# UNFURL: Unrolled Flow Using Road Lookups

Code for the paper "UNFURL: Unrolled Flow Using Road Lookups for Vehicle Trajectory Prediction".

UNFURL moves road-anchored trajectory proposals to predictions with a learned velocity field. The field looks up the
road at the current waypoints at every solver step and is trained through the unrolled solver.

## Contents
| Path | Content |
|---|---|
| `unfurl/urban.py`, `unfurl/common.py` | urban model: noise gate, tangent-frame smoother, proposals, velocity field, scores, view averaging |
| `unfurl/highway.py`, `unfurl/highway_common.py` | highway model: corridor encoder, jerk rollout, velocity field, road fields |
| `unfurl/highway_gate.py` | noise filter used only in the highway noise test |
| `unfurl/urban_objectives.py`, `highway_objective` in `unfurl/highway.py` | training losses |
| `unfurl/resampling.py` | bootstrap intervals and sign-flip tests |
| `unfurl/analysis.py` | closed-form results of the propositions |
| `configs/` | settings of every training run, thresholds and trained smoother penalties |
| `results/aggregate.json` | aggregate results behind all tables and data figures |
| `scripts/` | print tables and redraw the four data figures |
| `tests/` | focused tests with constructed inputs and random weights |

`CHANGES.md` describes how these files relate to the evaluated code.

## Use
```
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/print_tables.py
python scripts/plot_figures.py
```
The figure layout is tuned for Times New Roman. Set `UNFURL_FONT` to a font file if it is not found.

## What is not included
No data, trained weights, per-scene errors, trajectories or data-preparation scripts are included, so the package does
not reproduce the benchmark numbers by itself. `highway_common.NGSIMWindows` documents the array layout that the highway
model expects. The urban models expect the tensors listed below.

| Tensor | Shape per window | Meaning |
|---|---|---|
| `H5` | 33, 5, 5 | x, y, visibility, cos and sin of heading, target first |
| `AS` | 33, 3 | two size values and class index |
| `state` | 3 | target speed, acceleration, curvature |
| `O`, `OC`, `OM` | 16, 6 / 16 / 16 | static objects, class, mask |
| `L`, `LF`, `LM`, `LE`, `LX` | lanes, 10, 4 / lanes, 10 / lanes / lanes, 8 / lanes, 2 | points with tangents, flags, mask, edge flags, width with validity |
| `ME`, `MEF`, `MEM` | elements, 10, 4 / elements, 11 / elements | semantic elements, flags, mask |

## Notes for users
* The highway objective and all checkpoint scores use the errors published for SWIFT (IEEE TPAMI 2026) as fixed scales.
* The step count of the solver is part of the trained model. Changing it after training can increase the error.
* The start of the 660-scene runs in `configs/urban_continuations.json` (stage C) is a reconstruction from indirect
  evidence. No log records which checkpoint was loaded.
* The highway noise test perturbs tracks only. The road fields come from clean recordings.

No license file is included. The repository contains no license grant.
