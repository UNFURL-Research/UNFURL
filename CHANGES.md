# Relation to the evaluated code

## Extracted definitions
`common.py`, `urban.py`, `urban_objectives.py`, `highway_common.py`, `highway.py` and `highway_gate.py` contain the
definitions that produced the reported results. Comments and docstrings were removed, internal module prefixes were
dropped, and classes and functions were renamed. No statement, constant, attribute or parameter name was changed, so
parameter shapes and state-dictionary keys are those of the evaluated models. The syntax trees were compared with the
archived sources after the same renaming.

Known behavior that was kept on purpose:
* The gate evaluates its statistic a second time without the width condition if no window of a batch is flagged. The
  result for one window can therefore depend on the other windows (`tests/test_gate.py`).
* If any window of a batch is open, all windows are encoded by a second path that reads the target heading from the
  input and uses a stricter visibility mask (`tests/test_gate.py`).
* The scoring head has a hidden width of 51,200, because its feed-forward layer receives a width where it expects a factor.
* "Low threshold" (stored thresholds set to zero) keeps a floor of 0.015 m^2 in the main branch.

## Helpers written for the release
* `resampling.py`: the four procedures are those of the evaluation. Validation was added in front of them. Earlier,
  a non-finite input produced a non-finite effect together with the smallest possible p-value. Now non-finite values,
  wrong shapes, missing or invalid identifiers, negative squared errors, non-positive counts and fewer than 100 draws
  raise an error. Integer input is converted to double precision before any difference, because unsigned types wrapped
  around in the original code. Valid floating-point input gives identical numbers (`tests/test_resampling.py`).
* `analysis.py`: closed-form quantities of the propositions, with domain checks (`tests/test_analysis.py`). Not used by
  the models.
* `scripts/`: tables and figures from `results/aggregate.json`.
