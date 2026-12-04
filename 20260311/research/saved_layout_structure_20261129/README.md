# Saved-layout structural comparison

This research-only helper compares two already completed layouts under interchangeable same-shape copies and board relabeling. It never constructs or decodes a packing. See the [factory analysis](../../docs/development/factory-witness-structure-results-20261129.md).

Inputs to `compare(shapes, old, new)` use0.01mm integer units: nominal source `[width,height]` pairs,1-based source UIDs, and placement dictionaries containing `uid,board,x,y,w,h`. Placements carry the6mm tool envelope; the original2440x1220stock has5mm trim. The helper verifies full identity, dimensions/rotations, boundary and nonoverlap before comparing.

For each old/new board pair, its weight is the multiset intersection count of canonical nominal shapes. SciPy maximum-weight assignment finds the largest number of copies that can keep a paired board group. Total parts minus this optimum is the minimum regrouping between these two particular snapshots, allowing arbitrary board labels and same-shape copy matching. It is not a lower bound for every packing at the new board count. Physical long-axis orientation changes are separately minimized by shape marginals; those minima must not be added or assumed simultaneously attainable by one correspondence.

`structure.py` and `checks_structure.py` are byte-identical archives of the qualified private helper/tests (the test filename is changed). SciPy is an optional analysis dependency, not a production dependency. The synthetic checks are explicitly invoked rather than collected by the default production test suite:

```sh
python3 -m pip install -r research/saved_layout_structure_20261129/requirements-analysis.txt
python3 research/saved_layout_structure_20261129/checks_structure.py
```

Nine hand-derived checks cover non-greedy optimum, rectangular matching, label/copy symmetry, physical orientation, invalid identity and invalid geometry. The analysis used existing SciPy1.13.1/NumPy2.0.2 under Python3.9.6; no environment installation was needed. Original factory dimensions, identity mappings, detailed matches, coordinates and the operational saved-data script remain private. The public helper and anonymous summaries are not a complete end-to-end experiment package. No new packing calls, production default changes or prefix-limit changes are included.
