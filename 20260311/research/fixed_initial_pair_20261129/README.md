# Fixed initial-anchor ordered-pair reference

`pair_stream.py` and its six synthetic tests are byte-identical archives of the composition used in the [full factory comparison](../../docs/development/factory-strong-pair-results-20261129.md). This is a standard reference, not a new selector or a production solver registration.

The worker captured `solver.global_best_sequence` once after the two common initializers, then called `fixed_initial_pairs(solver, arm, h, direct_pairs(h, seed))` for the PAIR arm. The unchanged [`direct_pairs`](../frozen_prefix_feedback_20261126/policy.py) samples ordered distinct-UID pairs uniformly without replacement. Each pair moves to the front; remaining UIDs retain the captured initializer order. Improvements do not update that anchor. The existing reference supplied the decoder, initial cache, full-sequence deduplication, counters, deadlines, receipts and export. SINGLE used the archived [single-item composition](../fixed_initial_anchor_20261127/README.md).

A pair whose second UID is the first remaining anchor UID gives a full sequence also representable by a single-item prefix. The experiment retained and tagged these cases; merely generating two UIDs is not proof of an irreducible joint effect. The selected initializer must preserve the full UID inventory.

Run from the project root:

```sh
python3 -m pytest -q research/fixed_initial_pair_20261129/test_pair_stream.py
```

The tests verify completion order, frozen-anchor behavior and rejected invalid inputs. They do not run factory orders. Customer inputs, mappings, UID/layout traces, the operational worker and saved-only audit stay in local QA; these files and anonymous tables are not a complete end-to-end reproduction package. Production defaults are unchanged.
