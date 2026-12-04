# External factory layout-potential probe

The [probe report](../../docs/development/factory-external-potential-results-20261129.md) records four fixed exposed factory tasks run through the existing [PackingSolver rectangle solver](https://fontanf.github.io/packingsolver/rectangle.html), PyPI version0.1.1397, in a separate Python3.12 environment. It returned valid82/93-sheet layouts on two tasks and no complete solution on the other two. This is an external reference, not a new project solver or a restricted-prefix improvement.

`adapter.py` and `test_adapter.py` are byte-identical archives of the qualified local conversion and saved-certificate audit. The adapter uses exact0.01mm integer units: a2440x1220sheet with5mm trims becomes a2430x1210bin; each nominal item becomes a(w+6,h+6)tool envelope; saved coordinates are translated by(+5,+5)mm. It rejects unrepresented precision, incomplete inventories, wrong envelopes, overlaps and boundary violations, and expands repeated bin patterns while assigning every original row UID once. It aggregates only equal original oriented dimensions, with90degree rotations permitted. Product utilization excludes cutter area.

The synthetic tests require only the standard library and do not invoke PackingSolver or use customer data:

```sh
python3 -m unittest discover -s research/factory_external_probe_20261129 -p test_adapter.py
```

The isolated installation, operational worker, original input mappings, full certificates and independent saved-only review stay in local QA. Anonymous summaries and this adapter are not a complete end-to-end reproduction package. No external binary, customer coordinates, factory identifiers or manuscript are distributed; production dependencies/defaults are unchanged.
