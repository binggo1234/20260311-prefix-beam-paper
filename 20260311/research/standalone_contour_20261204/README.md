# Standalone project typed-contour solver

This is the project implementation, not the native bridge. The C++ kernel uses only the C++14 standard library; it does not include/link PackingSolver or TreeSearchSolver and does not invoke their executables. Their typed-contour and beam-search mechanisms are [explicit algorithm references](REFERENCES.md), not claimed as new ideas.

The prototype covers one rectangular stock geometry, exact integer tool envelopes, copies, 0/90-degree orientation, fixed area-power1.1 profits, guide5 and width1→128 search. X/Y execute under one monotonic cutoff; equal rounded profit favors more pieces, then X. It retains uncovered interval origins and dominance limits; history compares states only when their complete type-copy vectors agree. It is a different search family from the old Python edge-intersection module, not an equivalent optimization of that family. Defects, resources, unloading, fixed-prefix seeds, variable stock and global value correction are outside this implementation.

## Build and run from the project root

```sh
PYTHONPATH=src python3 -c 'from research.standalone_contour_20261204.solver import build; build("/tmp/project-contour-core")'
python3 -m pytest -q tests/test_standalone_contour.py
```

Only a system `c++` compiler is needed. `build` refuses an existing output and uses standard include/link paths. The produced binary consumes the `IC1` plain-text stdin protocol and emits a checked subset certificate on stdout; there is no external JSON library.

```python
import json
from pathlib import Path
from inrp.budget import TotalBudget
from inrp.independent_constructor import parse_request
from research.standalone_contour_20261204.solver import Backend, solve

budget = TotalBudget(60, 6)
data = parse_request(json.loads(Path("request.json").read_text()))
result = solve(data, budget,
               backend=Backend("/tmp/project-contour-core", "new_private_calls"),
               request_scope="unique-order")
```

The Python source mapping and full-order logic live in `src/inrp/board_order.py`. They preserve the existing three-rule complete initial, debit each UID only after board validation, and adopt a search candidate only after complete source verification with strictly fewer boards. Partial/failed work retains the complete initial. Calls, mapping, startup and validation use the parent budget; private call directories are owner-only. Output metadata distinguishes candidate success from fallback. No automatic prefix selection is added.

Implementation limits: positive lengths up to10^9 ticks, <=100,000 types/items, finite positive profits <=10^100 and per-core allowance <=86,400seconds. These are interface safety limits, not claims of practical scalability at the maximum. A valid subset does not imply maximal closure or optimality. Expanding these limits or feature scope needs separate validation.

The wrapper validates the returned source geometry and inventory. Strict enumeration checks for the response direction and interruption header are deferred; use the known project-built binary, rather than an arbitrary protocol producer.
