# Project order driver + PackingSolver single-board backend

This is an explicitly attributed research bridge. Python owns the complete initial solution, sequential remaining demand, type-to-UID allocation and final source verification. The C++ executable calls **PackingSolver 0.1.1397** `rectangle::optimize` on one-bin Knapsack subproblems. There is no native whole-order SVC or column-generation call in this driver. It is not an independent implementation of the native search, a novel algorithm, or evidence that prefixes help.

Existing TYPE, contour and default solver entry points are unchanged. The backend preserves the source/licensing of the existing vendored dependency; project code only calls its public API. See the [upstream repository](https://github.com/fontanf/packingsolver) and the fixed source under `third_party/packingsolver-0.1.1397`.

## Build and verify

Use the existing native build configuration (CMake >=3.28, C++14, HiGHS):

```sh
cmake -S research/native_prefix_session_20261130 -B /tmp/native-board-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/native-board-build --target native_board -j 2
ctest --test-dir /tmp/native-board-build -R native_board_bridge_checks --output-on-failure
python3 -m pytest -q tests/test_native_board_bridge.py
```

The C++ entry accepts `native_board input.json new_output.json search_seconds`. Input is the fixed native one-bin Knapsack JSON. Its output is a valid nonempty subset when available; it need not contain every remaining item or prove maximal closure. The settings are guide5, q128/MS16, no entry reduction/postprocess, and NotAnytimeDeterministic. Automatic native single-board backend/direction selection and auxiliary work remain active.

## Python API

From the project root with `PYTHONPATH=src`:

```python
import json
from pathlib import Path
from inrp.budget import TotalBudget
from inrp.independent_constructor import parse_request
from research.native_board_bridge_20261204.solver import NativeBoardBackend, solve

budget = TotalBudget(60, 6)  # Start before input preparation.
data = parse_request(json.loads(Path("request.json").read_text()))
backend = NativeBoardBackend("/tmp/native-board-build/native_board",
                             Path("new_private_board_calls"))
result = solve(data, budget, backend=backend, request_scope="unique-order-scope")
```

The call directory must not exist and is created with owner-only access (`0700`): it contains actual type dimensions, output coordinates and process logs. Native certificates use exclusive creation (`0600`); an existing path, including a dangling symlink, is not overwritten. A fresh subprocess is launched per board; input preparation, launch, output and verification are charged to the same parent search deadline, with the closing reserve held for whole-order verification/output. Backend failure or deadline exhaustion retains the validated complete initial incumbent. A complete valid candidate replaces it only with strictly fewer boards. Failure artifacts are preserved.

`pack_types` keeps the first-seen type order and groups exact envelope geometry/orientation; `decode_pattern` checks type multiplicities, integer coordinates, rotations and physical non-overlap before any demand is deducted. Single allowed90-degree orientation is normalized for native input and restored for the source certificate. Every output piece receives a distinct original UID from the current remaining inventory.

`candidate_complete`, `candidate_boards`, `candidate_items_packed`, `board_calls`, `backend_error` and `interrupted` distinguish successful full-order construction from incomplete native work and initial fallback. A returned full result alone does not mean the backend candidate succeeded. No historical witness certificate is read by the driver.
