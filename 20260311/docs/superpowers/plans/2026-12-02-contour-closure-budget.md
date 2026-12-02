# Selected-board closure and basic-first budget implementation plan

> Execute inline with test-driven-development and verification-before-completion. The user has opted out of clarification loops and authorized autonomous implementation/experiments/GitHub updates.

**Goal:** Repair irreversible sealing of incomplete selected states and prevent optional wide search from starving the first complete contour construction.

**Architecture:** Add `finish_board` to the existing contour module. It validates a fixed seed, repeatedly selects the existing q1 guide/tie-best extension, and returns an explicit closed/interrupted result. The order driver first builds an entire closed basic contour pass under the common search deadline, then attempts an independent optional wide pass using remaining time. Every wide subset is finished before consideration; a previously closed per-board basic candidate and complete whole-order incumbents remain protected.

**Tech stack:** Python3.9 standard library, existing contour/independent modules, TotalBudget, pytest.

**Spec:** Prior `docs/development/packingsolver-code-gap-map-20261202.md` P0 items plus user's request to proceed. No new profit, guide, candidate family, prefix, Reduction, SVC or CG. This changes completion/driver policy, not just runtime cost.

## Constraints and review focus

Preserve core search's profit/guide/actions/ties and scope/identity binding. `finish_board` uses those existing guide/tie rules for greedy extension and never moves the seed. Closed means no remaining-input legal action under current candidate family (or no items remain); interruption cannot assert closure. A q1-completed label is insufficient. No area-lower-bound time division. Whole basic construction precedes optional whole wide construction; optional wide per-board cap remains3s, X half/Y rest, all parent-bounded. Do not change shared budget.py, TYPE core, manuscript, or user third_party edits. Store stage times, both passes, selected geometry and failure detail privately; never claim partial candidates as complete.

### Task1: closure contract

- [x] Write tests for fixed seed X/Y/tool geometry, exhausted-but-not-all-input-packed board, search-call interruption, forged/cross-scope state, absent budget, and all-items closure.
- [x] Run red; implement `finish_board(data,budget,*,request_scope=None,state=None,direction=None)` returning BoardCompletion with `closed`, `interrupted`, role/count metadata; run targeted/full tests.

### Task2: basic-first full-order driver

- [x] Write tests that tiny optional search allowance cannot starve the complete basic candidate; every stored sealed state has no legal append; parent expiry preserves full initial and does not count unfinished board; preserve common initial hash and deterministic strict-gain path.
- [x] Implement shared private whole-pass routine for basic/wide, retain complete basic before wide, compare complete pass board counts, expose basic/wide/selected-stage flags, phase times and original selected geometry. Wide builds closed basic board, tries existing search, finishes returned state, and compares only closed candidates by original profit key.
- [x] Run targeted/full tests and fresh read-only review; fix concrete issues via RED→GREEN. Run old32 insertion witness closure regression privately, without claiming board savings.

### Task3: frozen all27 paired validation

- [x] Freeze implementation/tests, byte-identical old27 requests/source hashes and54-run schedule. SameTYPE control,60s/6s close/70s watchdog, serial alternating arms, one cold run each; no tuning/rescue.
- [x] Independently audit all final layouts, all complete contour passes and sealed states against original source. Count basic completion, optional wide completion, selected complete candidate and final source separately; keep all failures and compare27 matching initial hashes.
- [x] Publish anonymous per-case/aggregate results, code and limitations, preserving old5381/5346 record; verify push and protected files.

Ruling: basic-first is a whole-order two-pass policy, avoiding new guessed per-board minimum time or a new profit threshold. It spends repeated work in the optional pass; timing and all evaluations must include that cost. Zero append omissions does not prove global optimality or guarantee fewer boards.

Execution: closure/driver RED→GREEN complete,667passed3skipped;18synthetic/60sealed-state read-only review clean, wide-retention mutation rejected; old32witnesses closed. Frozen54/54passed,4638sealedstates/0append,16basiccomplete,wideonlysingleitemF23complete/selectedwide0. TYPE5346 vs new5374,0W14T13L; candidateclosure passes, material/budget efficacy gate fails. No tuning or rescue, all old outputs/source/protected files preserved.
