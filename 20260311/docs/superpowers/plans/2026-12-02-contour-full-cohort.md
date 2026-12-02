# Full factory contour cohort implementation plan

> Execute inline with test-driven-development and verification-before-completion; prior user authorization is to continue autonomously and update GitHub.

**Goal:** Attempt all 27 frozen factory tasks with the current contour core and a full-order TYPE control, retaining complete feasible incumbents and every failure.

**Architecture:** Add `inrp.contour_order.solve` as an opt-in sequential-board experimental driver. It shares the existing three greedy initial orders, then calls unchanged q1→128 contour completion in X/Y per board using parent-bounded slices. Keep the best complete layout, and report unfinished contour candidates separately. No default entry-point change.

**Tech stack:** Existing Python3.9 standard library, independent_constructor, contour_constructor, TotalBudget, pytest.

## Constraints and review focus

Frozen 27 tasks/39,267 parts from user data; Fleng/Fwidth nominal dimensions, 2440×1220mm, trim5/tool6, rotation allowed/no grain. Preserve source Upi plus unique row copy mapping. Same grouped request byte-for-byte within each pair; same three initial order rules with duplicate sequences removed, and same hashes. 60s/order/arm including input and output, reserve6s, serial alternating pair order, one run/arm; no tuning or rescue. q1→128/profit/guide/candidates/ties/prefix unchanged. Cap each board at3s or its proportional share of remaining search budget using remaining envelope-area lower bound; X half, Y rest. This allocation is a new driver policy, not an established optimal allocation. Do not mix up complete incumbents, complete contour candidates, partial search and timeouts. Actual evaluation counts differ; same cap is not equal work. Source customer data, coordinates and mappings stay QA. User third_party edits/manuscript untouched.

### Task1: minimal full-order driver

- [x] Tests first: real two-board identity/rotation/trim/tool layout, identical initial hash against TYPE, no automatic prefix, invalid scope/parameters, parent slice never resets deadline, forced candidate expiry preserves full initial, no fabricated partial completion.
- [x] Run red; add `src/inrp/contour_order.py`; run targeted and full tests. No edits to either existing constructor.

### Task2: frozen cohort run

- [x] Generate and source-verify 27 grouped requests; freeze input/source/test/driver hashes and schedule before execution. Serial54 runs with70s process timeout and exclusive artifacts.
- [x] Audit every successful final layout independently against original dimensions/row identities/rotations/envelopes; audit complete contour candidates and source coverage; preserve failures without rerunning.
- [x] Summarize per-task boards, net utilization, actual time and completion/source; compare both raw candidate status and complete final incumbent. Aggregate by total product area / total stock area. Prior82/93 are known references only, not new inputs or same-run controls.
- [x] Fresh read-only review, tests/checks, preservation receipt, publish anonymous CSV/JSON/report and push. No manuscript edits.

Ruling: user requests full cohort now; connect the unchanged single-board core rather than silently substitute the old complete constructor. New driver and allocation are explicit experimental integration, not prefix innovation. No unsupported flush-coordinate optimization in this batch.

## Execution record

Task1 complete:9RED→GREEN checks,full suite658passed3skipped. One read-only review checked17synthetics;P2missing terminal-board trace was reproduced and fixed withcontour_failed_board. Existing constructors unchanged.
Task2 complete:54/54passed,27same-initial pairs;10complete contour candidates independently audited. TYPE5346 vs contour5381,2wins11ties14losses,net35extra boards; aggregate net utilization90.780699% vs90.190228%. Independent saved-only auditor rejected5corruptions. All frozen dependencies/protected files unchanged. Source/certificates private, anonymousCSV/JSON/report published.
Ruling: keepTYPEasstrongcontrol; the newdriver's allocation did not ensure contour completion(17incomplete). Do not promote this configuration or infer prefix value from it. No unsupported-coordinate optimization, parameter rescue or manuscript edit.

Saved-accounting review complete: original27CSV area14446815761.40mm²,54output hashes,27initial hashes,weighted utilization and2/11/14 outcome independently confirmed. F23 deduplicates all3initial rules to1actual construction; public wording corrected.
