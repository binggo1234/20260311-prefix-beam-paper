# Standalone typed contour implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Reproduce strong single-board search in project-owned code with zero PackingSolver runtime dependency, and validate full F15.
**Architecture:** Standard C++14 typed frontier and bounded-history beam kernel; stdin/stdout protocol; Python source mapping and full-order driver reuse our validated geometry primitives only.
**Tech Stack:** C++14 standard library, system C++ compiler, Python3.9, pytest. No native upstream headers, libraries or binaries.
**Spec:** docs/superpowers/specs/2026-12-04-standalone-typed-contour-design.md

## Global constraints

Keep profit exponent1.1, guide5, widths1/128, X/Y, factory trim5/tool6, all624 identities,60s/reserve6. Keep upstream attribution, user changes, existing algorithms and prior outputs. No historical layout input or prefix/feedback additions.

## Review focus

Canonical duplicate/rotation identities; pointwise dominance requires exactly equal counts; full-width/height boundary insertions; integer overflow and input rejection; shared cutoff/complete-incumbent retention. Cover these through synthetic core/boundary tests, source reconstruction and frozen full-order audits.

## Task1: Independent typed core and order entry

- [x] Write Python/API/core regression tests and observe missing implementation failure.
- [x] Implement C++ kernel and plain protocol; compile without upstream paths; run real synthetic tests and full pytest.
- [x] Execute the two frozen single-board diagnostics; retain the first timeout, the separately scoped debug result and the second target success, without replacing failed observations.
- [x] Freeze implementation/binary/input and run a full F15 independent trial under60/6; keep all outcomes and avoid bridge dependency.
- [x] Fresh read-only review; resolve Important findings, observe the numerical regression RED/GREEN, record iterator reproduction limits, and verify final code/results with provenance.
- [x] Publish and push task files only.

## Execution result

Initial standalone version: CURRENT85 / STANDALONE82,624 parts. After one review/fix pass, separately frozen confirmation: CURRENT85 / STANDALONE82,93.901364% net utilization,10.078079s standalone. Same86-board initial and60s/reserve6 protocol; no search tuning. All82 subprocesses use only the project-built standard-C++ core. Original outcomes and source snapshots remain in private QA.

Two Important findings fixed: history iterator invalidation (safe index loop; old crash not reproduced), and floating profit ties losing complete children (RED1 piece → GREEN2 pieces; node and axis selection fixed). Eight standalone tests and full suite702 passed/3 skipped;24 sanitizer cases passed with geometry checks. Deferred Minor: response direction/interruption header enumeration. No prefix gain or algorithmic novelty claimed. Full report: `docs/development/standalone-typed-contour-20261204.md`.
