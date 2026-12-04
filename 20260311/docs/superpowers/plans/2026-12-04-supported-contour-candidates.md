# Supported contour candidates implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Eliminate unsupported coordinate work without changing legal action order.
**Architecture:** Modify only the two coordinate-set expressions in `_actions`. Keep zero and placed edges; no interface or dependency additions.
**Tech Stack:** Python 3.9, pytest, standard-library private diagnostics.
**Spec:** docs/superpowers/specs/2026-12-04-supported-contour-candidates-design.md

## Global constraints

Factory trim 5mm/tool 6mm, profit exponent 1.1, guide, X/Y, q1 to 128, total budget and prefix restrictions remain. Preserve user third-party changes. No upstream implementation copied.

## Review focus

Zero coordinates, walls coincident with placed edges, floating seeds, disabled rotation and shared deadlines. Root work test, independent grid oracle, fixed-work differential checks and existing seed/deadline tests cover these cases.

## Task 1: Supported coordinate traversal

Files: `src/inrp/contour_constructor.py`, `tests/test_contour_constructor.py`, `docs/development/contour-supported-candidates-20261204.md`.

- [x] Add a root finite-work budget regression; observe failure on old code. Add an independent grid oracle for direction, rotation, tool geometry and seeds.
- [x] Change the two coordinate sets; run targeted tests and the whole suite.
- [x] Freeze old/new source; compare action order, states and fixed work on the two saved real subproblems. Run paired fixed-work timing and the original 3-second protocol, with all results retained.
- [x] Run F15 once per old/new version at 60 seconds, reserve 6; verify common initial and complete geometry. Preserve failures and interruptions.
- [x] Review the change, record reference and all material results, verify protection hashes, commit and push only task files.

Execution record: 57 targeted and 676 full-suite checks passed, 3 existing skips; 49,434 child states and top128 ordering matched. The 160-expansion comparisons use a cap; actual reached counts were not separately saved. Fresh review found no Critical/Important findings and noted only that accounting limitation. Full F15 old/new both85, same final geometry and initial hash. No material savings. Task files are isolated from user third-party edits for the authorized commit/push.
