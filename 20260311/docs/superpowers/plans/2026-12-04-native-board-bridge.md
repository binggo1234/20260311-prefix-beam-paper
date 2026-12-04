# Native single-board bridge implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Isolate strong single-board capability through our own full-order inventory driver.
**Architecture:** Add opt-in research `solver.py` with pure type packing/response decoding and an injected single-board backend. Add a small attributed C++ optimize adapter and CMake target; no changes to existing algorithms.
**Tech Stack:** Python3.9, pytest, C++14, existing PackingSolver0.1.1397/HiGHS build.
**Spec:** docs/superpowers/specs/2026-12-04-native-board-bridge-design.md

## Global constraints

F15 full624,2440x1220,trim5/tool6,0/90 rotations,no grain;60s/reserve6, no saved-layout seeds. Native algorithm attribution remains explicit. Preserve all user changes and prior artifacts.

## Review focus

Type over-consumption and duplicate identities;90-only rotation; malformed/nonintegral coordinates; mid-call deadline exhaustion; retaining complete initial after partial failure. Test each at the Python boundary, plus real C++ synthetic integration.

## Task1: Backend boundary and sequential order integration

- [x] Write Python tests first and observe missing implementation; write real native protocol checks and verify old CLI does not satisfy them.
- [x] Implement pack/decode, callable subprocess adapter and full-order solve; validate board before inventory debit and keep initial on failure.
- [x] Implement C++ one-board adapter using public native API, add target/CTest, build and run synthetic integration; run full pytest.
- [x] Freeze code/binary/input and run current contour versus native-board bridge once each, serial60s; verify complete source geometry and common initial.
- [x] Independently review code/results, publish anonymous results and source references, commit/push only task files.

Execution:18bridge tests,694full pass3skip,7CTest pass. Review findings fixed in one RED/GREEN pass; directory privacy promoted to Important. Original pair85/82 preserved with exact source snapshots. Separately frozen final pair85/82, bridge8.908s,624source-valid items,82/82native pattern matches. No independent82 or prefix gain claim. Final task files isolated for authorized commit/push.
