"""Metered existing-prefix search with the vendored default combination backend."""
import argparse
from dataclasses import asdict
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import time


def units(value):
    number = Decimal(str(value)) * 100
    rounded = number.to_integral_value()
    if not number.is_finite() or abs(number-rounded) > Decimal('0.00001'):
        raise ValueError('geometry must be representable in 0.01 mm units')
    return int(rounded)


def instance_payload(spec):
    bins = []
    for board in spec['bin_types']:
        bins.append(dict(x=board['x'], y=board['y'], copies=board['copies'], cost=board['cost'],
                         defects=[dict(x=d['x'], y=d['y'], width=d['w'], height=d['h'])
                                  for d in board['defects']]))
    return dict(objective='variable-sized-bin-packing', bin_types=bins, item_types=spec['item_types'])


def write_new(path, payload):
    with path.open('x') as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write('\n')


def run(request, executable, output_directory, *, mode='PAIR', max_evaluations=1,
        total_s=None, prefixes=None, started_at=None):
    started = time.perf_counter() if started_at is None else started_at
    from inrp.budget import TotalBudget, BudgetExpired
    from inrp.handoff import _validate_request, _build_solver_input, _build_solver_config
    from inrp.mcts import RecedingHorizonMCTS
    from inrp.ordering import baseline_sequence, short_edge_sequence
    from inrp.sequence_reference import _prefix_stream
    from research.prefix_packingsolver_interface_20261130.completion import build, audit, validate

    if mode not in ('DIRECT', 'SINGLE', 'PAIR'):
        raise ValueError('mode must be DIRECT, SINGLE or PAIR')
    if type(max_evaluations) is not int or max_evaluations < 1:
        raise ValueError('positive evaluation limit required')
    _validate_request(request)
    if not request.allow_rotation or any(set(p.allowed_rotations_deg) != {0, 90} for p in request.parts):
        raise ValueError('this factory integration requires unrestricted 0/90 degree rotations')
    executable = Path(executable).resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    total = float(request.time_limit_s if total_s is None else total_s)
    budget = TotalBudget(total, min(6.0, total * 0.1), started_at=started)
    folder = Path(output_directory).resolve()
    folder.mkdir()
    write_new(folder/'request.json', asdict(request))
    parts, _ = _build_solver_input(request)
    parts, cfg = _build_solver_config(request, parts)
    cfg.FORMAL_TOTAL_DEADLINE = budget.deadline
    cfg.FORMAL_CLOSING_RESERVE_S = budget.closing_reserve_s
    solver = RecedingHorizonMCTS(parts, cfg, request.seed)
    solver._configure_solve_deadlines()
    trim = units(request.trim_mm)
    width = units(request.board_width_mm) - 2*trim
    height = units(request.board_height_mm) - 2*trim
    shapes = {p.uid: (units(p.w), units(p.h)) for p in parts}

    def capture(sequence):
        snapshot, _ = solver.decoder.replay_order(sequence, deadline=budget.search_deadline)
        return [dict(uid=p.uid, board=b.bid, x=units(p.rect.x)-trim, y=units(p.rect.y)-trim,
                     w=units(p.rect.w), h=units(p.rect.h)) for b in snapshot.boards for p in b.placed]

    initial = []
    for order in (baseline_sequence(parts), short_edge_sequence(parts)):
        try:
            placed = capture(order)
        except BudgetExpired:
            if initial:
                break
            raise
        initial.append(dict(sequence=list(order), boards=validate(shapes, placed, width, height),
                            placements=placed, source='common_initial'))
    write_new(folder/'initial.json', initial)
    best = min(initial, key=lambda r: r['boards'])
    if prefixes is None:
        prefixes = [()] if mode == 'DIRECT' else (p['prefix'] for p, _ in _prefix_stream(solver, mode, short_edge_sequence(parts)))
    limit = 1 if mode == 'DIRECT' else max_evaluations
    seen = set()
    records = []
    native_calls = 0
    attempts = 0
    stop = 'evaluation_limit'
    stream = iter(prefixes)
    while len(records) < limit:
        if attempts >= max(16, 4*limit):
            stop = 'proposal_limit'
            break
        if budget.search_remaining_s() <= 1:
            stop = 'deadline'
            break
        try:
            proposed = next(stream)
        except StopIteration:
            stop = 'candidate_exhausted'
            break
        attempts += 1
        prefix = tuple(proposed)
        if len(prefix) > 2 or len(set(prefix)) != len(prefix) or any(type(u) is not int or u not in shapes for u in prefix):
            raise ValueError('prefix must contain at most two distinct requested UIDs')
        if prefix in seen:
            continue
        seen.add(prefix)
        if budget.search_remaining_s() <= 1:
            stop = 'deadline'
            break
        try:
            placed = capture(prefix)
        except BudgetExpired:
            stop = 'deadline'
            break
        spec = build(shapes, placed, width, height)
        index = len(records)+1
        record = dict(index=index, prefix=list(prefix), complete=False)
        child_prefix = folder/f'candidate_{index}'
        if not spec['item_types']:
            record.update(complete=True, boards=validate(shapes, placed, width, height),
                          placements=placed, status='prefix_covers_order', native_called=False)
        else:
            input_path = folder/f'candidate_{index}.input.json'
            write_new(input_path, instance_payload(spec))
            allowance = budget.search_remaining_s() / (limit-len(records)) - 0.5
            if allowance <= 0:
                stop = 'deadline'
                break
            native_calls += 1
            record.update(native_called=True, allowance_s=allowance)
            try:
                with (folder/f'candidate_{index}.log').open('x') as log:
                    process = subprocess.run([str(executable), str(input_path), str(child_prefix), str(allowance)],
                                             stdout=log, stderr=subprocess.STDOUT,
                                             timeout=min(allowance+1, budget.remaining_s()))
                record['exit_code'] = process.returncode
                if process.returncode == 0:
                    native = json.loads(child_prefix.with_suffix('.json').read_text())
                    record['native'] = native
                    if native['full'] and native['feasible']:
                        assembled = audit(spec, child_prefix.with_suffix('.csv').read_text())
                        if assembled['placements'][:len(placed)] != placed:
                            raise ValueError('prefix placements changed')
                        record.update(assembled, complete=True, status='completed')
                    else:
                        record['status'] = 'incomplete'
                else:
                    record['status'] = 'backend_failed'
            except subprocess.TimeoutExpired:
                record['status'] = 'backend_timeout'
            except (ValueError, KeyError, OSError) as error:
                record.update(status='invalid_backend_result', error=str(error))
        record['elapsed_s'] = budget.elapsed_s()
        if record['complete'] and record['boards'] < best['boards']:
            best = record
        records.append(record)
        write_new(folder/f'candidate_{index}.verified.json', record)
    budget.require_open('prefix_result_export')
    area = sum(p.nominal_width_mm*p.nominal_height_mm for p in request.parts)
    result = dict(mode=mode, initial_boards=[r['boards'] for r in initial], evaluations=records,
                  max_evaluations=limit, native_calls=native_calls, proposals=attempts, stop_reason=stop,
                  best_boards=best['boards'], best_placements=best['placements'],
                  best_prefix=best.get('prefix', []), best_source=best.get('source', 'prefix_completion'),
                  net_utilization_pct=100*area/(request.board_width_mm*request.board_height_mm*best['boards']),
                  elapsed_s=budget.elapsed_s(), budget=budget.summary())
    write_new(folder/'result.json', result)
    budget.require_open('prefix_result_written')
    return result


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument('request')
    parser.add_argument('output_directory')
    parser.add_argument('--binary', required=True)
    parser.add_argument('--mode', choices=['DIRECT', 'SINGLE', 'PAIR'], default='PAIR')
    parser.add_argument('--evaluations', type=int, default=1)
    parser.add_argument('--seconds', type=float)
    args = parser.parse_args()
    from inrp.handoff import PackingRequest, PackingPart
    data = json.loads(Path(args.request).read_text())
    data['parts'] = tuple(PackingPart(**dict(p, allowed_rotations_deg=tuple(p.get('allowed_rotations_deg', (0,90))))) for p in data['parts'])
    result = run(PackingRequest(**data), args.binary, args.output_directory, mode=args.mode,
                 max_evaluations=args.evaluations, total_s=args.seconds, started_at=started)
    print(json.dumps({k: result[k] for k in ('mode', 'best_boards', 'net_utilization_pct', 'native_calls')}))


if __name__ == '__main__':
    main()
