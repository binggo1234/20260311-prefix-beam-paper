"""Run native-session regression checks against an explicitly supplied binary."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from client import NativePrefixSession


def invoke(binary, folder, name, payload):
    source = folder / (name + '.json')
    output = folder / (name + '_output.json')
    source.write_text(json.dumps(payload))
    process = subprocess.run([str(binary), str(source), str(output)], capture_output=True,
                             text=True, timeout=payload['total_seconds']+5)
    assert process.returncode == 0, process.stderr
    return json.loads(output.read_text())


def certificate(payload, result):
    if not result['complete']:
        return None
    with Path(result['certificate']).open() as f:
        rows = list(csv.DictReader(f))
    bins = {int(r['BIN']): int(r['COPIES']) for r in rows if r['TYPE'] == 'BIN'}
    inventory = Counter()
    geometry = []
    placed = defaultdict(list)
    for row in rows:
        if row['TYPE'] != 'ITEM':
            continue
        bid, item, x, y, w, h = (int(row[k]) for k in ('BIN', 'ID', 'X', 'Y', 'LX', 'LY'))
        a, b = payload['items'][item][:2]
        assert (w, h) in ((a, b), (b, a))
        assert 0 <= x and 0 <= y and x+w <= payload['width'] and y+h <= payload['height']
        for ox, oy, ow, oh in placed[bid]:
            assert x+w <= ox or ox+ow <= x or y+h <= oy or oy+oh <= y
        placed[bid].append((x, y, w, h))
        inventory[item] += bins[bid]
        geometry.append((bid, item, x, y, w, h))
    expected = {i: (wh[2] if len(wh) == 3 else 1) for i, wh in enumerate(payload['items'])}
    assert inventory == expected
    assert sum(bins.values()) == result['boards']
    for p in result['prefix']:
        w, h = payload['items'][p['type']][:2]
        if p['rotate']:
            w, h = h, w
        assert (p['board']-1, p['type'], p['x'], p['y'], w, h) in geometry
    return sorted(geometry)


def main():
    binary = Path(sys.argv[1]).resolve()
    p1 = [dict(type=0, rotate=False, x=0, y=0, board=1)]
    p2 = p1 + [dict(type=1, rotate=False, x=60, y=0, board=1)]
    base = dict(width=100, height=60, items=[[60, 60], [40, 60], [40, 20, 2]],
                prefixes=[[], p1, p2, p1], total_seconds=10, call_seconds=2,
                queue_width=8, node_limit=1000)
    checks = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        cold = invoke(binary, folder, 'cold', dict(base, shared=False))
        shared = invoke(binary, folder, 'shared', dict(base, shared=True))
        assert cold['branching_scheme_constructions'] == 4
        assert shared['branching_scheme_constructions'] == 1
        for a, b in zip(cold['results'], shared['results']):
            assert a['complete'] and b['complete']
            assert a['boards'] == b['boards'] == 2
            assert a['nodes_expanded'] == b['nodes_expanded']
            assert certificate(base, a) == certificate(base, b)
        assert sum(r['prefix_expansions'] for r in cold['results']) == 4
        assert sum(r['prefix_expansions'] for r in shared['results']) == 2
        assert sum(r['prefix_cache_hits'] for r in shared['results']) == 2
        checks.extend(['cold_shared_geometry_equal', 'source_copy_inventory', 'exact_prefix_preserved',
                       'native_work_equal', 'construction_reused', 'prefix_nodes_reused'])
        # Use a fresh order to ensure no state crosses instance boundaries.
        rotate = dict(base, width=60, height=100, items=[[40, 60], [40, 40]], shared=True,
                      prefixes=[[dict(type=0, rotate=True, x=0, y=0, board=1)]])
        r = invoke(binary, folder, 'rotate', rotate)['results'][0]
        assert r['complete'] and certificate(rotate, r)
        checks.extend(['rotation', 'new_instance_isolation'])
        invalid = dict(base, shared=True, prefixes=[[],
            [dict(type=0, rotate=False, x=1, y=0, board=1)],
            [dict(type=0, rotate=False, x=0.5, y=0, board=1)], p1*3, p1])
        results = invoke(binary, folder, 'invalid', invalid)['results']
        assert results[0]['complete'] and results[-1]['complete']
        assert all(r['status'] == 'unsupported_prefix' and not r['complete'] for r in results[1:4])
        assert certificate(invalid, results[-1])
        checks.extend(['unsupported_position_rejected', 'integer_coordinates_required',
                       'prefix_limit_two', 'candidate_failure_isolation'])
        forced = dict(base, shared=True, items=[[60, 60, 2], [40, 60, 2]],
                      prefixes=[[dict(type=0, rotate=False, x=0, y=0, board=1),
                                 dict(type=0, rotate=False, x=0, y=0, board=2)]])
        result = invoke(binary, folder, 'forced', forced)['results'][0]
        assert result['complete'] and certificate(forced, result)
        checks.append('given_new_board_prefix_is_preserved')
        # Prefixes can be chosen after seeing an earlier response, while
        # the native process and its root cache stay alive.
        with NativePrefixSession(binary, dict(base, shared=True), folder/'live') as session:
            first = session.complete(p1)
            second = session.complete(p2)
            assert first['complete'] and second['complete']
            assert second['prefix_cache_hits'] == 1
            assert certificate(base, first) and certificate(base, second)
        summary = json.loads((folder/'live/output.json').read_text())
        assert summary['branching_scheme_constructions'] == 1
        assert len(summary['results']) == 2
        checks.extend(['incremental_python_api', 'native_process_persists', 'clean_shutdown'])
        low = dict(base, shared=True, node_limit=1, prefixes=[[]])
        r = invoke(binary, folder, 'low', low)['results'][0]
        assert not r['complete'] and r['boards'] is None and r['nodes_expanded'] <= 1
        checks.append('incomplete_result_not_a_solution')
        # A repeated output path must preserve its existing certificate/result.
        old_result = (folder/'cold_output.json').read_bytes()
        rejected = subprocess.run([str(binary), str(folder/'cold.json'), str(folder/'cold_output.json')],
                                  capture_output=True, text=True, timeout=5)
        assert rejected.returncode != 0
        assert (folder/'cold_output.json').read_bytes() == old_result
        checks.append('existing_output_preserved')
        malformed = folder/'fractional.json'
        malformed.write_text(json.dumps(dict(base, shared=True, width=100.5)))
        rejected = subprocess.run([str(binary), str(malformed), str(folder/'fractional_output.json')],
                                  capture_output=True, text=True, timeout=5)
        assert rejected.returncode != 0 and not (folder/'fractional_output.json').exists()
        checks.append('fractional_input_not_truncated')
    print(json.dumps(dict(passed=len(checks), checks=checks), indent=2))


if __name__ == '__main__':
    main()
