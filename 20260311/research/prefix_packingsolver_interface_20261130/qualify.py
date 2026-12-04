"""Synthetic qualification of frozen occupied boards as defect bin types."""
import csv
import io
import json
from pathlib import Path
import tempfile
import packingsolver.rectangle as psr

HERE = Path(__file__).resolve().parent
CASES = [
    ('fill_remainder', [(0, 0, 60, 60)], [(40, 60, True)], 1),
    ('new_board_required', [(0, 0, 60, 60)], [(50, 60, True)], 2),
    ('unused_frozen_board_counts', [(0, 0, 100, 60)], [(10, 10, True)], 2),
    ('rotation_required', [(0, 0, 60, 60)], [(60, 40, False)], 1),
]

def run(name, frozen, remaining, expected, folder):
    builder = psr.InstanceBuilder()
    builder.set_objective(psr.Objective.VariableSizedBinPacking)
    occupied_type = builder.add_bin_type(100, 60, copies=1, cost=1)
    for box in frozen:
        builder.add_defect(occupied_type, *box)
    # One frozen board costs 1 to reuse, each new board costs 2.
    # Its physical board count is charged during assembly even if unused.
    builder.add_bin_type(100, 60, copies=len(remaining), cost=2)
    for w, h, oriented in remaining:
        builder.add_item_type(w, h, oriented=oriented)
    parameters = psr.OptimizeParameters()
    parameters.verbosity_level = 0
    parameters.time_limit = 2
    output = psr.optimize(builder.build(), parameters)
    assert output.solution.full() and output.solution.feasible(), name
    certificate = folder / (name + '.csv')
    output.solution.write(str(certificate))
    rows = list(csv.DictReader(io.StringIO(certificate.read_text())))
    bins = {int(r['BIN']):r for r in rows if r['TYPE']=='BIN'}
    assert all(int(r['COPIES'])==1 for r in bins.values())
    assert sum(int(r['ID'])==occupied_type for r in bins.values())<=1
    new_boards = sum(int(r['ID'])!=occupied_type for r in bins.values())
    merged_boards = 1 + new_boards
    assert merged_boards==expected
    checked = []
    inventory = []
    for row in rows:
        if row['TYPE'] != 'ITEM':
            continue
        bid, tid, x, y, w, h = (int(row[k]) for k in ('BIN','ID','X','Y','LX','LY'))
        assert 0 <= x and 0 <= y and x+w<=100 and y+h<=60
        a, b, oriented = remaining[tid]
        assert (w,h)==(a,b) or (not oriented and (w,h)==(b,a))
        obstacles = frozen if int(bins[bid]['ID'])==occupied_type else []
        obstacles = list(obstacles)+[p[1:] for p in checked if p[0]==bid]
        for ox,oy,ow,oh in obstacles:
            assert x+w<=ox or ox+ow<=x or y+h<=oy or oy+oh<=y
        checked.append((bid,x,y,w,h))
        inventory.append(tid)
    assert sorted(inventory)==list(range(len(remaining)))
    return {'case':name,'expected_boards':expected,'boards':merged_boards,
            'occupied_board_charged_externally':True,'merged_geometry_valid':True}

def main():
    with tempfile.TemporaryDirectory() as path:
        reports = [run(*case, Path(path)) for case in CASES]
    with (HERE/'qualification.json').open('x') as f:
        json.dump({'package':'packingsolver 0.1.1397','synthetic_cases':reports,
                   'factory_runs':0,'prefix_method_gain_verified':False},f,indent=2)
    print(json.dumps(reports,indent=2))

if __name__=='__main__':
    main()
