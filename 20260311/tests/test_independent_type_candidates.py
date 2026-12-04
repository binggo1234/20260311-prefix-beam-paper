import json
from pathlib import Path
import subprocess
import sys

import pytest

SRC = Path(__file__).resolve().parents[1] / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from inrp.budget import TotalBudget
from inrp.independent_constructor import (
    ConstructiveInstance, Item, _root, _item_actions, _select_actions, solve, verify,
)


def root_actions(data):
    seen = set()
    result = []
    budget = TotalBudget(2, 0.1)
    for idx, item in enumerate(data.items):
        key = (item.width, item.height, item.rotations)
        if key in seen:
            continue
        seen.add(key)
        result.extend(_item_actions(data, _root(data), idx, budget))
    return result


def test_type_mode_covers_eight_types_without_increasing_action_count():
    data = ConstructiveInstance(1000, 1000, tuple(
        Item(str(i), str(i), 900-20*i, 700-10*i, (0,)) for i in range(10)))
    actions = root_actions(data)
    area = _select_actions(data, iter(actions), 8, 'area')
    diverse = _select_actions(data, iter(actions), 8, 'type')
    assert len(area) == len(diverse) == 8
    assert len({a[1] for a in area}) == 2
    assert len({a[1] for a in diverse}) == 8
    assert len(set(diverse)) == 8 and set(diverse) <= set(actions)
    for chosen in diverse:
        assert chosen == min(a for a in actions if a[1] == chosen[1])


def test_single_type_fills_spare_slots_with_other_rotations_and_locations():
    data = ConstructiveInstance(1000, 1000, tuple(Item(str(i),str(i),600,400) for i in range(4)))
    actions = root_actions(data)
    area = _select_actions(data, iter(actions), 8, 'area')
    diverse = _select_actions(data, iter(actions), 8, 'type')
    assert diverse == area and len(diverse) == 8
    assert {a[-1] for a in diverse} == {0,90}


def test_selection_consumes_one_pass_and_handles_fewer_actions():
    data = ConstructiveInstance(1000, 1000, (Item('A','A',600,400),))
    actions = root_actions(data)[:3]
    consumed = []
    def stream():
        for action in actions:
            consumed.append(action)
            yield action
    result = _select_actions(data, stream(), 8, 'type')
    assert result == sorted(actions) and consumed == actions
    assert _select_actions(data, iter(()), 8, 'type') == []


@pytest.mark.parametrize('mode', ['area','type'])
def test_windmill_complete_geometry_and_actual_root_coverage(mode):
    data = ConstructiveInstance(1000,1000,tuple(Item(str(i),str(i),600,400) for i in range(4)))
    result = solve(data, TotalBudget(3,0.1), candidate_mode=mode)
    verify(data,result)
    assert result.boards == 1 and result.meta['beam_candidate_boards'] == 1
    assert result.meta['candidate_mode'] == mode
    assert result.meta['best_source'] == 'beam'
    coverage = result.meta['beam_root_coverage'][0]
    assert coverage['selected_types'] == 1 and coverage['selected_actions'] == 8


def test_default_area_mode_preserves_layout():
    data = ConstructiveInstance(1000,1000,tuple(Item(str(i),str(i),600,400) for i in range(4)))
    default = solve(data,TotalBudget(3,0.1))
    explicit = solve(data,TotalBudget(3,0.1),candidate_mode='area')
    assert default.placements == explicit.placements
    assert default.meta['candidate_mode'] == 'area'
    diverse = solve(data,TotalBudget(3,0.1),candidate_mode='type')
    assert default.meta['initial_layout_sha256'] == diverse.meta['initial_layout_sha256']


def test_unknown_mode_rejected_before_constructing_any_layout():
    data = ConstructiveInstance(1000,1000,(Item('A','A',100,100),))
    with pytest.raises(ValueError,match='candidate_mode'):
        solve(data,TotalBudget(1,0.1),candidate_mode='unknown')


def test_cli_accepts_explicit_type_mode(tmp_path,monkeypatch):
    monkeypatch.setenv('PYTHONPATH',str(SRC))
    request = tmp_path/'request.json'
    output = tmp_path/'result.json'
    request.write_text(json.dumps(dict(parts=[dict(part_id='A',source_part_id='A',
        nominal_width_mm=100,nominal_height_mm=100)])))
    p = subprocess.run([sys.executable,'-m','inrp.independent_constructor',str(request),str(output),
        '--seconds','2','--candidate-mode','type'],capture_output=True,text=True,timeout=6)
    assert p.returncode == 0,p.stderr
    result = json.loads(output.read_text())
    assert result['meta']['candidate_mode'] == 'type' and result['full']
