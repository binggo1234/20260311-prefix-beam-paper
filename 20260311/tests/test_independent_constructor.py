from dataclasses import replace
import importlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from inrp.budget import BudgetExpired, TotalBudget
from inrp.independent_constructor import (
    ConstructiveInstance, Item, solve, verify, parse_request,
)


@pytest.fixture(autouse=True)
def source_path_for_child_processes(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(SRC))


def instance(items, width=1000, height=1000):
    return ConstructiveInstance(width, height, tuple(items))


def test_beam_finds_full_four_piece_windmill_without_prefix():
    data = instance([Item(str(i), str(i), 600, 400) for i in range(4)])
    result = solve(data, TotalBudget(3, 0.1))
    verify(data, result)
    assert result.boards == 1
    assert result.meta['beam_complete']
    assert result.meta['beam_nodes'] > 0


def test_nominal_input_spacing_trim_rotation_and_identity():
    request = dict(case_id='tiny', board_width_mm=30, board_height_mm=20,
                   trim_mm=1, tool_diameter_mm=2, allow_rotation=True,
                   parts=[dict(part_id='A',source_part_id='original-A',nominal_width_mm=16,
                               nominal_height_mm=11,allowed_rotations_deg=[90]),
                          dict(part_id='B',source_part_id='original-B',nominal_width_mm=5,
                               nominal_height_mm=5,allowed_rotations_deg=[0])])
    data = parse_request(request)
    result = solve(data, TotalBudget(2, 0.1))
    verify(data, result)
    assert {p.part_id for p in result.placements} == {'A','B'}
    a = next(p for p in result.placements if p.part_id=='A')
    assert a.rotated and a.source_part_id == 'original-A'
    assert a.nominal_width_mm == 11 and a.nominal_height_mm == 16
    assert a.x_mm >= 2 and a.y_mm >= 2


def test_same_geometry_different_requests_does_not_reuse_identity():
    for prefix in ['first','second']:
        data=instance([Item(prefix+str(i), 'source'+str(i), 400, 400) for i in range(4)])
        result=solve(data,TotalBudget(2,0.1))
        verify(data,result)
        assert all(p.part_id.startswith(prefix) for p in result.placements)


def test_nonrotatable_item_cannot_fit_after_rotation():
    data=instance([Item('A','A',600,400,(0,))],width=400,height=600)
    with pytest.raises(ValueError,match='fit'):
        solve(data,TotalBudget(1,0.1))


@pytest.mark.parametrize('items',[
    [Item('A','A',200,200),Item('A','B',200,200)],
    [Item('A','A',0,200)],
    [Item('A','A',200,200,(45,))],
    [Item('A','A',200,200,[0])],
])
def test_invalid_inventory_rejected(items):
    with pytest.raises(ValueError):solve(instance(items),TotalBudget(1,0.1))


def test_expired_initial_budget_never_claims_complete():
    now=[10.0]
    budget=TotalBudget(1,0.1,clock=lambda:now[0]);now[0]=11
    with pytest.raises(BudgetExpired):
        solve(instance([Item('A','A',200,200)]),budget)


def test_interrupted_beam_keeps_verified_complete_initial(monkeypatch):
    module=importlib.import_module('inrp.independent_constructor')
    def interrupted(*args,**kwargs):raise BudgetExpired('single_board_beam')
    monkeypatch.setattr(module,'_beam_order',interrupted)
    data=instance([Item(str(i),str(i),600,400) for i in range(4)])
    result=solve(data,TotalBudget(2,0.1))
    verify(data,result)
    assert result.meta['beam_interrupted']
    assert result.boards==result.meta['initial_boards']


def test_validator_checks_source_dimensions_not_just_nonoverlap():
    data=instance([Item('A','A',300,200)])
    result=solve(data,TotalBudget(1,0.1))
    wrong=replace(result.placements[0],nominal_width_mm=1)
    with pytest.raises(ValueError,match='dimension'):
        verify(data,replace(result,placements=(wrong,)))


@pytest.mark.parametrize('value',[float('nan'),float('inf'),1.001])
def test_request_does_not_round_bad_geometry(value):
    request=dict(parts=[dict(part_id='A',source_part_id='A',nominal_width_mm=value,nominal_height_mm=10)])
    with pytest.raises(ValueError):parse_request(request)


def test_runtime_import_does_not_load_native_or_prefix_solver():
    code="import sys; import inrp.independent_constructor; assert not any(n.startswith(('packingsolver','inrp.mcts','inrp.handoff')) for n in sys.modules)"
    subprocess.run([sys.executable,'-c',code],check=True,capture_output=True,text=True)


def test_cli_complete_output_and_existing_file_protection(tmp_path):
    source=tmp_path/'request.json';output=tmp_path/'result.json'
    source.write_text(json.dumps(dict(parts=[dict(part_id='A',source_part_id='source-A',
        nominal_width_mm=100,nominal_height_mm=100)])))
    args=[sys.executable,'-m','inrp.independent_constructor',str(source),str(output),'--seconds','2']
    p=subprocess.run(args,capture_output=True,text=True,timeout=6)
    assert p.returncode==0,p.stderr
    result=json.loads(output.read_text())
    assert result['full'] and result['boards']==1
    before=output.read_bytes()
    p=subprocess.run(args,capture_output=True,text=True,timeout=6)
    assert p.returncode!=0
    assert output.read_bytes()==before


def test_validator_rejects_overlapping_source_valid_items():
    data=instance([Item('A','A',300,200),Item('B','B',300,200)])
    result=solve(data,TotalBudget(1,0.1))
    first,second=result.placements
    overlap=replace(second,x_mm=first.x_mm,y_mm=first.y_mm)
    with pytest.raises(ValueError,match='overlapping'):
        verify(data,replace(result,placements=(first,overlap)))
