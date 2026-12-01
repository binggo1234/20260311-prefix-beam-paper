"""Regression checks for public input validation, conversion and fallbacks."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT/'src'))
from inrp.handoff import PackingPart, PackingRequest
from research.default_packingsolver_20261130.prefix_solver import run, units, instance_payload
from research.prefix_packingsolver_interface_20261130.completion import build


def request():
    return PackingRequest(case_id='synthetic', parts=tuple(PackingPart(str(i),str(i),60,60) for i in range(1,4)),
                          board_width_mm=100,board_height_mm=60,trim_mm=0,tool_diameter_mm=0,
                          time_limit_s=10,solver_variant='rh_mcts_prefix_short_completion_on')


def test_defect_json_uses_upstream_width_height_fields():
    spec=build({1:(60,60),2:(40,60)},[dict(uid=1,board=1,x=0,y=0,w=60,h=60)],100,60)
    payload=instance_payload(spec)
    assert payload['bin_types'][0]['defects']==[dict(x=0,y=0,width=60,height=60)]
    assert payload['item_types']==[dict(x=40,y=60,copies=1,oriented=False)]


@pytest.mark.parametrize('value',[1.005,float('nan'),float('inf')])
def test_geometry_precision_is_not_silently_rounded(value):
    with pytest.raises(ValueError):units(value)


@pytest.mark.parametrize('prefix',[(1,1),(1,2,3),(99,),(True,)])
def test_invalid_prefix_rejected_before_backend(prefix,tmp_path):
    with pytest.raises(ValueError):
        run(request(),sys.executable,tmp_path/'case',prefixes=[prefix])


def test_failed_backend_keeps_complete_initial_layout(tmp_path):
    # The interpreter cannot execute the backend JSON as Python and returns nonzero.
    result=run(request(),sys.executable,tmp_path/'failed',prefixes=[(1,)])
    assert result['best_boards']==3
    assert result['native_calls']==1
    assert result['evaluations'][0]['status']=='backend_failed'
    assert {p['uid'] for p in result['best_placements']}=={1,2,3}


def test_fully_fixed_order_does_not_call_backend(tmp_path):
    small=replace(request(),parts=request().parts[:2])
    result=run(small,sys.executable,tmp_path/'full',prefixes=[(1,2)])
    assert result['best_boards']==2 and result['native_calls']==0
    assert result['evaluations'][0]['status']=='prefix_covers_order'


def test_duplicate_prefixes_do_not_spend_evaluation_slots(tmp_path):
    result=run(request(),sys.executable,tmp_path/'duplicates',prefixes=[(1,),(1,),(2,)],max_evaluations=2)
    assert result['native_calls']==2 and result['proposals']==3


def test_output_directory_is_preserved(tmp_path):
    folder=tmp_path/'old';folder.mkdir();(folder/'note').write_text('keep')
    with pytest.raises(FileExistsError):run(request(),sys.executable,folder)
    assert (folder/'note').read_text()=='keep'


def test_timeout_keeps_complete_initial_layout(tmp_path,monkeypatch):
    import subprocess
    from research.default_packingsolver_20261130 import prefix_solver
    def timeout(args,**kwargs):
        raise subprocess.TimeoutExpired(args,kwargs['timeout'])
    monkeypatch.setattr(prefix_solver.subprocess,'run',timeout)
    result=run(request(),sys.executable,tmp_path/'timeout',prefixes=[(1,)])
    assert result['best_boards']==3 and result['best_source']=='common_initial'
    assert result['evaluations'][0]['status']=='backend_timeout'


def test_invalid_certificate_is_not_accepted_as_improvement(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from research.default_packingsolver_20261130 import prefix_solver
    def incomplete_files(args,**kwargs):
        Path(args[2]+'.json').write_text(json.dumps(dict(full=True,feasible=True,boards=0)))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(prefix_solver.subprocess,'run',incomplete_files)
    result=run(request(),sys.executable,tmp_path/'bad-certificate',prefixes=[(1,)])
    assert result['best_boards']==3
    assert result['evaluations'][0]['status']=='invalid_backend_result'
    assert not result['evaluations'][0]['complete']
