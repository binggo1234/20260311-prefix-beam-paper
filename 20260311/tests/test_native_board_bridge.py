from pathlib import Path
import sys

import pytest

SRC=Path(__file__).resolve().parents[1]/'src'
if str(SRC) not in sys.path:sys.path.insert(0,str(SRC))
PROJECT=Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:sys.path.insert(0,str(PROJECT))
from inrp.budget import BudgetExpired,TotalBudget
from inrp.independent_constructor import ConstructiveInstance,Item,verify
from inrp.contour_constructor import BoardPlacement,finish_board


def test_native_pattern_maps_duplicate_types_to_distinct_source_ids():
    from research.native_board_bridge_20261204.solver import pack_types,decode_pattern
    data=ConstructiveInstance(1000,1000,(Item('A','sA',400,200),Item('B','sB',400,200)))
    payload,groups=pack_types(data)
    assert payload['objective']=='knapsack'
    assert len(payload['item_types'])==1 and payload['item_types'][0]['copies']==2
    pieces=decode_pattern(data,groups,dict(feasible=True,items=2,placements=[
        dict(type=0,x=0,y=0,rotate=False),dict(type=0,x=400,y=0,rotate=False)]),'duplicates')
    assert pieces==(BoardPlacement('A',0,0),BoardPlacement('B',400,0))


def test_rotation_only_and_tool_envelope_are_mapped_back():
    from research.native_board_bridge_20261204.solver import pack_types,decode_pattern
    data=ConstructiveInstance(700,1000,(Item('R','source',800,400,(90,)),),trim=10,tool=20)
    payload,groups=pack_types(data)
    assert payload['bin_types'][0]['x']==680 and payload['bin_types'][0]['y']==980
    assert payload['item_types'][0]['x']==420 and payload['item_types'][0]['y']==820
    assert payload['item_types'][0]['oriented']
    pieces=decode_pattern(data,groups,dict(feasible=True,items=1,
        placements=[dict(type=0,x=0,y=0,rotate=False)]),'rotation-only')
    assert pieces==(BoardPlacement('R',0,0,90),)


@pytest.mark.parametrize('placements',[
    [],[dict(type=1,x=0,y=0,rotate=False)],
    [dict(type=0,x=0.5,y=0,rotate=False)],
    [dict(type=0,x=0,y=0,rotate=1)],
    [dict(type=0,x=900,y=0,rotate=False)],
    [dict(type=0,x=0,y=0,rotate=False),dict(type=0,x=0,y=0,rotate=False)],
])
def test_invalid_native_pattern_cannot_debit_inventory(placements):
    from research.native_board_bridge_20261204.solver import pack_types,decode_pattern
    data=ConstructiveInstance(1000,1000,(Item('A','sA',600,600,(0,)),))
    _,groups=pack_types(data)
    with pytest.raises(ValueError):decode_pattern(data,groups,
        dict(feasible=True,items=len(placements),placements=placements),'invalid')


def greedy_board(data,budget,scope):
    results=[finish_board(data,budget,request_scope=scope,direction=d) for d in ['X','Y']]
    from inrp.contour_constructor import _best_key
    chosen=min(results,key=lambda r:_best_key(r.state))
    return chosen.state.placed,dict(backend='unit-real-closed-constructor')


def test_full_order_preserves_source_inventory_and_shared_initial():
    from research.native_board_bridge_20261204.solver import solve
    from inrp.contour_order import solve as contour_solve
    data=ConstructiveInstance(1000,1000,tuple(Item(str(i),'s'+str(i),600,600,(0,)) for i in range(3)))
    budget=TotalBudget(3,0.1)
    result=solve(data,budget,backend=greedy_board,request_scope='three')
    reference=contour_solve(data,TotalBudget(3,0.1),request_scope='three')
    verify(data,result)
    assert result.boards==3 and result.meta['candidate_complete']
    assert result.meta['initial_layout_sha256']==reference.meta['initial_layout_sha256']
    assert {p.source_part_id for p in result.placements}=={'s0','s1','s2'}


def test_partial_backend_failure_retains_complete_initial():
    from research.native_board_bridge_20261204.solver import solve
    data=ConstructiveInstance(1000,1000,tuple(Item(str(i),'s'+str(i),600,600,(0,)) for i in range(3)))
    calls=[]
    def backend(subset,budget,scope):
        calls.append(len(subset.items))
        if len(calls)==2:raise ValueError('invalid native certificate')
        return greedy_board(subset,budget,scope)
    result=solve(data,TotalBudget(3,0.1),backend=backend,request_scope='failure')
    verify(data,result)
    assert calls==[3,2] and result.boards==3
    assert not result.meta['candidate_complete'] and result.meta['best_source']=='initial'
    assert result.meta['candidate_items_packed']==1 and result.meta['backend_error']


def test_post_backend_search_expiry_does_not_commit_late_board():
    from research.native_board_bridge_20261204.solver import solve
    data=ConstructiveInstance(1000,1000,tuple(Item(str(i),'s'+str(i),600,600,(0,)) for i in range(2)))
    now=[0.0];budget=TotalBudget(2,0.5,clock=lambda:now[0])
    def late(subset,parent,scope):
        pieces,meta=greedy_board(subset,parent,scope)
        now[0]=parent.search_deadline
        return pieces,meta
    result=solve(data,budget,backend=late,request_scope='late')
    verify(data,result)
    assert result.meta['interrupted'] and not result.meta['candidate_complete']
    assert result.meta['candidate_items_packed']==0


def test_complete_strict_improvement_replaces_initial_only_after_validation():
    from research.native_board_bridge_20261204.solver import solve
    from inrp.contour_constructor import complete_board,_best_key
    shapes=[(400,400),(700,700),(800,800),(300,700),(300,700),
        (300,800),(300,700),(700,300),(300,200),(600,800)]
    data=ConstructiveInstance(1200,1000,tuple(Item(str(i),'s'+str(i),w,h) for i,(w,h) in enumerate(shapes)))
    def real_beam(subset,budget,scope):
        outputs=[complete_board(subset,budget,request_scope=scope,direction=d) for d in ['X','Y']]
        chosen=min(outputs,key=lambda r:_best_key(r.state))
        return chosen.state.placed,dict(backend='unit-real-beam')
    result=solve(data,TotalBudget(3,0.1,clock=lambda:0.0),backend=real_beam,request_scope='gain')
    verify(data,result)
    assert result.meta['initial_boards']==4 and result.boards==3
    assert result.meta['candidate_complete'] and result.meta['best_source']=='native_board_candidate'


@pytest.mark.parametrize('scope',[None,''])
def test_bridge_requires_explicit_scope(scope):
    from research.native_board_bridge_20261204.solver import solve
    data=ConstructiveInstance(1000,1000,(Item('A','sA',600,600),))
    with pytest.raises(ValueError):solve(data,TotalBudget(2,0.1),backend=greedy_board,request_scope=scope)


def test_native_process_failure_and_existing_directory_preserve_initial(tmp_path):
    from research.native_board_bridge_20261204.solver import NativeBoardBackend,solve
    data=ConstructiveInstance(1000,1000,(Item('A','sA',600,600),))
    directory=tmp_path/'failed'
    # The Python interpreter is a real executable but not the native protocol.
    backend=NativeBoardBackend(sys.executable,directory)
    result=solve(data,TotalBudget(3,1),backend=backend,request_scope='process-failure')
    verify(data,result)
    assert result.meta['backend_error'] and result.meta['best_source']=='initial'
    assert not result.meta['candidate_complete']
    assert (directory/'board0001.stderr.log').exists()
    with pytest.raises(FileExistsError):NativeBoardBackend(sys.executable,directory)


def test_native_watchdog_returns_before_closing_reserve(tmp_path):
    from research.native_board_bridge_20261204.solver import NativeBoardBackend,solve
    binary=tmp_path/'slow'
    binary.write_text('#!'+sys.executable+'\nimport time\ntime.sleep(2)\n')
    binary.chmod(0o755)
    directory=tmp_path/'timeout';backend=NativeBoardBackend(binary,directory)
    data=ConstructiveInstance(1000,1000,(Item('A','sA',600,600),))
    result=solve(data,TotalBudget(1,0.5),backend=backend,request_scope='timeout')
    verify(data,result)
    assert result.meta['interrupted'] and not result.meta['candidate_complete']
    assert result.meta['best_source']=='initial'
    assert (directory/'board0001.failure.json').exists()


def test_decode_geometry_checks_cannot_run_outside_parent_budget():
    from research.native_board_bridge_20261204.solver import pack_types,decode_pattern
    data=ConstructiveInstance(10000,1000,tuple(Item(str(i),'s'+str(i),100,100,(0,)) for i in range(20)))
    _,groups=pack_types(data)
    response=dict(feasible=True,items=20,placements=[dict(type=0,x=i*200,y=0,rotate=False) for i in range(20)])
    class WorkBudget:
        def __init__(self):self.calls=0
        def require_open(self,phase):
            self.calls+=1
            if self.calls>25:raise BudgetExpired('decode_geometry')
    with pytest.raises(BudgetExpired):decode_pattern(data,groups,response,'bounded-decode',budget=WorkBudget())


def test_factory_call_directory_is_not_accessible_to_other_users(tmp_path):
    from research.native_board_bridge_20261204.solver import NativeBoardBackend
    directory=tmp_path/'factory-private'
    NativeBoardBackend(sys.executable,directory)
    assert directory.stat().st_mode & 0o077 == 0
