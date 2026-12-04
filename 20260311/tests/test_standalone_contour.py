from pathlib import Path
import shutil
import subprocess
import sys

import pytest

P=Path(__file__).resolve().parents[1]
for path in [P,P/'src']:
    if str(path) not in sys.path:sys.path.insert(0,str(path))
from inrp.budget import TotalBudget
from inrp.independent_constructor import ConstructiveInstance,Item,verify


@pytest.fixture(scope='module')
def standalone_binary(tmp_path_factory):
    from research.standalone_contour_20261204.solver import build
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('system C++ compiler unavailable')
    output=tmp_path_factory.mktemp('standalone-contour')/'core'
    build(output,compiler=compiler)
    # Allow first-launch OS assessment outside the small per-case budgets.
    smoke=subprocess.run([str(output)],input='IC1 2 1 1 2\n1 1 2 1 1\n',
        text=True,capture_output=True,timeout=15)
    assert smoke.returncode==0,smoke.stderr
    return output


def test_standalone_core_packs_complementary_types_without_upstream(standalone_binary,tmp_path):
    from research.standalone_contour_20261204.solver import Backend,solve
    data=ConstructiveInstance(1000,600,(Item('A','sA',600,600,(0,)),Item('B','sB',400,600,(0,))))
    result=solve(data,TotalBudget(3,0.5),backend=Backend(standalone_binary,tmp_path/'calls'),request_scope='two')
    verify(data,result)
    assert result.boards==1 and result.meta['candidate_complete']
    assert all(r['backend']=='project standalone typed contour' for r in result.meta['board_calls'])


@pytest.mark.parametrize('rotation_only',[False,True])
def test_standalone_source_copies_and_rotation_are_exact(standalone_binary,tmp_path,rotation_only):
    from research.standalone_contour_20261204.solver import Backend,solve
    data=ConstructiveInstance(700,1000,tuple(Item(str(i),'s'+str(i),800,400,(90,) if rotation_only else (0,90)) for i in range(3)),trim=10,tool=20)
    result=solve(data,TotalBudget(3,0.5),backend=Backend(standalone_binary,tmp_path/'calls'),request_scope='rot')
    verify(data,result)
    assert result.meta['candidate_complete'] and result.boards==3
    assert {p.source_part_id for p in result.placements}=={'s0','s1','s2'}
    assert all(p.rotated for p in result.placements)


def test_standalone_rejects_invalid_protocol_and_nonfinite_budget(standalone_binary):
    for text in ['bad\n','IC1 0 100 1 1\n10 10 1 0 100\n','IC1 100 100 1 nan\n10 10 1 0 100\n']:
        p=subprocess.run([str(standalone_binary)],input=text,text=True,capture_output=True,timeout=3)
        assert p.returncode!=0


def test_standalone_board_result_does_not_overconsume_identical_copies(standalone_binary,tmp_path):
    from research.standalone_contour_20261204.solver import Backend
    from inrp.contour_constructor import make_state
    data=ConstructiveInstance(1000,1000,tuple(Item(str(i),'s'+str(i),600,600,(0,)) for i in range(3)))
    pieces,meta=Backend(standalone_binary,tmp_path/'calls')(data,TotalBudget(3,0.5),'subset')
    assert len(pieces)==1 and len({p.part_id for p in pieces})==1
    make_state(data,pieces,request_scope='subset')
    assert meta['nodes_expanded']>0 and meta['children_generated']>0


def test_standalone_interruption_keeps_a_complete_initial(standalone_binary,tmp_path):
    from research.standalone_contour_20261204.solver import Backend,solve
    now=[0.0];budget=TotalBudget(2,0.5,clock=lambda:now[0])
    data=ConstructiveInstance(1000,1000,(Item('A','sA',600,600),))
    real=Backend(standalone_binary,tmp_path/'calls')
    def late(subset,parent,scope):
        pieces,meta=real(subset,parent,scope)
        now[0]=parent.search_deadline
        return pieces,meta
    result=solve(data,budget,backend=late,request_scope='late')
    verify(data,result)
    assert result.meta['interrupted'] and result.meta['best_source']=='initial'


def test_positive_profit_rounded_tie_keeps_the_complete_board(standalone_binary):
    text='IC1 2 1 2 2\n1 1 1 1 1e99\n1 1 1 1 1\n'
    result=subprocess.run([str(standalone_binary)],input=text,text=True,capture_output=True,timeout=10)
    assert result.returncode==0,result.stderr
    assert result.stdout.splitlines()[0].split()[1]=='2'
    assert len(result.stdout.splitlines())==3


def test_dominance_history_stress_stays_geometrically_valid(standalone_binary,tmp_path):
    from research.standalone_contour_20261204.solver import Backend
    from inrp.contour_constructor import make_state
    # Different type sequences reach the same inventory and replace history
    # representatives repeatedly; validate actual geometry, not source text.
    shapes=[(200,300),(300,200),(200,200),(100,300),(300,100),(100,100)]
    for i in range(4):
        data=ConstructiveInstance(800,700,tuple(Item(str(k),'s'+str(k),w,h) for k,(w,h) in enumerate(shapes[i:]+shapes[:i])))
        pieces,meta=Backend(standalone_binary,tmp_path/str(i))(data,TotalBudget(3,.5),'history'+str(i))
        assert pieces and meta['nodes_expanded']>0
        make_state(data,pieces,request_scope='history'+str(i))
