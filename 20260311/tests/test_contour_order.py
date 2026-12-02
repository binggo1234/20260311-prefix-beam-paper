from pathlib import Path
import sys
import pytest
SRC=Path(__file__).resolve().parents[1]/'src'
if str(SRC) not in sys.path:sys.path.insert(0,str(SRC))
from inrp.budget import BudgetExpired,TotalBudget
from inrp.independent_constructor import ConstructiveInstance,Item,solve as type_solve,verify


def order_data():
    return ConstructiveInstance(1200,1000,tuple(Item(str(i),'source'+str(i),900,600,(0,)) for i in range(3)),trim=50,tool=100)


def test_complete_order_preserves_every_source_with_trim_tool_and_separate_boards():
    from inrp.contour_order import solve
    data=order_data();result=solve(data,TotalBudget(3,0.1),request_scope='three-boards')
    verify(data,result)
    assert result.boards==3 and len(result.placements)==3
    assert {p.source_part_id for p in result.placements}=={'source0','source1','source2'}
    assert result.meta['contour_complete'] and result.meta['contour_candidate_boards']==3
    assert result.meta['contour_items_packed']==3
    assert not result.meta['automatic_prefix_selection']
    assert all(p.x_mm>=1 and p.y_mm>=1 and not p.rotated for p in result.placements)


def test_same_three_initial_orders_as_existing_complete_control():
    from inrp.contour_order import solve
    data=ConstructiveInstance(1000,1000,tuple(Item(str(i),'s'+str(i),600,400) for i in range(4)))
    a=type_solve(data,TotalBudget(3,0.1),candidate_mode='type')
    b=solve(data,TotalBudget(3,0.1),request_scope='same-initial')
    assert a.meta['initial_layout_sha256']==b.meta['initial_layout_sha256']
    assert a.meta['initial_boards']==b.meta['initial_boards']
    assert b.meta['contour_complete'] and b.meta['contour_candidate_boards']==1
    verify(data,b)


def test_slice_expiration_never_extends_parent_deadline():
    from inrp.contour_order import _SliceBudget
    now=[0.0];parent=TotalBudget(10,2,clock=lambda:now[0]);part=_SliceBudget(parent,20)
    assert part.deadline==8.0
    now[0]=8.0
    with pytest.raises(BudgetExpired):part.require_open('search')
    assert parent.deadline==10.0


def test_expiring_contour_preserves_full_initial_instead_of_partial_candidate():
    from inrp.contour_order import solve
    data=order_data()
    # Real validation/construction first; tiny slices deterministically expire at the next clock tick.
    now=[0.0]
    def clock():now[0]+=0.000001;return now[0]
    result=solve(data,TotalBudget(2,0.1,clock=clock),request_scope='expired-candidate',board_seconds=0.0000001)
    verify(data,result)
    assert not result.meta['contour_complete']
    assert result.meta['contour_candidate_boards'] is None
    assert result.meta['best_source']=='initial'
    assert len(result.placements)==3 and result.boards==3
    assert result.meta['contour_boards_completed']==0
    assert result.meta['contour_failed_board']['remaining_parts']==3
    assert len(result.meta['contour_failed_board']['directions'])==2
    assert all(d['validation_interrupted'] for d in result.meta['contour_failed_board']['directions'])


@pytest.mark.parametrize('kwargs',[{'request_scope':''},{'request_scope':None},{'request_scope':'ok','board_seconds':0},{'request_scope':'ok','board_seconds':float('nan')}])
def test_invalid_driver_settings_rejected(kwargs):
    from inrp.contour_order import solve
    with pytest.raises(ValueError):solve(order_data(),TotalBudget(1,0.1),**kwargs)


def test_complete_strict_improvement_replaces_initial_incumbent():
    from inrp.contour_order import solve
    shapes=[(400,400),(700,700),(800,800),(300,700),(300,700),
            (300,800),(300,700),(700,300),(300,200),(600,800)]
    data=ConstructiveInstance(1200,1000,tuple(Item(str(i),'s'+str(i),w,h) for i,(w,h) in enumerate(shapes)))
    # Frozen clock makes the result depend on completed work, not test-machine speed.
    result=solve(data,TotalBudget(3,0.1,clock=lambda:0.0),request_scope='strict-gain')
    verify(data,result)
    assert result.meta['initial_boards']==4 and result.boards==3
    assert result.meta['contour_complete'] and result.meta['best_source']=='contour'
    assert result.meta['contour_candidate_boards']==3
