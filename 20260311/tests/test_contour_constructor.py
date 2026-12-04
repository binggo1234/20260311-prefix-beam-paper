from dataclasses import replace
from pathlib import Path
import sys

import pytest

SRC=Path(__file__).resolve().parents[1]/'src'
if str(SRC) not in sys.path:sys.path.insert(0,str(SRC))
from inrp.budget import BudgetExpired,TotalBudget
from inrp.independent_constructor import ConstructiveInstance,Item
from inrp.contour_constructor import (BoardPlacement,make_state as _make_state_api,
    complete_board as _complete_api,guide_value)


def make_state(data,*args,**kwargs):
    kwargs.setdefault('request_scope','unit-order')
    return _make_state_api(data,*args,**kwargs)


def complete_board(data,budget,**kwargs):
    kwargs.setdefault('request_scope','unit-order')
    return _complete_api(data,budget,**kwargs)


def windmill(prefix=''):
    return ConstructiveInstance(1000,1000,tuple(Item(prefix+str(i),'source'+str(i),600,400) for i in range(4)))


def test_default_empty_and_explicit_empty_are_identical_and_no_prefix_policy():
    data=windmill()
    a=complete_board(data,TotalBudget(3,0.1))
    b=complete_board(data,TotalBudget(3,0.1),state=make_state(data))
    assert a.state==b.state and not a.meta['automatic_prefix_selection']
    assert a.all_items_placed and len(a.state.placed)==4


@pytest.mark.parametrize('direction',['X','Y'])
def test_continue_preserves_two_placed_parts_exactly(direction):
    data=windmill();prefix=(BoardPlacement('0',0,0,0),BoardPlacement('1',600,0,90))
    state=make_state(data,prefix,direction=direction)
    result=complete_board(data,TotalBudget(3,0.1),state=state)
    assert result.all_items_placed and result.state.placed[:2]==prefix
    assert state.remaining==('2','3') and len(state.placed)==2
    assert result.state.remaining==() and result.state.area==960000


def test_hand_known_contour_and_guide_are_rebuilt_from_geometry():
    data=ConstructiveInstance(1000,1000,(Item('A','A',400,200,(0,)),Item('B','B',400,200,(0,))))
    state=make_state(data,(BoardPlacement('A',0,0,0),BoardPlacement('B',400,0,0)))
    assert state.contour==((0,200,800),(200,1000,0))
    assert state.area==160000 and state.guide_area==480000
    expected=480000/state.profit/state.area*2
    assert guide_value(state)==pytest.approx(expected)


@pytest.mark.parametrize('prefix',[
    (BoardPlacement('0',0,0,45),),
    (BoardPlacement('0',-1,0,0),),
    (BoardPlacement('0',800,0,0),),
    (BoardPlacement('0',0,0,0),BoardPlacement('0',600,0,90)),
    (BoardPlacement('0',0,0,0),BoardPlacement('1',1,0,0)),
])
def test_invalid_seed_rejected(prefix):
    with pytest.raises(ValueError):make_state(windmill(),prefix)


def test_tool_envelopes_and_rotation_rules_are_enforced():
    data=ConstructiveInstance(3200,2200,(Item('A','sA',1000,800,(0,)),Item('B','sB',1000,800,(0,))),trim=100,tool=200)
    with pytest.raises(ValueError):make_state(data,(BoardPlacement('A',0,0,0),BoardPlacement('B',1000,0,0)))
    good=make_state(data,(BoardPlacement('A',0,0,0),BoardPlacement('B',1200,0,0)))
    assert good.area==2400000 and not good.remaining
    with pytest.raises(ValueError):make_state(data,(BoardPlacement('A',0,0,90),))


def test_identical_dimensions_cannot_resume_another_orders_identity():
    state=make_state(windmill('old'))
    with pytest.raises(ValueError,match='state'):
        complete_board(windmill('new'),TotalBudget(2,0.1),state=state)


@pytest.mark.parametrize('field,value',[('area',1),('profit',1.0),('remaining',()),('contour',()),('guide_area',0)])
def test_forged_derived_state_is_rejected(field,value):
    data=windmill();state=make_state(data,(BoardPlacement('0',0,0,0),))
    with pytest.raises(ValueError,match='state'):
        complete_board(data,TotalBudget(2,0.1),state=replace(state,**{field:value}))


def test_profit_objective_distinguishes_equal_area_combinations():
    data=ConstructiveInstance(1000,1000,(Item('Z','Z',700,1000,(0,)),Item('A','A',500,700,(0,)),Item('B','B',500,700,(0,))))
    result=complete_board(data,TotalBudget(2,0.1))
    assert result.state.area==700000
    assert [p.part_id for p in result.state.placed]==['Z']
    assert result.state.profit>2*350000**1.1
    assert not result.all_items_placed  # A legal single-board subset, not a full order.


def test_expired_shared_budget_does_not_create_a_new_deadline():
    data=windmill();state=make_state(data);now=[0.0]
    budget=TotalBudget(1,0.1,clock=lambda:now[0]);now[0]=1.0
    with pytest.raises(BudgetExpired):complete_board(data,budget,state=state)
    assert budget.deadline==1.0


def test_budget_interrupt_returns_verified_incumbent_without_moving_seed():
    data=windmill();seed=make_state(data,(BoardPlacement('0',0,0,0),));ticks=[0]
    def clock():ticks[0]+=1;return ticks[0]*0.001
    budget=TotalBudget(0.15,0.01,clock=clock)
    result=complete_board(data,budget,state=seed)
    assert result.meta['interrupted'] and result.state.placed[:1]==seed.placed
    assert make_state(data,result.state.placed)==result.state


def test_direction_cannot_silently_change_on_resume():
    data=windmill();state=make_state(data,direction='Y')
    with pytest.raises(ValueError):complete_board(data,TotalBudget(2,0.1),state=state,direction='X')


@pytest.mark.parametrize('seeded',[False,True])
def test_solver_cannot_run_without_a_shared_budget(seeded):
    data=windmill();state=make_state(data) if seeded else None
    with pytest.raises(ValueError,match='budget'):
        complete_board(data,None,state=state)


def test_content_identical_orders_require_distinct_explicit_scopes():
    first=windmill();second=windmill()
    state=make_state(first,request_scope='order-A')
    with pytest.raises(ValueError,match='state'):
        complete_board(second,TotalBudget(2,0.1),state=state,request_scope='order-B')
    result=complete_board(second,TotalBudget(2,0.1),state=state,request_scope='order-A')
    assert result.all_items_placed  # same persisted scope can survive reloading data


@pytest.mark.parametrize('scope',[None,'',13])
def test_explicit_request_scope_required(scope):
    data=windmill()
    with pytest.raises(ValueError,match='scope'):_make_state_api(data,request_scope=scope)
    with pytest.raises(ValueError,match='scope'):_complete_api(data,TotalBudget(2,0.1),request_scope=scope)


@pytest.mark.parametrize('direction',['X','Y'])
@pytest.mark.parametrize('tool',[0,20])
def test_incremental_children_equal_full_geometry_rebuild(direction,tool):
    import inrp.contour_constructor as core
    data=ConstructiveInstance(1200,1200,tuple(Item(str(i),'s'+str(i),500,300) for i in range(4)),trim=30,tool=tool)
    problem=core._problem(data,'incremental-order',None)
    state=core.make_state(data,request_scope='incremental-order',direction=direction)
    for depth in range(4):
        actions=list(core._actions(problem,state,None))
        if not actions:break
        for piece in actions:
            node=core._advance(problem,state,piece,None)
            actual=core._as_state(node)
            expected=core._derived(problem,state.placed+(piece,),direction)
            assert actual==expected
            assert state.placed==expected.placed[:-1]
        # Exercise multi-segment updates, both orientations and closed gaps.
        piece=actions[len(actions)//2]
        state=core._as_state(core._advance(problem,state,piece,None))


@pytest.mark.parametrize('direction',['X','Y'])
def test_finish_board_preserves_seed_and_closes_selected_subset(direction):
    from inrp.contour_constructor import finish_board
    data=ConstructiveInstance(1000,1000,(Item('small','s',100,100,(0,)),Item('large','l',900,1000,(0,))))
    seed=make_state(data,(BoardPlacement('small',0,0,0),),direction=direction)
    result=finish_board(data,TotalBudget(2,0.1),request_scope='unit-order',state=seed)
    assert result.meta['closed'] and not result.meta['interrupted']
    assert result.all_items_placed and len(result.state.placed)==2
    assert result.state.placed[:1]==seed.placed and seed.remaining==('large',)
    assert make_state(data,result.state.placed,direction=direction)==result.state


def test_finish_closed_board_does_not_mean_whole_demand_fits():
    from inrp.contour_constructor import finish_board
    data=ConstructiveInstance(1000,1000,(Item('A','A',700,600,(0,)),Item('B','B',700,600,(0,))))
    result=finish_board(data,TotalBudget(2,0.1),request_scope='unit-order')
    assert result.meta['closed'] and not result.all_items_placed
    assert len(result.state.placed)==1 and len(result.state.remaining)==1


def test_finish_interrupt_does_not_claim_selected_state_is_closed():
    from inrp.contour_constructor import finish_board
    data=ConstructiveInstance(1200,1000,tuple(Item(str(i),'s'+str(i),500,300) for i in range(6)))
    seed=make_state(data,(BoardPlacement('0',0,0),))
    class Calls:
        def __init__(self):self.n=0
        def require_open(self,phase):
            self.n+=1
            if self.n>25:raise BudgetExpired('fixed-call-boundary')
    result=finish_board(data,Calls(),request_scope='unit-order',state=seed)
    assert result.meta['interrupted'] and not result.meta['closed']
    assert result.state.placed[:1]==seed.placed
    assert make_state(data,result.state.placed)==result.state


def test_finish_rejects_unbound_or_forged_state_and_missing_budget():
    from inrp.contour_constructor import finish_board
    data=windmill();seed=make_state(data)
    with pytest.raises(ValueError):finish_board(data,None,request_scope='unit-order')
    with pytest.raises(ValueError):finish_board(data,TotalBudget(2,0.1),request_scope='other',state=seed)
    with pytest.raises(ValueError):finish_board(data,TotalBudget(2,0.1),request_scope='unit-order',state=replace(seed,profit=1))


def test_finish_respects_tool_rotation_and_geometry_on_export():
    from inrp.contour_constructor import finish_board
    data=ConstructiveInstance(1400,1000,(Item('A','A',600,400),Item('B','B',600,400)),trim=50,tool=100)
    result=finish_board(data,TotalBudget(2,0.1),request_scope='unit-order',direction='Y')
    assert result.meta['closed'] and result.all_items_placed
    assert make_state(data,result.state.placed,direction='Y')==result.state


def test_empty_board_candidates_finish_with_only_supported_corner_work():
    import inrp.contour_constructor as core
    data=ConstructiveInstance(1000,800,tuple(Item(str(i),'s'+str(i),
        200+100*i,200,(0,)) for i in range(3)))
    problem=core._problem(data,'root-work',None)
    state=core.make_state(data,request_scope='root-work')
    class WorkBudget:
        def __init__(self):self.calls=0
        def require_open(self,phase):
            self.calls+=1
            if self.calls>6:raise BudgetExpired('root-work')
    # Each distinct type has one supported corner on an empty board. Work on
    # its other three wall corners must not exhaust the allowance first.
    actual=list(core._actions(problem,state,WorkBudget()))
    assert actual==[BoardPlacement('0',0,0),BoardPlacement('1',0,0),BoardPlacement('2',0,0)]


@pytest.mark.parametrize('direction',['X','Y'])
@pytest.mark.parametrize('tool',[0,1])
@pytest.mark.parametrize('allow_rotation',[False,True])
def test_candidate_order_matches_integer_grid_with_wall_and_floating_seed(direction,tool,allow_rotation):
    import inrp.contour_constructor as core
    data=ConstructiveInstance(12,10,(
        Item('A','sA',3,2,(0,)),Item('B','sB',2,1,(0,)),
        Item('C','sC',5,3),Item('D','sD',2,2),
        Item('E','sE',9,1,(0,)),Item('F','sF',5,3)),
        trim=1,tool=tool,allow_rotation=allow_rotation)
    seed=(BoardPlacement('A',0,0),BoardPlacement('B',5,4))
    state=core.make_state(data,seed,request_scope='grid',direction=direction)
    problem=core._problem(data,'grid',None)
    # Independent exhaustive integer-grid oracle: do not reuse candidate,
    # support, overlap or box helpers from the implementation.
    width,height=data.width-2*data.trim,data.height-2*data.trim
    items={i.part_id:i for i in data.items};boxes=[]
    for piece in seed:
        item=items[piece.part_id]
        w,h=(item.height,item.width) if piece.angle==90 else (item.width,item.height)
        box=(piece.x,piece.y,w+tool,h+tool)
        boxes.append(box if direction=='X' else (box[1],box[0],box[3],box[2]))
    if direction=='Y':width,height=height,width
    expected=[];types=set()
    for uid in state.remaining:
        item=items[uid];kind=(item.width,item.height,item.rotations)
        if kind in types:continue
        types.add(kind)
        for angle in item.rotations:
            if angle==90 and not allow_rotation:continue
            w,h=(item.height,item.width) if angle==90 else (item.width,item.height)
            w,h=w+tool,h+tool
            if direction=='Y':w,h=h,w
            for y in range(height-h+1):
                for x in range(width-w+1):
                    left=x==0 or any(a+c==x and y<b+d and b<y+h for a,b,c,d in boxes)
                    below=y==0 or any(b+d==y and x<a+c and a<x+w for a,b,c,d in boxes)
                    overlap=any(x<a+c and a<x+w and y<b+d and b<y+h for a,b,c,d in boxes)
                    if left and below and not overlap:
                        px,py=(x,y) if direction=='X' else (y,x)
                        expected.append(BoardPlacement(uid,px,py,angle))
    actual=list(core._actions(problem,state,None))
    assert actual==expected
    if tool==1:
        # C's right wall coincides with A's right edge; removing it would
        # lose a legal placement. E spans the full usable board width.
        assert BoardPlacement('C',4,0) in actual
        assert BoardPlacement('E',0,6) in actual
