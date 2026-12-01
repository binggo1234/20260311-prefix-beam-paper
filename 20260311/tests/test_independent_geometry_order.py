import json
from pathlib import Path
import subprocess
import sys

import pytest

SRC=Path(__file__).resolve().parents[1]/'src'
if str(SRC) not in sys.path:
    sys.path.insert(0,str(SRC))

from inrp.budget import BudgetExpired, TotalBudget
from inrp.independent_constructor import (
    ConstructiveInstance,Item,_root,_advance,_item_actions,_select_actions,
    _queue_key,_candidate_children,solve,verify,
)


def advance(state,idx,x,y,w,h):
    return _advance(state,((),idx,x,y,w,h,0))


def states():
    data=ConstructiveInstance(1000,1000,(Item('A','A',400,200,(0,)),
         Item('B','B',400,200,(0,)),Item('C','C',100,100,(0,))))
    first=advance(_root(data),0,0,0,400,200)
    stacked=advance(first,1,0,200,400,200)
    side=advance(first,1,400,0,400,200)
    return data,stacked,side


def test_geometry_order_distinguishes_equal_area_with_hand_known_free_regions():
    data,stacked,side=states()
    assert stacked.area==side.area==160000
    assert max(w*h for _,_,w,h in stacked.free)==600000
    assert max(w*h for _,_,w,h in side.free)==800000
    assert _queue_key(stacked,'area')<_queue_key(side,'area')
    assert _queue_key(side,'largest_free')<_queue_key(stacked,'largest_free')


def test_geometry_tie_break_never_displaces_more_packed_area():
    data,stacked,side=states()
    fuller=advance(stacked,2,400,0,100,100)
    assert _queue_key(fuller,'largest_free')<_queue_key(side,'largest_free')


def root_actions(data,budget):
    seen=set()
    for idx,item in enumerate(data.items):
        key=(item.width,item.height,item.rotations)
        if key in seen:continue
        seen.add(key)
        yield from _item_actions(data,_root(data),idx,budget)


def test_post_keeps_same_types_and_quotas_but_evaluates_their_other_poses():
    data=ConstructiveInstance(1000,1000,tuple(Item(str(i),str(i),900-20*i,700-10*i,(0,)) for i in range(10)))
    budget=TotalBudget(2,0.1);raw=list(root_actions(data,budget))
    expected=_select_actions(data,iter(raw),8,'type')
    stats={'child_geometry_evaluations':0}
    children=list(_candidate_children(data,_root(data),iter(raw),8,'type','largest_free','post',budget,stats))
    assert len(children)==8 and len({a[1] for a,_ in children})==8
    assert {a[1] for a,_ in children}=={a[1] for a in expected}
    assert stats['child_geometry_evaluations']==32
    for action,child in children:
        same=[(a,_advance(_root(data),a)) for a in raw if a[1]==action[1]]
        assert _queue_key(child,'largest_free')==min(_queue_key(c,'largest_free') for _,c in same)


def test_pre_uses_exact_original_actions_and_geometry_count():
    data=ConstructiveInstance(1000,1000,(Item('A','A',600,400),))
    budget=TotalBudget(2,0.1);raw=list(root_actions(data,budget))
    stats={'child_geometry_evaluations':0}
    children=list(_candidate_children(data,_root(data),iter(raw),8,'type','largest_free','pre',budget,stats))
    assert [a for a,_ in children]==_select_actions(data,iter(raw),8,'type')
    assert stats['child_geometry_evaluations']==8


def test_post_preserves_spare_slot_allocation_when_few_types_exist():
    data=ConstructiveInstance(1000,1000,(Item('A','A',600,400),Item('B','B',300,200)))
    budget=TotalBudget(2,0.1);raw=list(root_actions(data,budget))
    expected=_select_actions(data,iter(raw),8,'type')
    stats={'child_geometry_evaluations':0}
    children=list(_candidate_children(data,_root(data),iter(raw),8,'type','largest_free','post',budget,stats))
    from collections import Counter
    assert Counter(a[1] for a,_ in children)==Counter(a[1] for a in expected)
    assert len({a for a,_ in children})==len(children)==8


def test_candidate_geometry_checks_deadline_before_advancing():
    data=ConstructiveInstance(1000,1000,(Item('A','A',600,400),))
    raw=list(root_actions(data,TotalBudget(1,0.1)))
    now=[0.0];budget=TotalBudget(1,0.1,clock=lambda:now[0]);now[0]=1
    stats={'child_geometry_evaluations':0}
    with pytest.raises(BudgetExpired):
        list(_candidate_children(data,_root(data),iter(raw),8,'type','largest_free','post',budget,stats))
    assert stats['child_geometry_evaluations']==0


@pytest.mark.parametrize('order,stage',[('area','pre'),('largest_free','pre'),('largest_free','post')])
def test_modes_keep_complete_valid_result_and_do_not_worsen_initial(order,stage):
    data=ConstructiveInstance(1000,1000,tuple(Item(str(i),str(i),600,400) for i in range(4)))
    result=solve(data,TotalBudget(3,0.1),candidate_mode='type',state_order=order,candidate_stage=stage)
    verify(data,result)
    assert result.boards<=result.meta['initial_boards']
    assert result.meta['state_order']==order and result.meta['candidate_stage']==stage
    assert result.meta['child_geometry_evaluations']>0


def test_old_default_layout_and_initial_hash_are_preserved():
    data=ConstructiveInstance(1000,1000,tuple(Item(str(i),str(i),600,400) for i in range(4)))
    old=solve(data,TotalBudget(3,0.1),candidate_mode='type')
    explicit=solve(data,TotalBudget(3,0.1),candidate_mode='type',state_order='area',candidate_stage='pre')
    geo=solve(data,TotalBudget(3,0.1),candidate_mode='type',state_order='largest_free')
    assert old.placements==explicit.placements
    assert old.meta['initial_layout_sha256']==geo.meta['initial_layout_sha256']


@pytest.mark.parametrize('options',[{'state_order':'bad'},{'candidate_stage':'bad'},
                                    {'candidate_stage':'post','candidate_mode':'area'}])
def test_invalid_combinations_rejected(options):
    data=ConstructiveInstance(1000,1000,(Item('A','A',100,100),))
    with pytest.raises(ValueError):solve(data,TotalBudget(1,0.1),**options)


def test_cli_exposes_explicit_geometry_and_post_flags(tmp_path,monkeypatch):
    monkeypatch.setenv('PYTHONPATH',str(SRC))
    source=tmp_path/'request.json';output=tmp_path/'result.json'
    source.write_text(json.dumps(dict(parts=[dict(part_id='A',source_part_id='A',nominal_width_mm=100,nominal_height_mm=100)])))
    p=subprocess.run([sys.executable,'-m','inrp.independent_constructor',str(source),str(output),'--seconds','2',
        '--candidate-mode','type','--state-order','largest_free','--candidate-stage','post'],
        capture_output=True,text=True,timeout=6)
    assert p.returncode==0,p.stderr
    result=json.loads(output.read_text())
    assert result['meta']['state_order']=='largest_free' and result['meta']['candidate_stage']=='post'


def test_pre_evaluation_remains_lazy_for_early_solution_return():
    data=ConstructiveInstance(1000,1000,(Item('A','A',600,400),))
    budget=TotalBudget(2,0.1);raw=list(root_actions(data,budget))
    stats={'child_geometry_evaluations':0}
    iterator=_candidate_children(data,_root(data),iter(raw),8,'type','area','pre',budget,stats)
    next(iterator)
    assert stats['child_geometry_evaluations']==1
    iterator.close()
