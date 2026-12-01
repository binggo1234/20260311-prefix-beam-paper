import copy
import importlib.util
from pathlib import Path

import pytest

PATH=Path(__file__).resolve().parents[1]/'research/svc_board_trace_20261201/audit_trace.py'
spec=importlib.util.spec_from_file_location('svc_trace_audit',PATH)
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def sample(label='TS g 4 d X q 1'):
    return dict(enabled=True,records=[
        dict(kind='svc_begin',bin_types=[dict(x=10,y=10,copies=10)],
             item_types=[dict(x=6,y=4,copies=6,oriented=False,profit=24)]),
        dict(kind='subproblem',iteration=0,board_start=0,algorithm_label=label,
             items=2,profit=48,feasible=True,remaining=[dict(original_type=0,copies=6,profit=24)],
             pattern=[[0,0,0,0,False],[0,0,0,4,False]]),
        dict(kind='selected_pattern',iteration=0,board_start=0,board_end=3,copies=3,
             pattern=[[0,0,0,0,False],[0,0,0,4,False]])])


def test_audit_expands_repeated_patterns_without_overstating_independent_searches():
    out=audit.audit_trace(sample())
    assert out['boards']==3 and out['patterns']==1 and out['subproblems']==1
    assert out['parts']==6 and out['winning_labels_by_boards']=={'TS g 4 d X q 1':3}
    assert out['sources'][0]==dict(backend='tree_search',guide=4,direction='X',winning_queue=1,boards=3,patterns=1)


@pytest.mark.parametrize('label,backend',[('TSMS n 16','maximal_spaces'),('preprocessing','unknown'),('','unknown')])
def test_labels_preserve_unknowns_instead_of_guessing_guide(label,backend):
    parsed=audit.parse_label(label)
    assert parsed['backend']==backend
    if backend!='tree_search':assert parsed['guide'] is None and parsed['direction'] is None


@pytest.mark.parametrize('change', ['overlap','count','range','rotation','unmatched','remaining'])
def test_audit_rejects_inconsistent_geometry_or_accounting(change):
    trace=copy.deepcopy(sample());call,selected=trace['records'][1:]
    if change=='overlap':
        call['pattern'][1][3]=3;selected['pattern'][1][3]=3
    elif change=='count':trace['records'][0]['item_types'][0]['copies']=7
    elif change=='range':selected['board_end']=4
    elif change=='rotation':
        trace['records'][0]['item_types'][0]['oriented']=True
        call['pattern'][0][-1]=True;selected['pattern'][0][-1]=True
    elif change=='unmatched':selected['pattern'][0][2]=1
    elif change=='remaining':call['remaining'][0]['copies']=5
    with pytest.raises(ValueError):audit.audit_trace(trace)


@pytest.mark.parametrize('change',['infeasible','extra_call','trailing_call'])
def test_single_stock_audit_requires_one_feasible_pending_call(change):
    trace=sample()
    if change=='infeasible':trace['records'][1]['feasible']=False
    elif change=='extra_call':
        extra=copy.deepcopy(trace['records'][1]);extra['pattern']=[[0,0,0,0,False],[0,0,0,5,False]]
        trace['records'].insert(2,extra)
    else:
        extra=copy.deepcopy(trace['records'][1]);extra['board_start']=3
        extra['remaining']=[];extra['pattern']=[];extra['items']=0;extra['profit']=0
        trace['records'].append(extra)
    with pytest.raises(ValueError):audit.audit_trace(trace)


def test_original_embedding_accepts_lifted_dimensions_and_checks_final_board_groups(tmp_path):
    trace=sample();trace['records'][0]['item_types'][0]['x']=7
    trace['records'][0]['item_types'][0]['oriented']=True
    raw=dict(bin_types=[dict(x=10,y=10,copies=10)],item_types=[dict(x=6,y=4,copies=6,oriented=False)])
    path=tmp_path/'final.csv'
    path.write_text('TYPE,ID,COPIES,BIN,X,Y,LX,LY\nBIN,0,3,0,0,0,10,10\nITEM,0,1,0,0,0,6,4\nITEM,0,1,0,0,4,6,4\n')
    result=audit.audit_original_embedding(trace,raw,path)
    assert result['dimension_changed_types']==1 and result['orientation_restricted_types']==1
    assert result['original_coordinate_geometry_verified'] and result['final_board_type_groups_match']
    raw['item_types'][0]['copies']=7
    with pytest.raises(ValueError):audit.audit_original_embedding(trace,raw,path)
