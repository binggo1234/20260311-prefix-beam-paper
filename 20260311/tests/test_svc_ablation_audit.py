import copy
import importlib.util
from pathlib import Path

import pytest

PATH=Path(__file__).resolve().parents[1]/'research/svc_native_ablation_20261201/audit_ablation.py'
spec=importlib.util.spec_from_file_location('svc_ablation_audit',PATH)
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def trace():
    return dict(enabled=True,search_policy_modified=True,records=[
        dict(kind='svc_begin',bin_types=[dict(x=10,y=10,copies=10)],item_types=[dict(x=6,y=4,copies=6,oriented=False,profit=24)]),
        dict(kind='subproblem',iteration=0,board_start=0,algorithm_label='TS g 4 d X q 1',items=2,profit=48,feasible=True,
             remaining=[dict(original_type=0,copies=6,profit=24)],pattern=[[0,0,0,0,False],[0,0,0,4,False]]),
        dict(kind='selected_pattern',iteration=0,board_start=0,board_end=3,copies=3,pattern=[[0,0,0,0,False],[0,0,0,4,False]])],
        experiment_policy=dict(mode='OUTER_OFF',root_parameters_observed=True,root_reduction_enabled=False,svc_subproblem_calls=1,
            svc_subproblem_settings=[dict(reduction_enabled=True,tree_search_guides=[],tree_queue_limit=128,maximal_spaces_queue_limit=16,post_process=False)]))


def test_audit_distinguishes_outer_off_from_inner_reduction_policy():
    data=trace();out=audit.audit_ablation(data,expected_mode='OUTER_OFF',result=dict(experiment_policy=data['experiment_policy'],search_policy_modified=True))
    assert out['mode']=='OUTER_OFF' and not out['outer_reduction_enabled']
    assert out['internal_reduction_enabled'] and out['subproblem_policy_verified']
    assert out['construction']['boards']==3


@pytest.mark.parametrize('change',['inner_off','wrong_guides','missing_root','wrong_count','queue','postprocess'])
def test_audit_rejects_unintended_factor_changes(change):
    data=copy.deepcopy(trace());policy=data['experiment_policy'];sub=policy['svc_subproblem_settings'][0]
    if change=='inner_off':sub['reduction_enabled']=False
    elif change=='wrong_guides':sub['tree_search_guides']=[5]
    elif change=='missing_root':policy['root_parameters_observed']=False
    elif change=='wrong_count':policy['svc_subproblem_calls']=2
    elif change=='queue':sub['tree_queue_limit']=256
    elif change=='postprocess':sub['post_process']=True
    with pytest.raises(ValueError):audit.audit_ablation(data,expected_mode='OUTER_OFF',result=dict(experiment_policy=data['experiment_policy'],search_policy_modified=True))


@pytest.mark.parametrize('change',['wrong_group','result_mode','modified_flag'])
def test_audit_cross_checks_preregistered_group_and_result(change):
    data=trace();expected='OUTER_OFF'
    result=dict(experiment_policy=copy.deepcopy(data['experiment_policy']),search_policy_modified=True)
    if change=='wrong_group':expected='GUIDE4'
    elif change=='result_mode':result['experiment_policy']['mode']='BASE'
    else:result['search_policy_modified']=False
    with pytest.raises(ValueError):audit.audit_ablation(data,expected_mode=expected,result=result)


def test_joint_outer_off_and_guide5_are_both_verified():
    data=trace();policy=data['experiment_policy'];policy['mode']='OUTER_OFF_GUIDE5'
    policy['svc_subproblem_settings'][0]['tree_search_guides']=[5]
    data['records'][1]['algorithm_label']='TS g 5 d X q 1'
    result=dict(experiment_policy=copy.deepcopy(policy),search_policy_modified=True)
    out=audit.audit_ablation(data,expected_mode='OUTER_OFF_GUIDE5',result=result)
    assert out['requested_main_search_guides']==[5] and not out['outer_reduction_enabled']


@pytest.mark.parametrize('observed_inner',[False,True])
def test_inner_off_mode_checks_actual_subproblem_reduction(observed_inner):
    data=trace();policy=data['experiment_policy'];policy['mode']='OUTER_OFF_GUIDE5_INNER_OFF'
    policy['svc_subproblem_settings'][0].update(tree_search_guides=[5],reduction_enabled=observed_inner)
    data['records'][1]['algorithm_label']='TS g 5 d X q 1'
    result=dict(experiment_policy=copy.deepcopy(policy),search_policy_modified=True)
    if observed_inner:
        with pytest.raises(ValueError):audit.audit_ablation(data,expected_mode=policy['mode'],result=result)
    else:
        out=audit.audit_ablation(data,expected_mode=policy['mode'],result=result)
        assert out['requested_main_search_guides']==[5]
        assert not out['outer_reduction_enabled'] and not out['internal_reduction_enabled']
