"""Validate pre-registered single or joint parameter controls and SVC geometry."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'svc_board_trace_20261201'))
from audit_trace import audit_trace,require


def audit_ablation(trace, *, expected_mode, result):
    policy=trace['experiment_policy'];mode=policy['mode']
    require(mode==expected_mode,'recorded policy differs from registered group')
    require(result['experiment_policy']==policy,'result and trace policy metadata differ')
    modified=mode!='BASE'
    require(trace['search_policy_modified'] is modified and result['search_policy_modified'] is modified,'policy modified markers disagree')
    require(mode in ('BASE','OUTER_OFF','GUIDE4','GUIDE5','OUTER_OFF_GUIDE5','OUTER_OFF_GUIDE5_INNER_OFF'),'unknown policy')
    require(policy['root_parameters_observed'] is True,'root parameters not observed')
    require(policy['root_reduction_enabled']==(mode not in ('OUTER_OFF','OUTER_OFF_GUIDE5','OUTER_OFF_GUIDE5_INNER_OFF')),'wrong outer reduction')
    settings=policy['svc_subproblem_settings']
    require(policy['svc_subproblem_calls']==len(settings),'policy callback count mismatch')
    expected={'GUIDE4':[4],'GUIDE5':[5],'OUTER_OFF_GUIDE5':[5],'OUTER_OFF_GUIDE5_INNER_OFF':[5]}.get(mode,[])
    expected_inner=mode!='OUTER_OFF_GUIDE5_INNER_OFF'
    for row in settings:
        require(row['reduction_enabled'] is expected_inner,'wrong SVC-entry reduction')
        require(row['tree_search_guides']==expected,'wrong SVC main-search guides')
        require(row['tree_queue_limit']==128 and row['maximal_spaces_queue_limit']==16,'queue configuration changed')
        require(row['post_process'] is False,'single-board postprocess changed')
    calls=sum(r['kind']=='subproblem' for r in trace['records'])
    require(len(settings)==calls,'policy/returned subproblem count mismatch')
    construction=audit_trace(trace)
    other_guides=[]
    if expected:
        other_guides=[s for s in construction['sources'] if s['backend']=='tree_search' and s['guide'] not in expected]
    return dict(mode=mode,outer_reduction_enabled=policy['root_reduction_enabled'],
        internal_reduction_enabled=expected_inner,requested_main_search_guides=expected,
        subproblem_policy_verified=True,registered_group_and_result_policy_verified=True,construction=construction,
        inherited_sources_outside_requested_main_guides=other_guides,
        scope='Pre-registered root and SVC-entry controls; other solver entries follow native rules')


if __name__=='__main__':
    if len(sys.argv)!=4:raise SystemExit('usage: audit_ablation trace.json EXPECTED_MODE result.json')
    print(json.dumps(audit_ablation(json.loads(Path(sys.argv[1]).read_text()),expected_mode=sys.argv[2],result=json.loads(Path(sys.argv[3]).read_text())),indent=2))
