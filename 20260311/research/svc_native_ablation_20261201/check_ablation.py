"""Check effective root/subproblem policies, geometry and compatible BASE mode."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'default_packingsolver_20261130'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'svc_board_trace_20261201'))
from check_default import verify
from audit_trace import audit_trace
from audit_ablation import audit_ablation


def main():
    binary=Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp);source=folder/'input.json'
        instance=dict(objective='bin-packing',bin_types=[dict(x=10,y=10,copies=30)],
                      item_types=[dict(x=6,y=4,copies=12,oriented=False)])
        source.write_text(json.dumps(instance));base_csv=None
        for mode in ('BASE','OUTER_OFF','GUIDE4','GUIDE5','OUTER_OFF_GUIDE5','OUTER_OFF_GUIDE5_INNER_OFF'):
            prefix=folder/mode
            args=[str(binary),str(source),str(prefix),'8','ON',mode]
            process=subprocess.run(args,capture_output=True,text=True,timeout=12)
            assert process.returncode==0,process.stderr
            result=json.loads(prefix.with_suffix('.json').read_text())
            verify(instance,result,prefix.with_suffix('.csv'))
            assert result['boards']==3 and result['full'] and result['items']==12
            trace=json.loads(Path(str(prefix)+'.svc_trace.json').read_text());audit=audit_trace(trace)
            stdout=json.loads(process.stdout)
            assert stdout['experiment_policy']==result['experiment_policy']==trace['experiment_policy']
            assert stdout['search_policy_modified']==result['search_policy_modified']==trace['search_policy_modified']==(mode!='BASE')
            audit_ablation(trace,expected_mode=mode,result=result)
            policy=trace['experiment_policy']
            assert policy['mode']==mode and policy['root_reduction_enabled']==(mode not in ('OUTER_OFF','OUTER_OFF_GUIDE5','OUTER_OFF_GUIDE5_INNER_OFF'))
            assert policy['svc_subproblem_calls']==audit['subproblems']>0
            assert all(row['reduction_enabled']==(mode!='OUTER_OFF_GUIDE5_INNER_OFF') for row in policy['svc_subproblem_settings'])
            expected={'GUIDE4':[4],'GUIDE5':[5],'OUTER_OFF_GUIDE5':[5],'OUTER_OFF_GUIDE5_INNER_OFF':[5]}.get(mode,[])
            assert all(row['tree_search_guides']==expected for row in policy['svc_subproblem_settings'])
            if mode in ('GUIDE4','GUIDE5','OUTER_OFF_GUIDE5','OUTER_OFF_GUIDE5_INNER_OFF'):
                assert all(s['guide']==expected[0] for s in audit['sources'] if s['backend']=='tree_search')
            if mode=='BASE':base_csv=prefix.with_suffix('.csv').read_bytes()
            before=prefix.with_suffix('.csv').read_bytes()
            assert subprocess.run(args,capture_output=True,timeout=12).returncode!=0
            assert prefix.with_suffix('.csv').read_bytes()==before
        # The pre-existing trace entry remains BASE with its old argument count.
        prefix=folder/'legacy'
        p=subprocess.run([str(binary),str(source),str(prefix),'8','ON'],capture_output=True,text=True,timeout=12)
        assert p.returncode==0,p.stderr
        assert prefix.with_suffix('.csv').read_bytes()==base_csv
        p=subprocess.run([str(binary),str(source),str(folder/'bad'),'8','ON','UNKNOWN'],capture_output=True,text=True,timeout=12)
        assert p.returncode!=0 and 'policy' in p.stderr
        print(json.dumps(dict(policy_cases=6,legacy_base_compatible=True,geometry_verified=True,subproblem_policy_verified=True)))


if __name__=='__main__':main()
