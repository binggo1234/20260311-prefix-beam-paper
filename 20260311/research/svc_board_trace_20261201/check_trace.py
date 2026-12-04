"""Verify passive SVC trace against an OFF run, including repeated patterns."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'default_packingsolver_20261130'))
from check_default import verify
from audit_trace import audit_trace


def main():
    binary=Path(sys.argv[1]).resolve()
    cases=[
        ([dict(x=7,y=7,copies=3,oriented=False),dict(x=3,y=7,copies=3,oriented=False),
          dict(x=10,y=3,copies=3,oriented=False)],3),
        ([dict(x=6,y=4,copies=12,oriented=False)],3),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        observed_svc=False
        observed_bypass=False
        for index,(items,expected) in enumerate(cases):
            instance=dict(objective='bin-packing',bin_types=[dict(x=10,y=10,copies=30)],item_types=items)
            source=folder/f'case{index}.json';source.write_text(json.dumps(instance))
            if index==0:
                blocked=folder/'blocked'
                lock=Path(str(blocked)+'.trace_lock');lock.mkdir()
                p=subprocess.run([str(binary),str(source),str(blocked),'8','ON'],capture_output=True,text=True,timeout=12)
                assert p.returncode!=0 and 'reserved' in p.stderr,'existing atomic prefix reservation must be rejected'
                lock.rmdir()
                linked=folder/'linked';foreign=folder/'foreign.json'
                Path(str(linked)+'.svc_trace.json').symlink_to(foreign)
                p=subprocess.run([str(binary),str(source),str(linked),'8','ON'],capture_output=True,text=True,timeout=12)
                assert p.returncode!=0 and not foreign.exists(),'dangling trace symlink must be rejected'
            outputs={}
            for mode in ('OFF','ON'):
                prefix=folder/f'case{index}_{mode}'
                args=[str(binary),str(source),str(prefix),'8',mode]
                p=subprocess.run(args,capture_output=True,text=True,timeout=12)
                assert p.returncode==0,p.stderr
                result=json.loads(prefix.with_suffix('.json').read_text())
                verify(instance,result,prefix.with_suffix('.csv'))
                assert result['boards']==expected and result['whole_order_mode']=='SVC1'
                trace=json.loads(Path(str(prefix)+'.svc_trace.json').read_text())
                assert trace['enabled']==(mode=='ON')
                outputs[mode]=(prefix,result,trace)
                before=prefix.with_suffix('.csv').read_bytes()
                assert subprocess.run(args,capture_output=True,timeout=12).returncode!=0
                assert prefix.with_suffix('.csv').read_bytes()==before
            assert outputs['ON'][0].with_suffix('.csv').read_bytes()==outputs['OFF'][0].with_suffix('.csv').read_bytes()
            trace=outputs['ON'][2];records=trace['records']
            selected=[r for r in records if r['kind']=='selected_pattern']
            calls=[r for r in records if r['kind']=='subproblem']
            if not calls:
                assert not selected and not records
                observed_bypass=True
                continue
            observed_svc=True
            audited=audit_trace(trace)
            assert audited['boards']==expected
            assert sum(r['copies'] for r in selected)==expected
            assert any(r['copies']>1 for r in selected),'repeat counts must be exercised'
            assert [r['board_start'] for r in selected]==[sum(s['copies'] for s in selected[:i]) for i in range(len(selected))]
            for row in selected:
                matches=[c for c in calls if c['iteration']==row['iteration'] and c['board_start']==row['board_start'] and c['pattern']==row['pattern']]
                assert len(matches)==1,'selected geometry must match a specific completed subproblem'
                assert matches[0]['algorithm_label'],'winning label must be retained'
            assert outputs['OFF'][2]['records']==[]
        assert observed_svc and observed_bypass
        print(json.dumps(dict(cases=2,on_off_csv_identical=True,repeated_patterns_traced=True,preprocessing_bypass_observed=True,existing_outputs_preserved=True)))


if __name__=='__main__':
    main()
