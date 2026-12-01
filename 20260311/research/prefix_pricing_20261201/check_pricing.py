"""Verify seeded CG, primal-prefix geometry and unrestricted bound handling."""
from collections import Counter
import csv,json
from pathlib import Path
import subprocess,sys,tempfile

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/'research/single_board_prefix_svc_20261201'))
from check_pilot import check_certificate


def verify(instance,prefix):
    result=json.loads(Path(str(prefix)+'.json').read_text())
    assert result['full'] and result['feasible']
    stock=instance['bin_types'][0]
    boards,_,_=check_certificate(instance['item_types'],stock['x'],stock['y'],str(prefix)+'.csv',full=True)
    assert result['boards']==boards and boards<=result['seed_boards']
    records=json.loads(Path(str(prefix)+'.pricing.json').read_text())
    for r in records:
        if r['kind']=='dual_upstream':
            assert r['prefix_depth']==0
            continue
        assert r['bound_certified'] is False
        assert r['nodes_expanded']<=result['nodes_per_pricing_limit']
        for c in r['candidates']:
            b,items,_=check_certificate(r['item_types'],r['width'],r['height'],c['certificate'],full=False)
            assert b<=1
            assert len(c['prefix'])<=2
            for p in c['prefix']:
                t=r['item_types'][p['type']]
                w,h=(t['y'],t['x']) if p['rotate'] else (t['x'],t['y'])
                assert (p['type'],p['x'],p['y'],w,h) in items
    return result


def main():
    binary=Path(sys.argv[1]).resolve();reports=[]
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for case,(w,h,n,optimal) in enumerate([(6,4,4,1),(7,7,2,2)]):
            instance=dict(objective='bin-packing',bin_types=[dict(x=10,y=10,copies=10)],
                          item_types=[dict(x=w,y=h,copies=n,oriented=False)])
            source=folder/f'case{case}.json';source.write_text(json.dumps(instance))
            seed=folder/f'seed{case}.csv'
            seed.write_text(f'TYPE,ID,COPIES,BIN,X,Y,LX,LY,GROUP_ID\nBIN,0,{n},0,0,0,10,10,\nITEM,0,{n},0,0,0,{w},{h},0\n')
            for mode in ['DIRECT','RANDOM2','PREFIX2']:
                prefix=folder/f'{case}_{mode}'
                process=subprocess.run([str(binary),str(source),str(seed),str(prefix),mode,'256','3'],
                                       capture_output=True,text=True,timeout=8)
                assert process.returncode==0,process.stderr
                result=verify(instance,prefix)
                assert result['bin_packing_bound']<=optimal
                if mode=='DIRECT' and case==0:assert result['boards']==1
                reports.append(dict(case=case,mode=mode,boards=result['boards'],
                                    primal=result['primal_pricing_calls'],dual=result['dual_upstream_calls']))
        # A geometrically invalid common seed must not enter the master pool.
        source=folder/'invalid.json'
        source.write_text(json.dumps(dict(objective='bin-packing',bin_types=[dict(x=10,y=10,copies=10)],
                                         item_types=[dict(x=6,y=4,copies=2,oriented=False)])))
        seed=folder/'overlap.csv'
        seed.write_text('TYPE,ID,COPIES,BIN,X,Y,LX,LY,GROUP_ID\nBIN,0,1,0,0,0,10,10,\nITEM,0,1,0,0,0,6,4,0\nITEM,0,1,0,0,0,6,4,0\n')
        p=subprocess.run([str(binary),str(source),str(seed),str(folder/'invalid_result'),'DIRECT','2','1'],capture_output=True,text=True,timeout=6)
        assert p.returncode!=0 and 'overlapping' in p.stderr,(p.returncode,p.stderr)
    print(json.dumps(dict(runs=len(reports),reports=reports,invalid_seed_rejected=True),indent=2))


if __name__=='__main__':main()
