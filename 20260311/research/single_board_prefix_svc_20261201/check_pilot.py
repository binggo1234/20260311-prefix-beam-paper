"""Source-based whole-order and single-board prefix verification."""
from collections import Counter,defaultdict
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def check_certificate(types, width, height, path, *, full):
    with Path(path).open() as f:rows=list(csv.DictReader(f))
    bins={int(r['BIN']):int(r['COPIES']) for r in rows if r['TYPE']=='BIN'}
    counts=Counter();placed=defaultdict(list);items=[];profit=0
    for r in rows:
        if r['TYPE']!='ITEM':continue
        bid,tid,x,y,w,h=(int(r[k]) for k in ('BIN','ID','X','Y','LX','LY'))
        assert int(r['COPIES']) in (1, bins[bid])
        t=types[tid]
        assert (w,h)==(t['x'],t['y']) or (not t['oriented'] and (w,h)==(t['y'],t['x']))
        assert min(x,y)>=0 and x+w<=width and y+h<=height
        for a,b,c,d in placed[bid]:assert x+w<=a or a+c<=x or y+h<=b or b+d<=y
        placed[bid].append((x,y,w,h));counts[tid]+=bins[bid]
        profit+=t.get('profit',t['x']*t['y'])*bins[bid]
        items.append((tid,x,y,w,h))
    if full:assert counts=={i:t['copies'] for i,t in enumerate(types)}
    else:assert all(v<=types[i]['copies'] for i,v in counts.items())
    return sum(bins.values()),items,profit


def verify(instance, prefix):
    result=json.loads(Path(str(prefix)+'.json').read_text())
    assert result['full'] and result['feasible']
    width,height=(instance['bin_types'][0][k] for k in ('x','y'))
    boards,_,_=check_certificate(instance['item_types'],width,height,str(prefix)+'.csv',full=True)
    assert boards==result['boards']
    records=json.loads(Path(str(prefix)+'.boards.json').read_text())
    evaluations=0;expanded=0;max_depth=0
    for record in records:
        assert record['nodes_expanded']<=result['nodes_per_board_limit']
        expanded+=record['nodes_expanded']
        for candidate in record['candidates']:
            evaluations+=1
            b,items,profit=check_certificate(record['item_types'],record['width'],record['height'],candidate['certificate'],full=False)
            assert b<=1
            assert math.isclose(profit,candidate['profit'],rel_tol=1e-10,abs_tol=1e-8)
            expected_depth={'DIRECT':0,'SINGLE':1,'PAIR':2}[result['mode']]
            assert len(candidate['prefix'])<=expected_depth
            max_depth=max(max_depth,len(candidate['prefix']))
            for p in candidate['prefix']:
                t=record['item_types'][p['type']]
                w,h=(t['y'],t['x']) if p['rotate'] else (t['x'],t['y'])
                assert (p['type'],p['x'],p['y'],w,h) in items
    assert expanded==result['search_nodes_expanded'] and evaluations==result['prefix_completion_calls']
    return dict(mode=result['mode'],boards=boards,complete=True,board_calls=len(records),
                completion_calls=evaluations,nodes_expanded=expanded,max_prefix_depth=max_depth)


def main():
    binary=Path(sys.argv[1]).resolve();reports=[]
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for case,types in enumerate([
            [dict(x=6,y=4,copies=4,oriented=False)],
            [dict(x=7,y=7,copies=3,oriented=False),dict(x=3,y=7,copies=3,oriented=False),dict(x=10,y=3,copies=3,oriented=False)],
        ]):
            instance=dict(objective='bin-packing',bin_types=[dict(x=10,y=10,copies=20)],item_types=types)
            source=folder/f'case{case}.json';source.write_text(json.dumps(instance))
            for mode in ['DIRECT','SINGLE','PAIR']:
                prefix=folder/f'case{case}_{mode}'
                p=subprocess.run([str(binary),str(source),str(prefix),mode,'256','10'],capture_output=True,text=True,timeout=15)
                assert p.returncode==0,p.stderr
                reports.append(verify(instance,prefix))
    print(json.dumps(dict(passed=True,runs=len(reports),reports=reports),indent=2))


if __name__=='__main__':main()
