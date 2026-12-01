"""Verify the direct default entry and its saved certificates on synthetic data."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def verify(instance, result, certificate):
    assert result['full'] and result['feasible']
    rows = list(csv.DictReader(certificate.open()))
    bins = {int(r['BIN']):int(r['COPIES']) for r in rows if r['TYPE']=='BIN'}
    pool = Counter()
    boxes = defaultdict(list)
    stock = instance['bin_types'][0]
    for r in rows:
        if r['TYPE'] != 'ITEM':
            continue
        bid, tid, x, y, w, h = (int(r[k]) for k in ('BIN','ID','X','Y','LX','LY'))
        assert int(r['COPIES']) in (1, bins[bid])
        item = instance['item_types'][tid]
        assert (w,h)==(item['x'],item['y']) or (not item['oriented'] and (w,h)==(item['y'],item['x']))
        assert min(x,y)>=0 and x+w<=stock['x'] and y+h<=stock['y']
        for a,b,c,d in boxes[bid]:
            assert x+w<=a or a+c<=x or y+h<=b or b+d<=y
        boxes[bid].append((x,y,w,h))
        pool[tid] += bins[bid]
    assert pool == {i:r['copies'] for i,r in enumerate(instance['item_types'])}
    assert sum(bins.values())==result['boards']


def main():
    binary = Path(sys.argv[1]).resolve()
    cases = [
        (dict(x=3,y=4,copies=2), [dict(x=4,y=3,copies=2,oriented=False)], 2),
        (dict(x=100,y=60,copies=3), [dict(x=60,y=60,copies=1,oriented=False),
                                   dict(x=40,y=60,copies=1,oriented=False)], 1),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for i,(stock,items,expected) in enumerate(cases):
            instance=dict(objective='bin-packing',bin_types=[stock],item_types=items)
            path=folder/f'{i}.json';prefix=folder/f'output_{i}'
            path.write_text(json.dumps(instance))
            args=[str(binary),str(path),str(prefix),'2']
            p=subprocess.run(args,capture_output=True,text=True,timeout=7)
            assert p.returncode==0,p.stderr
            result=json.loads(prefix.with_suffix('.json').read_text())
            verify(instance,result,prefix.with_suffix('.csv'))
            assert result['boards']==expected
            events=json.loads(prefix.with_suffix('.events.json').read_text())
            assert events and any(e['full'] for e in events)
            assert all('algorithm_label' in e for e in events)
            before=prefix.with_suffix('.json').read_bytes()
            assert subprocess.run(args,capture_output=True,timeout=7).returncode!=0
            assert prefix.with_suffix('.json').read_bytes()==before
    print(json.dumps(dict(cases_passed=2,geometry_checked=True,algorithm_labels_recorded=True,
                          existing_outputs_preserved=True)))


if __name__=='__main__':
    main()
