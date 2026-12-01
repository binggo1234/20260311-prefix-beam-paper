"""Independently check adopted SVC patterns and decode inherited source labels.

A winning queue label records where the returned solution was reported, not all
queues attempted or a proof that later searches were unnecessary.
"""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import sys


def parse_label(label):
    result=dict(backend='unknown',guide=None,direction=None,winning_queue=None)
    match=re.fullmatch(r'TS g (\d+) d (X|Y|Any) q (\d+)',label)
    if match:
        result.update(backend='tree_search',guide=int(match[1]),direction=match[2],winning_queue=int(match[3]))
    else:
        match=re.fullmatch(r'TSMS n (\d+)',label)
        if match:result.update(backend='maximal_spaces',winning_queue=int(match[1]))
    return result


def require(condition,message):
    if not condition:raise ValueError(message)


def check_pattern(rows,items,stock):
    counts=Counter();rectangles=[]
    for row in rows:
        require(len(row)==5,'invalid pattern record')
        bin_id,type_id,x,y,rotated=row
        require(all(type(v) is int for v in (bin_id,type_id,x,y)) and type(rotated) is bool,'invalid geometry types')
        require(bin_id==0 and 0<=type_id<len(items),'invalid pattern type/bin')
        item=items[type_id]
        require(not rotated or not item['oriented'],'forbidden rotation')
        w,h=(item['y'],item['x']) if rotated else (item['x'],item['y'])
        require(x>=0 and y>=0 and x+w<=stock['x'] and y+h<=stock['y'],'pattern outside stock')
        for px,py,pw,ph in rectangles:
            require(x+w<=px or px+pw<=x or y+h<=py or py+ph<=y,'pattern overlap')
        rectangles.append((x,y,w,h));counts[type_id]+=1
    return counts


def audit_trace(trace):
    require(trace.get('enabled') is True,'trace must be enabled')
    records=trace['records'];begins=[r for r in records if r['kind']=='svc_begin']
    require(len(begins)==1 and records[0]['kind']=='svc_begin','one first-pass SVC scope required')
    model=begins[0];require(len(model['bin_types'])==1,'one stock required')
    items=model['item_types'];stock=model['bin_types'][0]
    remaining={i:t['copies'] for i,t in enumerate(items)}
    labels=Counter();sources={};calls=[];adopted=[];boards=0;profit_exponent_matches=True;pending=None
    for row in records[1:]:
        require(row['iteration']==0,'only the first SVC pass is supported')
        require(row['board_start']==boards,'non-contiguous board range')
        if row['kind']=='subproblem':
            require(pending is None,'one pending subproblem per single-stock decision required')
            available={r['original_type']:r['copies'] for r in row['remaining']}
            require(len(available)==len(row['remaining']),'duplicate remaining type')
            require(available=={i:v for i,v in remaining.items() if v>0},'remaining demand mismatch')
            counts=check_pattern(row['pattern'],items,stock)
            require(sum(counts.values())==row['items'],'reported subproblem count mismatch')
            require(all(n<=remaining[i] for i,n in counts.items()),'subproblem exceeds demand')
            profits={r['original_type']:r['profit'] for r in row['remaining']}
            require(math.isclose(sum(profits[i]*n for i,n in counts.items()),row['profit'],rel_tol=1e-10,abs_tol=1e-8),'profit mismatch')
            profit_exponent_matches &= all(math.isclose(r['profit'],(items[r['original_type']]['x']*items[r['original_type']]['y'])**1.1,rel_tol=1e-12) for r in row['remaining'])
            calls.append(row);pending=row
        elif row['kind']=='selected_pattern':
            copies=row['copies'];require(type(copies) is int and copies>0,'invalid pattern copies')
            require(row['board_end']==boards+copies,'invalid board end')
            counts=check_pattern(row['pattern'],items,stock);require(bool(counts),'empty adopted pattern')
            require(pending is not None and pending['pattern']==row['pattern'],'adopted pattern must match exactly one pending subproblem')
            require(pending['feasible'] is True,'adopted subproblem must be feasible')
            label=pending['algorithm_label'];labels[label]+=copies
            pending=None
            decoded=parse_label(label);key=tuple(decoded.items())
            source=sources.setdefault(key,dict(decoded,boards=0,patterns=0))
            source['boards']+=copies;source['patterns']+=1
            for i,n in counts.items():
                remaining[i]-=copies*n;require(remaining[i]>=0,'adopted pattern exceeds inventory')
            area=sum(items[i]['x']*items[i]['y']*n for i,n in counts.items())
            adopted.append(dict(board_start=boards,board_end=boards+copies,copies=copies,
                items_per_pattern=sum(counts.values()),types_per_pattern=len(counts),
                envelope_fill_percent=100*area/(stock['x']*stock['y']),algorithm_label=label,**decoded))
            boards+=copies
        else:raise ValueError('unknown trace event')
    require(pending is None,'unconsumed trailing subproblem')
    require(all(v==0 for v in remaining.values()),'SVC construction is incomplete')
    require(boards<=stock['copies'],'stock inventory exceeded')
    return dict(boards=boards,parts=sum(t['copies'] for t in items),patterns=len(adopted),subproblems=len(calls),
        winning_labels_by_boards=dict(labels),sources=list(sources.values()),
        unknown_source_boards=sum(s['boards'] for s in sources.values() if s['backend']=='unknown'),
        first_pass_profits_equal_area_power_1_1=bool(profit_exponent_matches),
        adopted_patterns=adopted,construction_geometry_and_inventory_verified=True,
        labels_are_inherited_provenance_not_causal_attribution=True)


def audit_original_embedding(trace, original, final_csv):
    """Bridge the no-deletion/no-merge reduction case to the original envelope.

    Version 0.1.1397 emits each surviving type in original ID order. Requiring
    unchanged type count and per-ID demand restricts this check to that case;
    all original footprints must also fit the recorded internal footprints.
    Never use this bridge for reductions that remove or merge types.
    """
    audit_trace(trace)
    model=trace['records'][0];raw=original['item_types'];internal=model['item_types']
    require(len(raw)==len(internal),'embedding requires every original type to survive')
    require(len(original['bin_types'])==1,'one original stock required')
    stock=original['bin_types'][0]
    require((stock['x'],stock['y'])==(model['bin_types'][0]['x'],model['bin_types'][0]['y']),'changed stock unsupported')
    for a,b in zip(raw,internal):
        require(a['copies']==b['copies'],'per-ID demand changed; explicit reduction map required')
        require(a['x']<=b['x'] and a['y']<=b['y'],'original footprint not contained in internal footprint')
        require(not a.get('oriented',True) or b['oriented'],'orientation constraint relaxed')
    groups=[]
    for row in trace['records']:
        if row['kind']=='selected_pattern':
            counts=check_pattern(row['pattern'],raw,stock)
            groups.extend([counts]*row['copies'])
    final_patterns={};final_copies={}
    with Path(final_csv).open() as file:
        for row in csv.DictReader(file):
            b=int(row['BIN'])
            if row['TYPE']=='BIN':
                require(b not in final_copies,'duplicate final bin')
                final_copies[b]=int(row['COPIES'])
            elif row['TYPE']=='ITEM':final_patterns.setdefault(b,Counter())[int(row['ID'])]+=1
    final_groups=[]
    for b,copies in final_copies.items():
        require(copies>0,'invalid final copies')
        final_groups.extend([final_patterns.get(b,Counter())]*copies)
    require(groups==final_groups,'final per-board original-type groups differ from SVC construction')
    return dict(original_coordinate_geometry_verified=True,final_board_type_groups_match=True,
        no_removed_types_and_per_id_copies_verified=True,
        dimension_changed_types=sum((a['x'],a['y'])!=(b['x'],b['y']) for a,b in zip(raw,internal)),
        orientation_restricted_types=sum(not a.get('oriented',True) and b['oriented'] for a,b in zip(raw,internal)))


if __name__=='__main__':
    print(json.dumps(audit_trace(json.loads(Path(sys.argv[1]).read_text())),indent=2))
