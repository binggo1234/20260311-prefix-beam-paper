"""Saved-layout comparison under board relabeling and identical-copy symmetry."""
from collections import Counter,defaultdict
from decimal import Decimal


def require(condition,message):
    if not condition:raise ValueError(message)


def _describe(shapes,placements):
    n=len(shapes);require(n>0,'empty source')
    require(Counter(p['uid'] for p in placements)==Counter(range(1,n+1)),'incomplete/duplicate source UID')
    boards=defaultdict(Counter);boxes=defaultdict(list);areas=Counter();horizontal=Counter()
    for p in placements:
        require(all(type(p[k]) is int for k in ('uid','board','x','y','w','h')),'integer units required')
        uid,b=p['uid'],p['board'];require(b>0,'positive board IDs required')
        sw,sh=shapes[uid-1];require(type(sw) is int and type(sh) is int and min(sw,sh)>0,'source dimensions')
        x,y,w,h=(p[k] for k in ('x','y','w','h'))
        require((w,h) in ((sw+600,sh+600),(sh+600,sw+600)),'wrong tool envelope')
        require(x>=500 and y>=500 and x+w<=243500 and y+h<=121500,'outside trimmed stock')
        for ox,oy,ow,oh in boxes[b]:
            require(min(x+w,ox+ow)<=max(x,ox) or min(y+h,oy+oh)<=max(y,oy),'overlapping envelopes')
        boxes[b].append((x,y,w,h));t=tuple(sorted((sw,sh)));boards[b][t]+=1;areas[b]+=sw*sh
        if sw!=sh and w>h:horizontal[t]+=1
    stock=244000*122000
    stats={'boards':len(boards),'at_least95pct_boards':sum(100*a>=95*stock for a in areas.values()),
           'below90pct_boards':sum(100*a<90*stock for a in areas.values()),
           'pooled_net_utilization_pct':str(Decimal(100)*sum(areas.values())/(stock*len(boards)))}
    return dict(boards),horizontal,areas,stats


def compare(shapes,old,new):
    from scipy.optimize import linear_sum_assignment
    ob,oh,oa,os=_describe(shapes,old);nb,nh,na,ns=_describe(shapes,new)
    old_ids,new_ids=sorted(ob),sorted(nb)
    weights=[[sum((ob[a]&nb[b]).values()) for b in new_ids] for a in old_ids]
    rows,cols=linear_sum_assignment(weights,maximize=True)
    matches=[{'old_board':old_ids[int(i)],'new_board':new_ids[int(j)],'shared_parts':weights[int(i)][int(j)]}
             for i,j in zip(rows,cols)]
    kept=sum(p['shared_parts'] for p in matches);n=len(shapes)
    old_signatures=Counter(tuple(sorted(v.items())) for v in ob.values())
    new_signatures=Counter(tuple(sorted(v.items())) for v in nb.values())
    differences=[{'shape_units':list(t),'old_long_axis_x':oh[t],'new_long_axis_x':nh[t],
                  'minimum_changed_copies':abs(oh[t]-nh[t])} for t in sorted(set(oh)|set(nh))]
    return {'parts':n,'old_boards':len(ob),'new_boards':len(nb),'maximum_same_board_parts':kept,
            'minimum_regrouped_parts':n-kept,'minimum_regrouped_pct':str(Decimal(100)*(n-kept)/n),
            'minimum_reoriented_parts':sum(abs(oh[t]-nh[t]) for t in set(oh)|set(nh)),
            'shared_complete_board_compositions':sum((old_signatures&new_signatures).values()),
            'old_density':os,'new_density':ns,'board_matches':matches,'orientation_details':differences,
            'old_board_counts':{str(b):sum(ob[b].values()) for b in old_ids},
            'new_board_counts':{str(b):sum(nb[b].values()) for b in new_ids}}
