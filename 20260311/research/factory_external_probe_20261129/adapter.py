"""Exact nominal/tool-envelope adapter and saved-only external certificate audit."""
from collections import Counter
from decimal import Decimal, InvalidOperation
import csv
import io


def require(condition,message):
    if not condition:raise ValueError(message)


def integer(value):
    try:number=Decimal(str(value))
    except InvalidOperation as exc:raise ValueError('not a number') from exc
    require(number.is_finite() and number==number.to_integral_value(),'integer required')
    return int(number)


def convert(rows):
    require(bool(rows),'empty order')
    shapes=[];types=[];groups=[];lookup={}
    for uid,row in enumerate(rows,1):
        dims=tuple(integer(Decimal(row[k])*100) for k in ('Fleng','Fwidth'))
        require(min(dims)>0,'nonpositive source dimension')
        w,h=dims;ew,eh=w+600,h+600
        require((ew<=243000 and eh<=121000) or (eh<=243000 and ew<=121000),'oversized item')
        shapes.append([w,h])
        if dims not in lookup:
            lookup[dims]=len(types);types.append({'x':ew,'y':eh,'copies':0,'oriented':False});groups.append([])
        index=lookup[dims];types[index]['copies']+=1;groups[index].append(uid)
    return {'instance':{'objective':'bin-packing','bin_types':[{'x':243000,'y':121000,'copies':len(rows)}],
                        'item_types':types},'uids_by_type':groups,'source_shapes':shapes}


def audit(spec,certificate):
    reader=csv.DictReader(io.StringIO(certificate))
    require(reader.fieldnames==['TYPE','ID','COPIES','BIN','X','Y','LX','LY','GROUP_ID'],'certificate columns')
    patterns={};items={};n=len(spec['source_shapes'])
    for row in reader:
        kind=row['TYPE'];bid=integer(row['BIN'])
        require(bid>=0,'invalid bin index')
        if kind=='BIN':
            require(bid not in patterns and integer(row['ID'])==0,'duplicate/wrong bin')
            require(tuple(integer(row[k]) for k in ('X','Y','LX','LY'))==(0,0,243000,121000),'wrong stock')
            copies=integer(row['COPIES']);require(1<=copies<=n,'invalid bin copies')
            patterns[bid]=copies
        elif kind=='ITEM':
            require(integer(row['COPIES'])==1 and integer(row['GROUP_ID'])==0,'unsupported item multiplicity/group')
            tid=integer(row['ID']);require(0<=tid<len(spec['uids_by_type']),'unknown item type')
            x,y,w,h=(integer(row[k]) for k in ('X','Y','LX','LY'))
            expected=spec['instance']['item_types'][tid];ew,eh=expected['x'],expected['y']
            require((w,h) in ((ew,eh),(eh,ew)),'wrong envelope/orientation')
            require(x>=0 and y>=0 and x+w<=243000 and y+h<=121000,'trim/envelope boundary')
            items.setdefault(bid,[]).append((tid,x,y,w,h))
        else:raise ValueError('unsupported certificate record')
    require(patterns and set(items)==set(patterns) and sum(patterns.values())<=n,'empty or unmatched bins')
    remaining=[list(reversed(uids)) for uids in spec['uids_by_type']]
    placements=[];boards=0
    for bid,copies in patterns.items():
        pattern=items[bid]
        for i,(_,x,y,w,h) in enumerate(pattern):
            for _,ox,oy,ow,oh in pattern[:i]:
                require(min(x+w,ox+ow)<=max(x,ox) or min(y+h,oy+oh)<=max(y,oy),'overlapping envelopes')
        for _ in range(copies):
            boards+=1
            for tid,x,y,w,h in pattern:
                require(bool(remaining[tid]),'extra source copy');uid=remaining[tid].pop()
                sw,sh=spec['source_shapes'][uid-1]
                placements.append({'uid':uid,'board':boards,'x':x+500,'y':y+500,'w':w,'h':h,
                                   'rotated':(w,h)!=(sw+600,sh+600)})
    require(Counter(p['uid'] for p in placements)==Counter(range(1,n+1)),'missing source copies')
    require(all(not uids for uids in remaining),'remaining source copies')
    area=sum(Decimal(w)*h for w,h in spec['source_shapes'])/10000
    return {'boards':boards,'parts':n,'nominal_area_mm2':str(area),
            'net_utilization_pct':str(100*area/(Decimal(2440)*1220*boards)),'placements':placements}
