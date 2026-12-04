"""Project order/inventory driver with an attributed PackingSolver board backend.

This research bridge does not implement an independent native search algorithm.
"""
from dataclasses import asdict,replace
import hashlib
import json
import math
from pathlib import Path
import subprocess

from inrp.budget import BudgetExpired
from inrp.contour_constructor import BoardPlacement,make_state
from inrp.independent_constructor import (ConstructiveResult,Placement,_greedy_order,
    _result,_state_key,_validate,verify)


def pack_types(data):
    """Stable typed envelope input; keep source UIDs on this side of the API."""
    _validate(data);catalog={};groups=[];types=[]
    for item in data.items:
        angles=tuple(a for a in item.rotations if a==0 or data.allow_rotation)
        base=0 if 0 in angles else 90
        w,h=(item.height,item.width) if base==90 else (item.width,item.height)
        w,h=w+data.tool,h+data.tool;oriented=len(angles)==1
        key=(w,h,oriented,base)
        if key not in catalog:
            catalog[key]=len(types);groups.append(dict(ids=[],base_angle=base))
            types.append(dict(x=w,y=h,copies=0,oriented=oriented,profit=math.pow(w*h,1.1)))
        pos=catalog[key];groups[pos]['ids'].append(item.part_id);types[pos]['copies']+=1
    return dict(objective='knapsack',bin_types=[dict(x=data.width-2*data.trim,
        y=data.height-2*data.trim,copies=1,copies_min=0)],item_types=types),groups


def decode_pattern(data,groups,response,scope,*,budget=None):
    """Validate every native row before consuming any source identity."""
    if (not isinstance(response,dict) or response.get('feasible') is not True
            or not isinstance(response.get('placements'),list) or not response['placements']
            or type(response.get('items')) is not int
            or response['items']!=len(response['placements'])):
        raise ValueError('invalid or empty single-board certificate')
    used=[0]*len(groups);pieces=[]
    for row in response['placements']:
        if budget is not None:budget.require_open('search')
        if (not isinstance(row,dict) or type(row.get('type')) is not int
                or not 0<=row['type']<len(groups)
                or type(row.get('x')) is not int or type(row.get('y')) is not int
                or type(row.get('rotate')) is not bool):
            raise ValueError('invalid native type, coordinates or rotation')
        tid=row['type'];group=groups[tid]
        if used[tid]>=len(group['ids']):raise ValueError('native type inventory exceeded')
        angle=(group['base_angle']+(90 if row['rotate'] else 0))%180
        pieces.append(BoardPlacement(group['ids'][used[tid]],row['x'],row['y'],angle))
        used[tid]+=1
    make_state(data,pieces,request_scope=scope,budget=budget)
    return tuple(pieces)


class NativeBoardBackend:
    """Cold subprocess per board, all work charged to the parent deadline."""
    def __init__(self,binary,new_directory):
        self.binary=Path(binary).resolve()
        if not self.binary.is_file():raise ValueError('native board binary missing')
        self.directory=Path(new_directory);self.directory.mkdir(mode=0o700,exist_ok=False)
        self.calls=0

    def __call__(self,data,budget,scope):
        budget.require_open('search');payload,groups=pack_types(data)
        self.calls+=1;prefix=self.directory/f'board{self.calls:04d}'
        source=prefix.with_suffix('.input.json');output=prefix.with_suffix('.output.json')
        with source.open('x') as f:json.dump(payload,f,separators=(',',':'))
        budget.require_open('search');seconds=budget.search_remaining_s()
        try:
            process=subprocess.run([str(self.binary),str(source),str(output),str(seconds)],
                capture_output=True,text=True,timeout=seconds)
        except subprocess.TimeoutExpired as error:
            prefix.with_suffix('.failure.json').write_text(json.dumps(dict(error='native process timeout'))+'\n')
            raise BudgetExpired('native_board_process') from error
        prefix.with_suffix('.stdout.log').write_text(process.stdout)
        prefix.with_suffix('.stderr.log').write_text(process.stderr)
        budget.require_open('search')
        if process.returncode!=0:raise RuntimeError('native single-board process failed')
        response=json.loads(output.read_text());pieces=decode_pattern(data,groups,response,scope,budget=budget)
        budget.require_open('search')
        return pieces,dict(backend='PackingSolver 0.1.1397 single-board optimize',
            algorithm_label=response.get('algorithm_label'),native_profit=response.get('profit'),
            native_seconds=response.get('elapsed_seconds'),native_items=response['items'],
            upstream_algorithms_used=True)


def solve(data,budget,*,backend,request_scope=None):
    """One sequential board pass; complete validated candidates alone replace initial."""
    if not isinstance(request_scope,str) or not request_scope.strip():raise ValueError('explicit scope required')
    if not callable(backend):raise ValueError('callable board backend required')
    budget.require_open('search');_validate(data);started=budget.now();orders=[];best=None
    for key in (lambda p:min(p.width,p.height),lambda p:p.width*p.height,lambda p:max(p.width,p.height)):
        order=tuple(sorted(range(len(data.items)),key=lambda i:(-key(data.items[i]),
            -data.items[i].width*data.items[i].height,i)))
        if order not in orders:orders.append(order)
    for order in orders:
        try:candidate=_greedy_order(data,order,budget)
        except BudgetExpired:
            if best is None:raise
            break
        if best is None or len(candidate)<len(best):best=candidate
    incumbent=_result(data,best,{})
    meta=dict(initial_boards=incumbent.boards,
        initial_layout_sha256=hashlib.sha256(repr(tuple(_state_key(b) for b in best)).encode('ascii')).hexdigest(),
        initial_seconds=budget.now()-started,best_source='initial',candidate_complete=False,
        candidate_boards=None,candidate_items_packed=0,candidate_boards_completed=0,
        candidate_placements=None,interrupted=False,backend_error=None,board_calls=[],
        automatic_prefix_selection=False,method='project sequential order driver with injected single-board backend')
    remaining=data.items;placements=[];items={i.part_id:i for i in data.items}
    try:
        while remaining:
            budget.require_open('search');board=meta['candidate_boards_completed']+1
            subset=replace(data,items=remaining);scope=f'{request_scope}:board-{board}';t=budget.now()
            pieces,details=backend(subset,budget,scope)
            budget.require_open('search')
            checked=make_state(subset,pieces,request_scope=scope,budget=budget)
            if not checked.placed:raise ValueError('single-board backend made no progress')
            used={p.part_id for p in checked.placed}
            for piece in checked.placed:
                item=items[piece.part_id];w,h=(item.height,item.width) if piece.angle==90 else (item.width,item.height)
                placements.append(Placement(board,piece.part_id,item.source_part_id,
                    (2*(piece.x+data.trim)+data.tool)/200,(2*(piece.y+data.trim)+data.tool)/200,
                    w/100,h/100,piece.angle==90))
            remaining=tuple(i for i in remaining if i.part_id not in used)
            meta['board_calls'].append(dict(board=board,parts=len(used),remaining=len(remaining),
                elapsed_seconds=budget.now()-t,**details))
            meta.update(candidate_items_packed=len(placements),candidate_boards_completed=board)
        candidate=ConstructiveResult(meta['candidate_boards_completed'],tuple(placements),{})
        budget.require_open('result_validation');verify(data,candidate)
        meta.update(candidate_complete=True,candidate_boards=candidate.boards,
            candidate_placements=[asdict(p) for p in candidate.placements])
        if candidate.boards<incumbent.boards:incumbent=candidate;meta['best_source']='native_board_candidate'
    except BudgetExpired:meta['interrupted']=True
    except (ValueError,RuntimeError,OSError) as error:meta['backend_error']=repr(error)
    budget.require_open('result_validation');result=replace(incumbent,meta=meta);verify(data,result)
    budget.require_open('result_validated');return result
