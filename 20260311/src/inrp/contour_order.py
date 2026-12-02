"""Experimental full-order driver for the unchanged single-board contour core.

Sequential boards use proportional parent-bounded time slices. Complete greedy
incumbents survive an unfinished contour pass. No automatic prefix selection.
"""
from dataclasses import asdict,replace
import hashlib
import math

from .budget import BudgetExpired
from . import contour_constructor as contour
from .independent_constructor import (ConstructiveResult,Placement,_greedy_order,
    _result,_state_key,_validate,verify)


class _SliceBudget:
    def __init__(self,parent,seconds):
        self.parent = parent
        self.deadline = min(parent.search_deadline,parent.now()+seconds)

    def require_open(self,phase):
        self.parent.require_open('search')
        if self.parent.now() >= self.deadline:
            raise BudgetExpired('contour_board_slice')


def solve(data,budget,*,request_scope=None,board_seconds=3.0):
    """Keep a complete incumbent; report contour candidate completion separately."""
    if not isinstance(request_scope,str) or not request_scope.strip():
        raise ValueError('nonempty request_scope required')
    if not math.isfinite(board_seconds) or board_seconds <= 0:
        raise ValueError('positive finite board_seconds required')
    budget.require_open('search')
    _validate(data)
    indices=range(len(data.items));orders=[]
    for key in (lambda p:min(p.width,p.height),lambda p:p.width*p.height,
                lambda p:max(p.width,p.height)):
        order=tuple(sorted(indices,key=lambda i:(-key(data.items[i]),
                    -data.items[i].width*data.items[i].height,i)))
        if order not in orders:orders.append(order)
    best=None
    meta=dict(automatic_prefix_selection=False,initial_completed=0,initial_interrupted=False,
        initial_boards=None,initial_layout_sha256=None,best_source='initial',
        contour_complete=False,contour_interrupted=False,contour_boards_completed=0,
        contour_items_packed=0,contour_candidate_boards=None,
        contour_candidate_placements=None,contour_failed_board=None,board_seconds_cap=board_seconds,
        allocation='remaining_search_time / remaining_envelope_area_lower_bound',
        directions=('X','Y'),queue_sizes=(1,128),board_search=[])
    for order in orders:
        try:candidate=_greedy_order(data,order,budget)
        except BudgetExpired:
            if best is None:raise
            meta['initial_interrupted']=True
            break
        meta['initial_completed']+=1
        if best is None or len(candidate)<len(best):best=candidate
    meta['initial_boards']=len(best)
    meta['initial_layout_sha256']=hashlib.sha256(repr(tuple(_state_key(b) for b in best)).encode('ascii')).hexdigest()
    incumbent=_result(data,best,{})
    remaining=data.items;placements=[];items={p.part_id:p for p in data.items}
    capacity=(data.width-2*data.trim)*(data.height-2*data.trim)
    try:
        while remaining:
            budget.require_open('search')
            area=sum((p.width+data.tool)*(p.height+data.tool) for p in remaining)
            lower=max(1,(area+capacity-1)//capacity)
            seconds=min(board_seconds,budget.search_remaining_s()/lower)
            deadline=min(budget.search_deadline,budget.now()+seconds)
            board=len(meta['board_search'])+1;subset=replace(data,items=remaining)
            state=None;record=dict(board=board,remaining_parts=len(remaining),allowance_seconds=seconds,directions=[])
            for direction in ('X','Y'):
                available=max(0.0,deadline-budget.now())
                slice_budget=_SliceBudget(budget,available/2 if direction=='X' else available)
                try:
                    result=contour.complete_board(subset,slice_budget,
                        request_scope=f'{request_scope}:board-{board}',direction=direction)
                except BudgetExpired:
                    record['directions'].append(dict(direction=direction,validation_interrupted=True))
                    continue
                record['directions'].append(dict(result.meta))
                if state is None or contour._best_key(result.state)<contour._best_key(state):state=result.state
                if result.all_items_placed:break
            if state is None or not state.placed:
                meta['contour_failed_board']=record
                meta['contour_interrupted']=True
                break
            used={p.part_id for p in state.placed}
            for piece in state.placed:
                item=items[piece.part_id]
                w,h=(item.height,item.width) if piece.angle==90 else (item.width,item.height)
                placements.append(Placement(board,piece.part_id,item.source_part_id,
                    (2*(piece.x+data.trim)+data.tool)/200,
                    (2*(piece.y+data.trim)+data.tool)/200,w/100,h/100,piece.angle==90))
            remaining=tuple(p for p in remaining if p.part_id not in used)
            record['packed_parts']=len(used)
            meta['board_search'].append(record)
            meta['contour_boards_completed']=board
            meta['contour_items_packed']=len(placements)
        if not remaining:
            candidate=ConstructiveResult(len(meta['board_search']),tuple(placements),{})
            budget.require_open('result_validation')
            verify(data,candidate)
            meta['contour_complete']=True
            meta['contour_candidate_boards']=candidate.boards
            meta['contour_candidate_placements']=[asdict(p) for p in candidate.placements]
            if candidate.boards<incumbent.boards:
                incumbent=candidate;meta['best_source']='contour'
    except BudgetExpired:meta['contour_interrupted']=True
    budget.require_open('result_validation')
    result=replace(incumbent,meta=meta)
    verify(data,result)
    budget.require_open('result_validated')
    return result
