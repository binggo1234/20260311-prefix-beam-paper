"""Experimental basic-first full-order contour driver with explicit board closure.

A complete closed construction precedes optional wide search. Only closed board
states are sealed, and complete whole-order incumbents survive interruption.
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
        self.parent=parent
        self.deadline=min(parent.search_deadline,parent.now()+seconds)

    def require_open(self,phase):
        self.parent.require_open('search')
        if self.parent.now()>=self.deadline:
            raise BudgetExpired('contour_board_slice')


def _order_pass(data,budget,request_scope,wide,board_seconds):
    started=budget.now();remaining=data.items;placements=[]
    items={i.part_id:i for i in data.items}
    phase='wide' if wide else 'basic'
    stats=dict(phase=phase,complete=False,interrupted=False,boards_completed=0,
        items_packed=0,candidate_boards=None,board_search=[],failed_board=None)
    record=None
    try:
        while remaining:
            board=len(stats['board_search'])+1
            scope=f'{request_scope}:{phase}:board-{board}'
            record=dict(board=board,request_scope=scope,remaining_parts=len(remaining),
                directions=[],closed=False)
            budget.require_open('search')
            subset=replace(data,items=remaining);best=None
            for direction in ('X','Y'):
                t=budget.now()
                try:result=contour.finish_board(subset,budget,request_scope=scope,direction=direction)
                except BudgetExpired:
                    record['directions'].append(dict(role='basic',direction=direction,
                        validation_interrupted=True,elapsed_seconds=budget.now()-t))
                    continue
                record['directions'].append(dict(result.meta,role='basic',elapsed_seconds=budget.now()-t))
                if result.meta['closed'] and (best is None or contour._best_key(result.state)<contour._best_key(best)):
                    best=result.state;record['selected_role']='basic-'+direction
                if result.all_items_placed and result.meta['closed']:break
            if best is None:
                stats['failed_board']=record;stats['interrupted']=True
                break
            if wide and best.remaining and not budget.expired(phase='search'):
                deadline=min(budget.search_deadline,budget.now()+board_seconds)
                record['optional_search_deadline']=deadline
                for direction in ('X','Y'):
                    available=max(0.0,deadline-budget.now())
                    part=_SliceBudget(budget,available/2 if direction=='X' else available)
                    t=budget.now()
                    try:searched=contour.complete_board(subset,part,request_scope=scope,direction=direction)
                    except BudgetExpired:
                        record['directions'].append(dict(role='search',direction=direction,
                            validation_interrupted=True,elapsed_seconds=budget.now()-t))
                        continue
                    record['directions'].append(dict(searched.meta,role='search',elapsed_seconds=budget.now()-t))
                    if not searched.state.placed:continue
                    t=budget.now()
                    try:finished=contour.finish_board(subset,budget,request_scope=scope,state=searched.state)
                    except BudgetExpired:
                        record['directions'].append(dict(role='finish',direction=direction,
                            validation_interrupted=True,elapsed_seconds=budget.now()-t))
                        continue
                    record['directions'].append(dict(finished.meta,role='finish',elapsed_seconds=budget.now()-t))
                    if finished.meta['closed'] and contour._best_key(finished.state)<contour._best_key(best):
                        best=finished.state;record['selected_role']='finished-search-'+direction
                    if finished.all_items_placed and finished.meta['closed']:break
            # The selected state is either a closed basic result or a closed
            # extension of a search subset. An interrupted subset cannot seal.
            used={p.part_id for p in best.placed}
            if not used:raise RuntimeError('closed contour construction made no progress')
            for piece in best.placed:
                item=items[piece.part_id]
                w,h=(item.height,item.width) if piece.angle==90 else (item.width,item.height)
                placements.append(Placement(board,piece.part_id,item.source_part_id,
                    (2*(piece.x+data.trim)+data.tool)/200,
                    (2*(piece.y+data.trim)+data.tool)/200,w/100,h/100,piece.angle==90))
            remaining=tuple(i for i in remaining if i.part_id not in used)
            record.update(closed=True,packed_parts=len(used),selected_direction=best.direction,
                selected_placements=[asdict(p) for p in best.placed])
            stats['board_search'].append(record);record=None
            stats['boards_completed']=board;stats['items_packed']=len(placements)
        if not remaining:
            candidate=ConstructiveResult(len(stats['board_search']),tuple(placements),{})
            budget.require_open('result_validation');verify(data,candidate)
            stats.update(complete=True,candidate_boards=candidate.boards)
        else:candidate=None
    except BudgetExpired:
        candidate=None;stats['interrupted']=True
        if record is not None:stats['failed_board']=record
    stats['elapsed_seconds']=budget.now()-started
    return candidate,stats


def solve(data,budget,*,request_scope=None,board_seconds=3.0):
    """Construct a closed complete basic candidate before optional wide search."""
    if not isinstance(request_scope,str) or not request_scope.strip():
        raise ValueError('nonempty request_scope required')
    if not math.isfinite(board_seconds) or board_seconds<=0:
        raise ValueError('positive finite board_seconds required')
    budget.require_open('search');_validate(data);started=budget.now()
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
        contour_items_packed=0,contour_candidate_boards=None,contour_candidate_placements=None,
        contour_failed_board=None,board_seconds_cap=board_seconds,basic_complete=False,
        wide_attempted=False,wide_complete=False,wide_interrupted=False,
        selected_candidate_phase=None,passes=[],board_search=[],
        allocation='whole closed basic pass before optional wide pass; no area-based slices')
    for order in orders:
        try:candidate=_greedy_order(data,order,budget)
        except BudgetExpired:
            if best is None:raise
            meta['initial_interrupted']=True;break
        meta['initial_completed']+=1
        if best is None or len(candidate)<len(best):best=candidate
    meta['initial_boards']=len(best)
    meta['initial_layout_sha256']=hashlib.sha256(repr(tuple(_state_key(b) for b in best)).encode('ascii')).hexdigest()
    incumbent=_result(data,best,{})
    meta['initial_seconds']=budget.now()-started
    basic,basic_stats=_order_pass(data,budget,request_scope,False,board_seconds)
    meta['passes'].append(basic_stats);meta['basic_complete']=basic_stats['complete']
    contour_best=basic;selected_stats=basic_stats
    if basic is not None and not budget.expired(phase='search'):
        meta['wide_attempted']=True
        wide,wide_stats=_order_pass(data,budget,request_scope,True,board_seconds)
        meta['passes'].append(wide_stats)
        meta['wide_complete']=wide_stats['complete'];meta['wide_interrupted']=wide_stats['interrupted']
        if wide is not None and wide.boards<contour_best.boards:
            contour_best=wide;selected_stats=wide_stats
    meta['contour_complete']=contour_best is not None
    meta['contour_interrupted']=contour_best is None
    meta['board_search']=selected_stats['board_search']
    meta['contour_boards_completed']=selected_stats['boards_completed']
    meta['contour_items_packed']=selected_stats['items_packed']
    meta['contour_failed_board']=selected_stats['failed_board']
    if contour_best is not None:
        meta['selected_candidate_phase']=selected_stats['phase']
        meta['contour_candidate_boards']=contour_best.boards
        meta['contour_candidate_placements']=[asdict(p) for p in contour_best.placements]
        if contour_best.boards<incumbent.boards:
            incumbent=contour_best;meta['best_source']='contour'
    budget.require_open('result_validation')
    result=replace(incumbent,meta=meta);verify(data,result)
    budget.require_open('result_validated')
    return result
