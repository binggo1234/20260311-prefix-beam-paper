"""Independent integer MaxRects constructor with bounded single-board beam search.

This implements established constructive/search ideas in project-owned code. It
is a new implementation, not a claim that MaxRects or beam search is novel.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import heapq
import json
from pathlib import Path
from typing import Any, Mapping, Tuple

from .budget import BudgetExpired, TotalBudget


@dataclass(frozen=True)
class Item:
    part_id: str
    source_part_id: str
    width: int
    height: int
    rotations: Tuple[int, ...] = (0, 90)


@dataclass(frozen=True)
class ConstructiveInstance:
    width: int
    height: int
    items: Tuple[Item, ...]
    trim: int = 0
    tool: int = 0
    allow_rotation: bool = True


@dataclass(frozen=True)
class Placement:
    panel_id: int
    part_id: str
    source_part_id: str
    x_mm: float
    y_mm: float
    nominal_width_mm: float
    nominal_height_mm: float
    rotated: bool


@dataclass(frozen=True)
class ConstructiveResult:
    boards: int
    placements: Tuple[Placement, ...]
    meta: Mapping[str, Any]
    full: bool = True
    feasible: bool = True


@dataclass(frozen=True)
class _State:
    free: tuple
    placed: tuple = ()
    used: frozenset = frozenset()
    area: int = 0


def _ticks(value, scale=100):
    try:
        number = Decimal(str(value)) * scale
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError('geometry must be finite and exactly representable')
        return int(number)
    except (InvalidOperation, TypeError) as error:
        raise ValueError('invalid geometry') from error


def parse_request(request):
    """Read nominal millimetres, preserving existing request identity fields."""
    if request.get('geometry_semantics', 'nominal_with_tool_clearance') != 'nominal_with_tool_clearance':
        raise ValueError('unsupported geometry semantics')
    if type(request.get('allow_rotation', True)) is not bool:
        raise ValueError('allow_rotation must be boolean')
    try:
        items = tuple(Item(p['part_id'], p['source_part_id'],
                           _ticks(p['nominal_width_mm']), _ticks(p['nominal_height_mm']),
                           tuple(p.get('allowed_rotations_deg', (0, 90))))
                      for p in request['parts'])
        data = ConstructiveInstance(_ticks(request.get('board_width_mm', 2440)),
            _ticks(request.get('board_height_mm', 1220)), items,
            _ticks(request.get('trim_mm', 5)), _ticks(request.get('tool_diameter_mm', 6)),
            request.get('allow_rotation', True))
    except (KeyError, TypeError) as error:
        raise ValueError('invalid packing request') from error
    _validate(data)
    return data


def _orientations(data, item):
    for angle in item.rotations:
        if angle == 90 and not data.allow_rotation:
            continue
        w, h = (item.height, item.width) if angle == 90 else (item.width, item.height)
        yield w + data.tool, h + data.tool, angle


def _validate(data):
    if (any(type(v) is not int for v in (data.width, data.height, data.trim, data.tool))
            or min(data.width, data.height) <= 0 or min(data.trim, data.tool) < 0
            or min(data.width, data.height) <= 2 * data.trim
            or type(data.allow_rotation) is not bool or not data.items):
        raise ValueError('invalid board geometry or empty inventory')
    ids = []
    for item in data.items:
        if (not isinstance(item.part_id, str) or not item.part_id
                or not isinstance(item.source_part_id, str) or not item.source_part_id
                or type(item.width) is not int or type(item.height) is not int
                or min(item.width, item.height) <= 0):
            raise ValueError('invalid item identity or dimensions')
        if (not isinstance(item.rotations, tuple) or not item.rotations
                or any(type(a) is not int or a not in (0, 90) for a in item.rotations)
                or len(set(item.rotations)) != len(item.rotations)):
            raise ValueError('invalid allowed rotations')
        if not any(w <= data.width - 2*data.trim and h <= data.height - 2*data.trim
                   for w, h, _ in _orientations(data, item)):
            raise ValueError(f'item cannot fit on board: {item.part_id}')
        ids.append(item.part_id)
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate part_id')


def _root(data):
    return _State(((data.trim, data.trim, data.width-2*data.trim, data.height-2*data.trim),))


def _free_after(free, box):
    x, y, w, h = box
    pieces = set()
    for a, b, c, d in free:
        if x+w <= a or a+c <= x or y+h <= b or b+d <= y:
            pieces.add((a, b, c, d))
            continue
        if a < x: pieces.add((a, b, x-a, d))
        if x+w < a+c: pieces.add((x+w, b, a+c-x-w, d))
        if b < y: pieces.add((a, b, c, y-b))
        if y+h < b+d: pieces.add((a, y+h, c, b+d-y-h))
    # Free rectangles can overlap. Remove duplicate rectangles before testing
    # containment so equal copies cannot accidentally eliminate each other.
    return tuple(r for r in sorted(pieces) if not any(
        r != q and q[0] <= r[0] and q[1] <= r[1]
        and r[0]+r[2] <= q[0]+q[2] and r[1]+r[3] <= q[1]+q[3]
        for q in pieces))


def _item_actions(data, state, idx, budget):
    seen = set()
    for a, b, c, d in state.free:
        budget.require_open('search')
        for w, h, angle in _orientations(data, data.items[idx]):
            if w > c or h > d: continue
            for x, y in ((a,b), (a+c-w,b), (a,b+d-h), (a+c-w,b+d-h)):
                geometry = (x, y, w, h, angle)
                if geometry in seen: continue
                seen.add(geometry)
                fit = (min(c-w, d-h), max(c-w, d-h), y, x, angle, idx)
                yield ((-w*h,) + fit, idx, x, y, w, h, angle)



def _select_actions(data, actions, limit, mode):
    """Keep the old ranking; optionally allocate the first slots by type."""
    if mode == 'area':
        return heapq.nsmallest(limit, actions)
    if mode != 'type':
        raise ValueError('unknown candidate_mode')
    best_by_type = {}

    def track():
        for action in actions:
            item = data.items[action[1]]
            key = (item.width, item.height, item.rotations)
            previous = best_by_type.get(key)
            if previous is None or action < previous:
                best_by_type[key] = action
            yield action

    # One pass obtains both the per-type representatives and the old top K.
    # The latter fills unused slots when fewer than K types can be placed.
    top = heapq.nsmallest(limit, track())
    chosen = heapq.nsmallest(limit, best_by_type.values())
    selected = set(chosen)
    for action in top:
        if len(chosen) >= limit:
            break
        if action not in selected:
            chosen.append(action)
            selected.add(action)
    return sorted(chosen)


def _advance(state, action):
    _, idx, x, y, w, h, angle = action
    return _State(_free_after(state.free, (x,y,w,h)),
                  state.placed + ((idx,x,y,w,h,angle),), state.used | {idx}, state.area+w*h)


def _state_key(state):
    return tuple(sorted(state.placed))



def _queue_key(state, order):
    if order == 'area':
        return (-state.area, _state_key(state))
    if order == 'largest_free':
        largest = max((w*h for _, _, w, h in state.free), default=0)
        return (-state.area, -largest, _state_key(state))
    raise ValueError('unknown state_order')


def _candidate_children(data, state, actions, limit, mode, order, stage, budget, stats, selected=None):
    """Delay within-type pose truncation without changing type quotas."""
    budget.require_open('search')
    if selected is None:
        if stage == 'post':
            actions = list(actions)
        selected = _select_actions(data, iter(actions), limit, mode)
    if stage == 'pre':
        # Preserve the old lazy evaluation: a complete solution can return
        # before constructing the other selected children.
        for action in selected:
            budget.require_open('search')
            child = _advance(state, action)
            stats['child_geometry_evaluations'] += 1
            yield action, child
        return

    def type_key(action):
        item = data.items[action[1]]
        return item.width, item.height, item.rotations

    quotas = {}
    for action in selected:
        key = type_key(action)
        quotas[key] = quotas.get(key, 0) + 1
    groups = {key: [] for key in quotas}
    for action in actions:
        budget.require_open('search')
        key = type_key(action)
        if key not in groups:
            continue
        child = _advance(state, action)
        stats['child_geometry_evaluations'] += 1
        groups[key].append((action, child))
    chosen = []
    for key, quota in quotas.items():
        chosen.extend(heapq.nsmallest(quota, groups[key],
                      key=lambda pair: (_queue_key(pair[1], order), pair[0])))
    yield from sorted(chosen, key=lambda pair: pair[0])


def _greedy_order(data, order, budget):
    remaining = list(order)
    boards = []
    while remaining:
        budget.require_open('search')
        state = _root(data)
        left = []
        for idx in remaining:
            budget.require_open('search')
            action = min(_item_actions(data, state, idx, budget), default=None)
            if action is None: left.append(idx)
            else: state = _advance(state, action)
        if not state.placed: raise RuntimeError('constructive packing made no progress')
        boards.append(state)
        remaining = left
    return boards


def _beam_board(data, remaining, budget, stats, beam_width, branch_limit, node_limit, candidate_mode, state_order, candidate_stage):
    frontier = [_root(data)]
    best = frontier[0]
    expanded = 0
    capacity = (data.width-2*data.trim) * (data.height-2*data.trim)
    while frontier and expanded < node_limit:
        children = {}
        for state in frontier:
            budget.require_open('search')
            if expanded >= node_limit: break
            expanded += 1
            stats['beam_nodes'] += 1
            # Geometrically identical copies use a canonical next identity.
            # Nothing is cached across requests or across remaining demands.
            def actions():
                types = set()
                for idx in remaining:
                    budget.require_open('search')
                    if idx in state.used: continue
                    item = data.items[idx]
                    key = (item.width, item.height, item.rotations)
                    if key in types: continue
                    types.add(key)
                    yield from _item_actions(data, state, idx, budget)
            source = list(actions()) if candidate_stage == 'post' else actions()
            selected = _select_actions(data, iter(source), branch_limit, candidate_mode)
            if not state.placed:
                selected_types = {(data.items[a[1]].width, data.items[a[1]].height,
                                   data.items[a[1]].rotations) for a in selected}
                stats['beam_root_coverage'].append(dict(
                    board=stats['beam_boards_completed']+1,
                    selected_actions=len(selected), selected_types=len(selected_types)))
            for action, child in _candidate_children(data, state, source, branch_limit,
                    candidate_mode, state_order, candidate_stage, budget, stats, selected=selected):
                key = _state_key(child)
                children[key] = child
                if (-child.area, key) < (-best.area, _state_key(best)):
                    best = child
                if child.area == capacity or len(child.used) == len(remaining):
                    return child
        frontier = sorted(children.values(), key=lambda s: _queue_key(s, state_order))[:beam_width]
    return best


def _beam_order(data, budget, stats, max_boards, beam_width, branch_limit, node_limit, candidate_mode, state_order, candidate_stage):
    remaining = tuple(range(len(data.items)))
    boards = []
    while remaining:
        budget.require_open('search')
        if len(boards) >= max_boards:
            stats['beam_pruned'] = True
            return None
        state = _beam_board(data, remaining, budget, stats, beam_width, branch_limit, node_limit, candidate_mode, state_order, candidate_stage)
        if not state.placed: raise RuntimeError('beam packing made no progress')
        boards.append(state)
        remaining = tuple(i for i in remaining if i not in state.used)
        stats['beam_boards_completed'] = len(boards)
        stats['beam_items_packed'] = len(data.items)-len(remaining)
    return boards


def _result(data, boards, meta):
    placements = []
    for bid, state in enumerate(boards, 1):
        for idx, x, y, w, h, angle in state.placed:
            item = data.items[idx]
            placements.append(Placement(bid, item.part_id, item.source_part_id,
                (2*x+data.tool)/200, (2*y+data.tool)/200,
                (w-data.tool)/100, (h-data.tool)/100, angle == 90))
    return ConstructiveResult(len(boards), tuple(placements), dict(meta))


def solve(data, budget, *, beam_width=8, branch_limit=8, node_limit=256, candidate_mode='area',
          state_order='area', candidate_stage='pre'):
    """Return only a complete, source-valid layout; keep it on search timeout."""
    budget.require_open('search')
    _validate(data)
    if candidate_mode not in ('area', 'type'):
        raise ValueError('unknown candidate_mode')
    if state_order not in ('area', 'largest_free'):
        raise ValueError('unknown state_order')
    if candidate_stage not in ('pre', 'post'):
        raise ValueError('unknown candidate_stage')
    if candidate_stage == 'post' and candidate_mode != 'type':
        raise ValueError('post candidate_stage requires type candidate_mode')
    if any(type(v) is not int or v <= 0 for v in (beam_width, branch_limit, node_limit)):
        raise ValueError('search limits must be positive integers')
    indices = range(len(data.items))
    keys = [lambda p: min(p.width,p.height), lambda p: p.width*p.height,
            lambda p: max(p.width,p.height)]
    orders = []
    for key in keys:
        order = tuple(sorted(indices, key=lambda i: (-key(data.items[i]),
                            -data.items[i].width*data.items[i].height, i)))
        if order not in orders: orders.append(order)
    meta = dict(initial_boards=None, initial_completed=0, beam_nodes=0,
                beam_complete=False, beam_interrupted=False, beam_pruned=False,
                beam_attempted=False, beam_boards_completed=0, beam_items_packed=0,
                initial_interrupted=False, beam_width=beam_width, branch_limit=branch_limit,
                node_limit=node_limit, events=[], candidate_mode=candidate_mode,
                beam_root_coverage=[], beam_candidate_boards=None, best_source='initial',
                state_order=state_order, candidate_stage=candidate_stage, child_geometry_evaluations=0)
    best = None
    for order in orders:
        try: candidate = _greedy_order(data, order, budget)
        except BudgetExpired:
            if best is None: raise
            meta['initial_interrupted'] = True
            break
        meta['initial_completed'] += 1
        if best is None or len(candidate) < len(best):
            best = candidate
            meta['events'].append(dict(phase='initial',boards=len(best),elapsed_s=budget.elapsed_s()))
    meta['initial_boards'] = len(best)
    initial_geometry = tuple(_state_key(board) for board in best)
    meta['initial_layout_sha256'] = hashlib.sha256(repr(initial_geometry).encode('ascii')).hexdigest()
    area = sum((p.width+data.tool)*(p.height+data.tool) for p in data.items)
    capacity = (data.width-2*data.trim)*(data.height-2*data.trim)
    meta['area_lower_bound'] = (area+capacity-1)//capacity
    if len(best) > meta['area_lower_bound'] and not budget.expired(phase='search'):
        meta['beam_attempted'] = True
        try:
            candidate = _beam_order(data,budget,meta,len(best),beam_width,branch_limit,node_limit,candidate_mode,state_order,candidate_stage)
            meta['beam_complete'] = candidate is not None
            meta['beam_candidate_boards'] = len(candidate) if candidate is not None else None
            if candidate is not None and len(candidate) < len(best):
                best = candidate
                meta['best_source'] = 'beam'
                meta['events'].append(dict(phase='beam',boards=len(best),elapsed_s=budget.elapsed_s()))
        except BudgetExpired: meta['beam_interrupted'] = True
    budget.require_open('result_validation')
    result = _result(data,best,meta)
    verify(data,result)
    budget.require_open('result_validated')
    return result


def verify(data, result):
    """Rebuild envelope geometry from source nominal dimensions and identity."""
    _validate(data)
    source = {p.part_id:p for p in data.items}
    observed = [p.part_id for p in result.placements]
    if not result.full or not result.feasible or len(observed) != len(source) or set(observed) != set(source):
        raise ValueError('incomplete or duplicate identity inventory')
    boxes = {}
    for placed in result.placements:
        item = source[placed.part_id]
        angle = 90 if placed.rotated else 0
        if type(placed.rotated) is not bool or angle not in item.rotations or (angle==90 and not data.allow_rotation):
            raise ValueError('forbidden rotation')
        if placed.source_part_id != item.source_part_id: raise ValueError('source identity mismatch')
        w,h = (item.height,item.width) if angle else (item.width,item.height)
        if (_ticks(placed.nominal_width_mm),_ticks(placed.nominal_height_mm)) != (w,h):
            raise ValueError('source dimension mismatch')
        x2,y2 = _ticks(placed.x_mm,200)-data.tool,_ticks(placed.y_mm,200)-data.tool
        if x2 % 2 or y2 % 2: raise ValueError('non-integral envelope coordinates')
        x,y,w,h = x2//2,y2//2,w+data.tool,h+data.tool
        if min(x,y)<data.trim or x+w>data.width-data.trim or y+h>data.height-data.trim:
            raise ValueError('boundary violation')
        if type(placed.panel_id) is not int or placed.panel_id<1: raise ValueError('invalid panel')
        board = boxes.setdefault(placed.panel_id,[])
        if any(x+w>a and a+c>x and y+h>b and b+d>y for a,b,c,d in board):
            raise ValueError('overlapping envelopes')
        board.append((x,y,w,h))
    if type(result.boards) is not int or set(boxes) != set(range(1,result.boards+1)):
        raise ValueError('panel count mismatch')


def main():
    import argparse
    import sys
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--seconds',type=float,default=60)
    parser.add_argument('--candidate-mode',choices=('area','type'),default='area')
    parser.add_argument('--state-order',choices=('area','largest_free'),default='area')
    parser.add_argument('--candidate-stage',choices=('pre','post'),default='pre')
    args=parser.parse_args()
    try:
        budget=TotalBudget(args.seconds,min(6,args.seconds*0.1))
        if args.output.exists(): raise ValueError('output already exists')
        data=parse_request(json.loads(args.request.read_text()))
        result=solve(data,budget,candidate_mode=args.candidate_mode,
                     state_order=args.state_order,candidate_stage=args.candidate_stage)
        payload=asdict(result)
        net=sum(p.width*p.height for p in data.items)
        payload['net_utilization_percent']=100*net/(result.boards*data.width*data.height)
        payload['elapsed_seconds']=budget.elapsed_s()
        text=json.dumps(payload,ensure_ascii=False,indent=2)+'\n'
        budget.require_open('output_serialization')
        with args.output.open('x') as output: output.write(text)
        budget.require_open('output_written')
        print(json.dumps(dict(boards=result.boards,full=result.full,elapsed_seconds=budget.elapsed_s())))
        return 0
    except (ValueError,RuntimeError,OSError) as error:
        print(str(error),file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
