"""Independent single-board contour-guided search with resumable geometric state.

Returns a legal subset on ONE board, never an entire-order completion claim.
Automatic prefix selection is intentionally absent. Geometry uses integer
0.01mm tool envelopes relative to the usable board's lower-left corner.
"""
from dataclasses import dataclass
import hashlib
import heapq
import json
import math

from .budget import BudgetExpired
from .independent_constructor import _validate


@dataclass(frozen=True)
class BoardPlacement:
    part_id: str
    x: int
    y: int
    angle: int = 0


@dataclass(frozen=True)
class BoardState:
    data_key: str
    request_scope: str
    direction: str
    placed: tuple
    remaining: tuple
    contour: tuple
    area: int
    profit: float
    guide_area: int


@dataclass(frozen=True)
class BoardCompletion:
    state: BoardState
    meta: dict

    @property
    def all_items_placed(self):
        return not self.state.remaining


def _open(budget):
    if budget is not None:
        budget.require_open('search')


def _problem(data, request_scope, budget):
    if not isinstance(request_scope,str) or not request_scope.strip():
        raise ValueError('nonempty request_scope required for state identity')
    _open(budget)
    _validate(data)
    sizes = {}
    profits = {}
    for item in data.items:
        _open(budget)
        for angle in item.rotations:
            if angle == 90 and not data.allow_rotation:
                continue
            w, h = (item.height, item.width) if angle == 90 else (item.width, item.height)
            sizes[item.part_id, angle] = (w+data.tool, h+data.tool)
        try:
            profit = ((item.width+data.tool)*(item.height+data.tool))**1.1
        except OverflowError as error:
            raise ValueError('nonfinite item profit') from error
        if not math.isfinite(profit):
            raise ValueError('nonfinite item profit')
        profits[item.part_id] = profit
    binding = (request_scope, data.width, data.height, data.trim, data.tool, data.allow_rotation,
               tuple((i.part_id, i.source_part_id, i.width, i.height, i.rotations) for i in data.items))
    key = hashlib.sha256(json.dumps(binding,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    _open(budget)
    return dict(data=data, key=key, request_scope=request_scope, sizes=sizes, profits=profits,
                items={i.part_id:i for i in data.items},
                ids=tuple(i.part_id for i in data.items),
                width=data.width-2*data.trim, height=data.height-2*data.trim)


def _boxes(problem, placed, direction='X'):
    for piece in placed:
        w, h = problem['sizes'][piece.part_id, piece.angle]
        if direction == 'X':
            yield piece.x, piece.y, w, h
        else:
            yield piece.y, piece.x, h, w


def _overlaps(a, b):
    x,y,w,h = a
    u,v,s,t = b
    return x < u+s and u < x+w and y < v+t and v < y+h


def _derived(problem, placed, direction, budget=None):
    boxes = tuple(_boxes(problem, placed, direction))
    height = problem['height'] if direction == 'X' else problem['width']
    cuts = sorted({0,height} | {value for _,y,_,h in boxes for value in (y,y+h)})
    segments = []
    for a,b in zip(cuts,cuts[1:]):
        _open(budget)
        right = max((x+w for x,y,w,h in boxes if y <= a and b <= y+h),default=0)
        if segments and segments[-1][2] == right:
            segments[-1] = (segments[-1][0],b,right)
        else:
            segments.append((a,b,right))
    floor = max((x for x,_,_,_ in boxes),default=0)
    guide_area = sum(max(floor,right)*(b-a) for a,b,right in segments)
    used = {p.part_id for p in placed}
    area = sum(w*h for _,_,w,h in boxes)
    profit = math.fsum(problem['profits'][p.part_id] for p in placed)
    return BoardState(problem['key'],problem['request_scope'],direction,placed,
        tuple(i for i in problem['ids'] if i not in used),tuple(segments),area,profit,guide_area)



class _SearchNode:
    """Internal geometry with remaining IDs materialized only on expansion/export."""
    __slots__ = ('data_key','request_scope','direction','placed','contour','area',
                 'profit','guide_area','_base_remaining','_removed','_remaining')

    def __init__(self,parent,piece,contour,area,profit,guide_area):
        self.data_key = parent.data_key
        self.request_scope = parent.request_scope
        self.direction = parent.direction
        self.placed = parent.placed+(piece,)
        self.contour = contour
        self.area = area
        self.profit = profit
        self.guide_area = guide_area
        self._base_remaining = parent.remaining
        self._removed = piece.part_id
        self._remaining = None

    @property
    def remaining(self):
        if self._remaining is None:
            self._remaining = tuple(uid for uid in self._base_remaining if uid != self._removed)
        return self._remaining


def _as_state(node):
    if isinstance(node,BoardState):
        return node
    return BoardState(node.data_key,node.request_scope,node.direction,node.placed,
                      node.remaining,node.contour,node.area,node.profit,node.guide_area)


def _advance(problem,parent,piece,budget=None,*,floor=None,profit_terms=None):
    _open(budget)
    w,h = problem['sizes'][piece.part_id,piece.angle]
    x,y = piece.x,piece.y
    if parent.direction == 'Y':
        x,y,w,h = y,x,h,w
    end = y+h
    segments = []
    for a,b,right in parent.contour:
        _open(budget)
        cuts = [a]
        if a < y < b:cuts.append(y)
        if a < end < b:cuts.append(end)
        cuts.append(b)
        for start,stop in zip(cuts,cuts[1:]):
            edge = max(right,x+w) if start < end and y < stop else right
            if segments and segments[-1][2] == edge:
                segments[-1] = (segments[-1][0],stop,edge)
            else:
                segments.append((start,stop,edge))
    if floor is None:
        floor = max((p.x if parent.direction=='X' else p.y for p in parent.placed),default=0)
    floor = max(floor,x)
    guide_area = sum(max(floor,right)*(b-a) for a,b,right in segments)
    if profit_terms is None:
        profit_terms = tuple(problem['profits'][p.part_id] for p in parent.placed)
    profit = math.fsum(profit_terms+(problem['profits'][piece.part_id],))
    return _SearchNode(parent,piece,tuple(segments),parent.area+w*h,profit,guide_area)


def _make_state(problem, placements, direction, budget):
    if direction not in ('X','Y'):
        raise ValueError('unknown direction')
    placed = tuple(placements)
    seen = set()
    boxes = []
    for piece in placed:
        _open(budget)
        if (not isinstance(piece,BoardPlacement) or not isinstance(piece.part_id,str)
                or any(type(v) is not int for v in (piece.x,piece.y,piece.angle))
                or (piece.part_id,piece.angle) not in problem['sizes'] or piece.part_id in seen):
            raise ValueError('invalid seed placement identity or rotation')
        w,h = problem['sizes'][piece.part_id,piece.angle]
        box = (piece.x,piece.y,w,h)
        if (piece.x < 0 or piece.y < 0 or piece.x+w > problem['width']
                or piece.y+h > problem['height']):
            raise ValueError('seed placement outside usable board')
        for other in boxes:
            _open(budget)
            if _overlaps(box,other):
                raise ValueError('overlapping seed tool envelopes')
        seen.add(piece.part_id)
        boxes.append(box)
    return _derived(problem,placed,direction,budget)


def make_state(data, placements=(), *, request_scope=None, direction='X', budget=None):
    """Bind and validate an arbitrary fixed single-board layout; no selection policy."""
    return _make_state(_problem(data,request_scope,budget),placements,direction,budget)


def guide_value(state):
    if not state.placed:
        return math.inf
    return state.guide_area/state.profit/state.area*len(state.placed)


def _identity(state):
    return tuple(sorted((p.part_id,p.x,p.y,p.angle) for p in state.placed))


def _queue_key(state):
    return guide_value(state), _identity(state)


def _best_key(state):
    return -state.profit, -state.area, _identity(state)


def _actions(problem, state, budget):
    """Stable edge intersections, with actual geometry retaining hidden gaps."""
    boxes = tuple(_boxes(problem,state.placed,state.direction))
    width,height = ((problem['width'],problem['height']) if state.direction=='X'
                    else (problem['height'],problem['width']))
    items = problem['items']
    types = set()
    for uid in state.remaining:
        _open(budget)
        item = items[uid]
        kind = (item.width,item.height,item.rotations)
        if kind in types:
            continue
        types.add(kind)
        seen = set()
        for angle in item.rotations:
            if (uid,angle) not in problem['sizes']:
                continue
            w,h = problem['sizes'][uid,angle]
            if state.direction == 'Y':
                w,h = h,w
            if w > width or h > height:
                continue
            # Nonzero wall coordinates need a placed edge to supply support.
            xs = sorted({0} | {x+s for x,_,s,_ in boxes if x+s <= width-w})
            ys = sorted({0} | {y+t for _,y,_,t in boxes if y+t <= height-h})
            for y in ys:
                for x in xs:
                    _open(budget)
                    left = x==0 or any(a+c==x and y < b+d and b < y+h for a,b,c,d in boxes)
                    below = y==0 or any(b+d==y and x < a+c and a < x+w for a,b,c,d in boxes)
                    if not left or not below or any(_overlaps((x,y,w,h),box) for box in boxes):
                        continue
                    px,py = (x,y) if state.direction=='X' else (y,x)
                    piece = BoardPlacement(uid,px,py,angle)
                    if piece not in seen:
                        seen.add(piece)
                        yield piece


def complete_board(data, budget, *, request_scope=None, state=None, direction=None, queue_sizes=(1,128)):
    """Continue one board using the supplied deadline, preserving every seed piece.

    Manual states reserve the future prefix interface. No prefix is generated,
    selected, or evaluated automatically. A returned subset is not a full order.
    """
    if budget is None or not callable(getattr(budget,'require_open',None)):
        raise ValueError('a shared budget is required')
    problem = _problem(data,request_scope,budget)
    direction = direction if direction is not None else (state.direction if isinstance(state,BoardState) else 'X')
    if state is None:
        seed = _make_state(problem,(),direction,budget)
    else:
        if not isinstance(state,BoardState) or state.direction != direction or state.data_key != problem['key'] or state.request_scope != request_scope:
            raise ValueError('state is not bound to this request and direction')
        seed = _make_state(problem,state.placed,direction,budget)
        if state != seed:
            raise ValueError('state derived fields do not match its source geometry')
    queues = tuple(queue_sizes)
    if not queues or any(type(q) is not int or q <= 0 for q in queues):
        raise ValueError('positive queue sizes required')
    best = seed
    meta = dict(automatic_prefix_selection=False,seed_placements=len(seed.placed),
                nodes_expanded=0,children_evaluated=0,passes_completed=[],interrupted=False,
                direction=direction,queue_sizes=queues)
    try:
        for size in queues:
            frontier = [seed] if seed.remaining else []
            while frontier:
                children = {}
                for parent in frontier:
                    _open(budget)
                    meta['nodes_expanded'] += 1
                    floor = max((p.x if direction=='X' else p.y for p in parent.placed),default=0)
                    terms = tuple(problem['profits'][p.part_id] for p in parent.placed)
                    for piece in _actions(problem,parent,budget):
                        child = _advance(problem,parent,piece,budget,floor=floor,profit_terms=terms)
                        meta['children_evaluated'] += 1
                        if _best_key(child) < _best_key(best):
                            best = child
                        if len(child.placed) == len(problem['ids']):
                            meta['passes_completed'].append(size)
                            return BoardCompletion(_as_state(best),meta)
                        children[_identity(child)] = child
                        if len(children) > 2*size:
                            keep = heapq.nsmallest(size,children.values(),key=_queue_key)
                            children = {_identity(s):s for s in keep}
                frontier = heapq.nsmallest(size,children.values(),key=_queue_key)
            meta['passes_completed'].append(size)
    except BudgetExpired:
        meta['interrupted'] = True
    return BoardCompletion(_as_state(best),meta)


def finish_board(data,budget,*,request_scope=None,state=None,direction=None):
    """Extend a fixed selected state by the existing q1 guide until closed.

    Closure is explicit: interruption returns a legal prefix with closed=False.
    The search API's best visited subset is not itself a closure certificate.
    """
    if budget is None or not callable(getattr(budget,'require_open',None)):
        raise ValueError('a shared budget is required')
    problem=_problem(data,request_scope,budget)
    direction=direction if direction is not None else (state.direction if isinstance(state,BoardState) else 'X')
    if state is None:
        seed=_make_state(problem,(),direction,budget)
    else:
        if not isinstance(state,BoardState) or state.direction!=direction or state.data_key!=problem['key'] or state.request_scope!=request_scope:
            raise ValueError('state is not bound to this request and direction')
        seed=_make_state(problem,state.placed,direction,budget)
        if seed!=state:raise ValueError('state derived fields do not match its source geometry')
    current=seed
    meta=dict(automatic_prefix_selection=False,seed_placements=len(seed.placed),
        nodes_expanded=0,children_evaluated=0,closed=False,interrupted=False,
        direction=direction,completion_policy='existing q1 guide with fixed seed')
    try:
        while current.remaining:
            _open(budget)
            meta['nodes_expanded']+=1
            floor=max((p.x if direction=='X' else p.y for p in current.placed),default=0)
            terms=tuple(problem['profits'][p.part_id] for p in current.placed)
            chosen=None
            for piece in _actions(problem,current,budget):
                child=_advance(problem,current,piece,budget,floor=floor,profit_terms=terms)
                meta['children_evaluated']+=1
                if chosen is None or _queue_key(child)<_queue_key(chosen):chosen=child
            if chosen is None:
                meta['closed']=True
                break
            current=chosen
        else:
            meta['closed']=True
    except BudgetExpired:
        meta['interrupted']=True
    meta['appended_items']=len(current.placed)-len(seed.placed)
    return BoardCompletion(_as_state(current),meta)
