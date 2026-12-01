"""Build and audit a residual packing problem with immutable prefix occupancy."""
from collections import Counter, defaultdict
import csv
import io


def validate(shapes, placements, width, height):
    expected = set(shapes)
    seen = set()
    boards = defaultdict(list)
    for p in placements:
        uid, board, x, y, w, h = (p[k] for k in ('uid', 'board', 'x', 'y', 'w', 'h'))
        if any(type(v) is not int for v in (uid, board, x, y, w, h)):
            raise ValueError('integer geometry and identities required')
        if uid not in expected or uid in seen or board < 1:
            raise ValueError('foreign, repeated or invalid identity')
        a, b = shapes[uid]
        if (w, h) not in ((a, b), (b, a)) or min(x, y) < 0 or x+w > width or y+h > height:
            raise ValueError('dimensions or boundary differ')
        for other in boards[board]:
            if min(x+w, other['x']+other['w']) > max(x, other['x']) and min(y+h, other['y']+other['h']) > max(y, other['y']):
                raise ValueError('overlapping envelopes')
        seen.add(uid)
        boards[board].append(p)
    if seen != expected:
        raise ValueError('missing identity')
    return len(boards)


def build(shapes, prefix, width, height):
    if not shapes or any(type(v) is not int or v <= 0 for v in (width, height)):
        raise ValueError('positive board and nonempty inventory required')
    if any(type(u) is not int or u <= 0 or len(wh) != 2 or any(type(v) is not int or v <= 0 for v in wh) for u, wh in shapes.items()):
        raise ValueError('positive integer shapes required')
    frozen = {p['uid']: shapes[p['uid']] for p in prefix}
    k = validate(frozen, prefix, width, height) if prefix else 0
    if {p['board'] for p in prefix} != set(range(1, k+1)):
        raise ValueError('prefix board ids must be contiguous')
    bin_types = []
    for board in range(1, k+1):
        defects = [{name: p[name] for name in ('x', 'y', 'w', 'h')} for p in prefix if p['board'] == board]
        bin_types.append(dict(x=width, y=height, copies=1, cost=1, defects=defects))
    remaining = {u: wh for u, wh in shapes.items() if u not in frozen}
    bin_types.append(dict(x=width, y=height, copies=max(1, len(remaining)), cost=k+1, defects=[]))
    groups = {}
    for uid, wh in sorted(remaining.items()):
        groups.setdefault(tuple(wh), []).append(uid)
    return dict(shapes=shapes, prefix=prefix, width=width, height=height, frozen_boards=k,
                bin_types=bin_types, item_types=[dict(x=w, y=h, copies=len(ids), oriented=False) for (w, h), ids in groups.items()],
                uids_by_type=list(groups.values()))


def make_instance(spec, psr):
    builder = psr.InstanceBuilder()
    builder.set_objective(psr.Objective.VariableSizedBinPacking)
    for b in spec['bin_types']:
        bid = builder.add_bin_type(b['x'], b['y'], copies=b['copies'], cost=b['cost'])
        for d in b['defects']:
            builder.add_defect(bid, d['x'], d['y'], d['w'], d['h'])
    for item in spec['item_types']:
        builder.add_item_type(**item)
    return builder.build()


def audit(spec, certificate):
    rows = list(csv.DictReader(io.StringIO(certificate)))
    patterns = {}
    items = defaultdict(list)
    for row in rows:
        kind = row['TYPE']
        bid = int(row['BIN'])
        if kind == 'BIN':
            tid, copies = int(row['ID']), int(row['COPIES'])
            if bid in patterns or not 0 <= tid < len(spec['bin_types']):
                raise ValueError('invalid bin pattern')
            if (int(row['LX']), int(row['LY']), int(row['X']), int(row['Y'])) != (spec['width'], spec['height'], 0, 0):
                raise ValueError('wrong board geometry')
            if copies < 1:
                raise ValueError('invalid copies')
            patterns[bid] = (tid, copies)
        elif kind == 'ITEM':
            if int(row['COPIES']) < 1:
                raise ValueError('invalid item copies')
            items[bid].append(row)
        elif kind != 'DEFECT':
            raise ValueError('unknown certificate record')
    if not set(items).issubset(patterns):
        raise ValueError('item without bin')
    usage = Counter()
    pools = [list(reversed(ids)) for ids in spec['uids_by_type']]
    placements = [dict(p) for p in spec['prefix']]
    board_count = spec['frozen_boards']
    for bid, (tid, copies) in patterns.items():
        usage[tid] += copies
        if usage[tid] > spec['bin_types'][tid]['copies']:
            raise ValueError('bin copies exceeded')
        if any(int(row['COPIES']) not in (1, copies) for row in items[bid]):
            raise ValueError('item copies differ from board pattern')
        for _ in range(copies):
            if tid < spec['frozen_boards']:
                board = tid+1
            else:
                board_count += 1
                board = board_count
            for row in items[bid]:
                item = int(row['ID'])
                if not 0 <= item < len(pools) or not pools[item]:
                    raise ValueError('extra or foreign source copy')
                uid = pools[item].pop()
                placements.append(dict(uid=uid, board=board, **{n: int(row[c]) for n, c in [('x', 'X'), ('y', 'Y'), ('w', 'LX'), ('h', 'LY')]}))
    if any(pools):
        raise ValueError('missing residual copies')
    # JSON transports integer dictionary keys as strings.
    shapes = {int(u): tuple(wh) for u, wh in spec['shapes'].items()}
    actual = validate(shapes, placements, spec['width'], spec['height'])
    if actual != board_count:
        raise ValueError('empty additional board')
    return dict(boards=board_count, placements=placements)
