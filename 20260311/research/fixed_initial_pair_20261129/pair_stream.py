"""Standard ordered-pair fronting with one frozen selected-initial anchor."""


def fixed_initial_pairs(solver,arm,h,pair_source):
    if arm!='PAIR':
        raise ValueError('pair control requires PAIR orchestration')
    anchor=tuple(solver.global_best_sequence)
    if len(anchor)!=len(h) or len(set(anchor))!=len(anchor) or set(anchor)!=set(h):
        raise ValueError('selected anchor must preserve complete UID inventory')
    for u,v in pair_source:
        if u==v or u not in anchor or v not in anchor:
            raise ValueError('pair must contain two distinct valid UIDs')
        yield {'prefix':[u,v]},(u,v)+tuple(x for x in anchor if x not in (u,v))
