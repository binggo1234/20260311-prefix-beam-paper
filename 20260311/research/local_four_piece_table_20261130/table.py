"""Post-hoc family labels on a complete four-item deterministic replay table."""
from itertools import permutations


def classify(initial,values):
    ids=(1,2,3,4)
    if len(initial)!=2 or len(values)!=24 or any(tuple(sorted(s))!=ids for s in values):
        raise ValueError('two initial calls and all24 distinct permutations required')
    if any(type(v) is not int or v<1 for v in values.values()):raise ValueError('complete positive board counts required')
    if any(tuple(r['sequence']) not in values or values[tuple(r['sequence'])]!=r['panels'] for r in initial):
        raise ValueError('initial receipts must agree with full table')
    selected=max(initial,key=lambda r:r['score']);anchor=tuple(selected['sequence'])
    k1={(u,)+tuple(x for x in anchor if x!=u) for u in ids}
    k2={(u,v)+tuple(x for x in anchor if x not in (u,v)) for u,v in permutations(ids,2)}
    assert len(k1)==4 and len(k2)==12 and k1<=k2
    a,b,c=min(values[s] for s in k1),min(values[s] for s in k2),min(values.values())
    initial_best=min(r['panels'] for r in initial)
    if initial_best==1:interpretation='initial_already_one_board'
    elif a==1:interpretation='one_item_family_reaches_one_board'
    elif b==1:interpretation='two_item_family_only_gain_on_this_subset'
    elif c==1:interpretation='fixed_K2_coverage_gap_on_this_subset'
    else:interpretation='decoder_order_exhausted_gap_on_this_subset'
    return {'anchor':list(anchor),'initial_boards':[r['panels'] for r in initial],'initial_best':initial_best,
            'distinct_initial_sequences':len({tuple(r['sequence']) for r in initial}),
            'expected_complete_starts':26-len({tuple(r['sequence']) for r in initial}),
            'K1_sequences':4,'K2_sequences':12,'ALL24_sequences':24,'K1_min':a,'K2_min':b,'ALL24_min':c,
            'initial_plus_K1_min':min(initial_best,a),'initial_plus_K2_min':min(initial_best,b),
            'K1_one_board_sequences':sum(values[s]==1 for s in k1),
            'K2_one_board_sequences':sum(values[s]==1 for s in k2),
            'ALL24_one_board_sequences':sum(v==1 for v in values.values()),'interpretation':interpretation}
