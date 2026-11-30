"""Construct a controlled four-piece suffix intervention on a saved full order."""


def completion(base, local_order, *, adjacent, use_local_order):
    base = tuple(base)
    target = set(local_order)
    if len(target) != 4 or len(local_order) != 4:
        raise ValueError("expected four distinct target pieces")
    if len(set(base)) != len(base) or not target.issubset(base):
        raise ValueError("invalid base inventory")
    if target.intersection(base[:2]):
        raise ValueError("target intersects frozen first two positions")
    original = tuple(uid for uid in base if uid in target)
    group = tuple(local_order) if use_local_order else original
    if adjacent:
        start = base.index(original[0])
        return base[:start] + group + tuple(uid for uid in base[start:] if uid not in target)
    replacements = iter(group)
    return tuple(next(replacements) if uid in target else uid for uid in base)
