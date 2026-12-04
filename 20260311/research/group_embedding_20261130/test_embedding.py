from embedding import completion
import pytest


@pytest.mark.parametrize("adjacent,local,expected", [
    (False, False, "abcdefghi"),
    (False, True, "abidegchf"),
    (True, False, "abcfgideh"),
    (True, True, "abigcfdeh"),
])
def test_layout_of_suffix(adjacent, local, expected):
    # Non-targets d,e,h retain their relative order in every cell.
    order = "igcf"
    assert "".join(completion("abcdefghi", order, adjacent=adjacent, use_local_order=local)) == expected


@pytest.mark.parametrize("base,group", [
    ("abcdef", "acdf"), ("abcdef", "ccdf"), ("abcdef", "cdez"), ("abcdeff", "cdef"),
])
def test_invalid_inventory_or_locked_prefix(base, group):
    with pytest.raises(ValueError):
        completion(base, group, adjacent=True, use_local_order=True)
