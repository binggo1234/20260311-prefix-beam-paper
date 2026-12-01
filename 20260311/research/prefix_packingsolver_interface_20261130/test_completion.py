"""Saved-certificate checks requiring no optional external solver."""
import pytest
from completion import audit, build, validate


HEADER = 'TYPE,ID,COPIES,BIN,X,Y,LX,LY,GROUP_ID\n'


def fixed(uid, board, width=60):
    return dict(uid=uid, board=board, x=0, y=0, w=width, h=60)


def test_two_existing_boards_are_counted_when_only_new_board_is_returned():
    spec = build({1: (100, 60), 2: (100, 60), 3: (10, 10)},
                 [fixed(1, 1, 100), fixed(2, 2, 100)], 100, 60)
    certificate = HEADER+'BIN,2,1,0,0,0,100,60,\nITEM,0,1,0,0,0,10,10,0\n'
    assert audit(spec, certificate)['boards'] == 3


def test_same_shape_copies_keep_distinct_uids_and_allow_rotation():
    spec = build({3: (40, 60), 7: (40, 60)}, [], 100, 60)
    certificate = HEADER+'BIN,0,2,0,0,0,100,60,\nITEM,0,1,0,0,0,60,40,0\n'
    result = audit(spec, certificate)
    assert result['boards'] == 2
    assert {p['uid'] for p in result['placements']} == {3, 7}


@pytest.mark.parametrize('certificate', [
    HEADER+'BIN,0,1,0,0,0,100,60,\n',
    HEADER+'BIN,0,1,0,0,0,100,60,\nITEM,0,1,0,50,0,40,60,0\n',
    HEADER+'BIN,0,2,0,0,0,100,60,\nITEM,0,1,0,60,0,40,60,0\n',
])
def test_missing_overlap_and_duplicate_frozen_board_are_rejected(certificate):
    spec = build({1: (60, 60), 2: (40, 60)}, [fixed(1, 1)], 100, 60)
    with pytest.raises(ValueError):
        audit(spec, certificate)


def test_duplicate_prefix_identity_is_rejected():
    with pytest.raises(ValueError):
        build({1: (60, 60)}, [fixed(1, 1), fixed(1, 2)], 100, 60)


@pytest.mark.parametrize('placement', [
    dict(uid=1, board=1, x=-1, y=0, w=60, h=60),
    dict(uid=1, board=1, x=0, y=0, w=59, h=60),
    dict(uid=1, board=1, x=0.0, y=0, w=60, h=60),
])
def test_exact_integer_envelope_contract(placement):
    with pytest.raises(ValueError):
        validate({1: (60, 60)}, [placement], 100, 60)


def test_upstream_repeated_board_item_copies_are_expanded_once():
    spec = build({3: (40, 60), 7: (40, 60)}, [], 100, 60)
    cert = HEADER+'BIN,0,2,0,0,0,100,60,\nITEM,0,2,0,0,0,40,60,0\n'
    result = audit(spec, cert)
    assert result['boards'] == 2
    assert len(result['placements']) == 2
    assert {p['uid'] for p in result['placements']} == {3, 7}


def test_inconsistent_item_and_board_copies_are_rejected():
    spec = build({3: (40, 60), 7: (40, 60)}, [], 100, 60)
    cert = HEADER+'BIN,0,2,0,0,0,100,60,\nITEM,0,3,0,0,0,40,60,0\n'
    with pytest.raises(ValueError):
        audit(spec, cert)
