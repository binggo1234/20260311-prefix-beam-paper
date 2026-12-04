import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def implementation():
    path=Path(__file__).with_name('pair_stream.py')
    assert path.exists(), 'frozen-initial pair stream is missing'
    spec=importlib.util.spec_from_file_location('factory_pair_stream',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.fixed_initial_pairs


def test_pair_completion_uses_captured_anchor_and_sampler_order():
    solver=SimpleNamespace(global_best_sequence=[4,1,3,2])
    result=list(implementation()(solver,'PAIR',(1,2,3,4),iter([(2,1),(3,4)])))
    assert result==[({'prefix':[2,1]},(2,1,4,3)),({'prefix':[3,4]},(3,4,1,2))]


def test_anchor_is_not_updated_after_first_candidate():
    solver=SimpleNamespace(global_best_sequence=[4,1,3,2])
    stream=implementation()(solver,'PAIR',(1,2,3,4),iter([(2,1),(3,4)]))
    assert next(stream)==({'prefix':[2,1]},(2,1,4,3))
    solver.global_best_sequence[:]=[1,2,3,4]
    assert next(stream)==({'prefix':[3,4]},(3,4,1,2))


@pytest.mark.parametrize('anchor,pair', [([1,1,2],(1,2)),([1,2,3],(1,1)),([1,2,3],(1,4))])
def test_invalid_inventory_or_pair_is_rejected(anchor,pair):
    with pytest.raises(ValueError):
        list(implementation()(SimpleNamespace(global_best_sequence=anchor),'PAIR',(1,2,3),iter([pair])))


def test_wrong_arm_rejected():
    with pytest.raises(ValueError):
        list(implementation()(SimpleNamespace(global_best_sequence=[1,2]),'SINGLE',(1,2),iter([(1,2)])))
