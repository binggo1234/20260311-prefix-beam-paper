import importlib.util
from pathlib import Path

import pytest

FOLDER=Path(__file__).resolve().parents[1]/'research/svc_board_trace_20261201'
spec=importlib.util.spec_from_file_location('trace_overlay_prepare',FOLDER/'prepare_overlay.py')
prepare=importlib.util.module_from_spec(spec);spec.loader.exec_module(prepare)


def test_overlay_destination_inside_native_source_is_rejected_before_read_or_write(tmp_path):
    project=tmp_path/'project';root=project/'third_party/packingsolver-0.1.1397';root.mkdir(parents=True)
    target=root/'src/nested'
    with pytest.raises(ValueError,match='outside'):
        prepare.prepare(project,target)
    assert not target.exists()


def test_native_tree_without_trace_marker_is_rejected(tmp_path):
    spec=importlib.util.spec_from_file_location('trace_overlay_verify',FOLDER/'verify_overlay.py')
    verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)
    with pytest.raises(ValueError,match='overlay'):
        verifier.verify(tmp_path)
