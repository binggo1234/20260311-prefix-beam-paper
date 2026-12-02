import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

FOLDER=Path(__file__).resolve().parents[1]/'research/svc_board_trace_20261201'
spec=importlib.util.spec_from_file_location('ablation_overlay_verify',FOLDER/'verify_overlay.py')
verify=importlib.util.module_from_spec(spec);spec.loader.exec_module(verify)


def test_control_marker_requires_actual_scoped_parameter_hook(tmp_path):
    native=tmp_path
    files={
        'src/rectangle/optimize.cpp':'#include "svc_trace.hpp"\n#define GRADUATE_SVC_TRACE\n',
        'src/algorithms/sequential_value_correction.hpp':'graduate_svc_trace::begin(\ngraduate_svc_trace::subproblem(\ngraduate_svc_trace::selected(\n',
        'LICENSE':'test-license',
    }
    hashes={}
    for name,text in files.items():
        target=native/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(text)
        hashes[name]=hashlib.sha256(target.read_bytes()).hexdigest()
    marker=dict(version='0.1.1397',original_files_sha256=hashes,
                modified_files_sha256={k:v for k,v in hashes.items() if k!='LICENSE'},
                license_sha256=hashes['LICENSE'],svc_experiment_policy_hook=True)
    (native/'graduate-trace-overlay.json').write_text(json.dumps(marker))
    with pytest.raises(ValueError,match='policy'):verify.verify(native)
