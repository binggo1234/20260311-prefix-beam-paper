"""Reject uninstrumented, stale or modified native overlays at configure time."""
import hashlib
import json
from pathlib import Path
import sys


def verify(root):
    root=Path(root)
    marker=root/'graduate-trace-overlay.json'
    if not marker.is_file():raise ValueError('passive trace overlay marker is required')
    data=json.loads(marker.read_text())
    expected={'src/rectangle/optimize.cpp','src/algorithms/sequential_value_correction.hpp'}
    if data['version']!='0.1.1397' or set(data['modified_files_sha256'])!=expected:
        raise ValueError('unsupported trace overlay')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for name,original in data['original_files_sha256'].items():
        digest=data['modified_files_sha256'].get(name,original)
        if sha(root/name)!=digest:raise ValueError('overlay source digest mismatch: '+name)
    if sha(root/'LICENSE')!=data['license_sha256']:raise ValueError('overlay license mismatch')
    text=(root/'src/algorithms/sequential_value_correction.hpp').read_text()
    if any(text.count('graduate_svc_trace::'+name+'(')!=1 for name in ('begin','subproblem','selected')):
        raise ValueError('overlay observation hooks missing')
    text=(root/'src/rectangle/optimize.cpp').read_text()
    if text.count('#define GRADUATE_SVC_TRACE')!=1 or text.count('#include "svc_trace.hpp"')!=1:
        raise ValueError('overlay observation include missing')
    policy_hook='graduate_svc_ablation::configure_svc_subproblem(kp_parameters);'
    if data.get('svc_experiment_policy_hook',False):
        if text.count('#include "svc_ablation_policy.hpp"')!=1 or text.count(policy_hook)!=1:
            raise ValueError('overlay SVC policy control missing')
        start=text.index('void optimize_sequential_value_correction(')
        end=text.index('\nvoid optimize_dichotomic_search(',start)
        if text[start:end].count(policy_hook)!=1:raise ValueError('overlay policy scope mismatch')
    elif policy_hook in text:raise ValueError('unmarked SVC policy overlay')
    return dict(version=data['version'],observation_hooks=3,source_and_license_hashes_verified=True)


if __name__=='__main__':
    try:print(json.dumps(verify(sys.argv[1])))
    except (ValueError,KeyError,OSError) as error:
        print(str(error),file=sys.stderr);raise SystemExit(1)
