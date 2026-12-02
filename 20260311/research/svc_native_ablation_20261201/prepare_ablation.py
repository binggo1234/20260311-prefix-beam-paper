"""Add one scoped SVC parameter-control hook to a passive attributed overlay."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

TRACE=Path(__file__).resolve().parents[1]/'svc_board_trace_20261201'
sys.path.insert(0,str(TRACE))
from prepare_overlay import prepare,replace_once


def prepare_ablation(project,destination):
    destination=Path(destination)
    manifest=prepare(project,destination)
    relative='src/rectangle/optimize.cpp';target=destination/relative;text=target.read_text()
    text=replace_once(text,'#include "svc_trace.hpp"','#include "svc_trace.hpp"\n#include "svc_ablation_policy.hpp"')
    start=text.index('void optimize_sequential_value_correction(')
    end=text.index('\nvoid optimize_dichotomic_search(',start)
    body=text[start:end]
    anchor='            auto kp_output = optimize(kp_instance, kp_parameters);'
    body=replace_once(body,anchor,'            graduate_svc_ablation::configure_svc_subproblem(kp_parameters);\n'+anchor)
    target.write_text(text[:start]+body+text[end:])
    manifest['modified_files_sha256'][relative]=hashlib.sha256(target.read_bytes()).hexdigest()
    manifest['svc_experiment_policy_hook']=True
    manifest['modifications']+='; one scoped SVC knapsack parameter-control hook'
    (destination/'graduate-trace-overlay.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('destination',type=Path);args=parser.parse_args()
    result=prepare_ablation(Path(__file__).resolve().parents[2],args.destination)
    print(json.dumps(dict(version=result['version'],svc_experiment_policy_hook=True)))
