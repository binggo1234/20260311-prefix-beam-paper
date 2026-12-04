"""Generate an attributed native source copy with passive SVC observations only.

The checked-in PackingSolver tree remains untouched. Exact anchors fail closed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def replace_once(text, anchor, replacement):
    if text.count(anchor)!=1:
        raise ValueError('instrumentation anchor must occur exactly once')
    return text.replace(anchor,replacement,1)


def prepare(project, destination):
    project=Path(project).resolve();destination=Path(destination).resolve()
    if destination.exists():raise ValueError('overlay destination already exists')
    root=(project/'third_party/packingsolver-0.1.1397').resolve()
    if destination==root or root in destination.parents:
        raise ValueError('overlay destination must be outside the native source tree')
    repo=project.parent
    provenance=json.loads(subprocess.check_output(['git','show','HEAD:20260311/third_party/packingsolver-0.1.1397.provenance.json'],cwd=repo,text=True))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for name,digest in provenance['files'].items():
        if name=='LICENSE':continue
        if sha(root/name)!=digest:raise ValueError('native source differs from committed provenance: '+name)
    destination.mkdir(parents=True)
    for name in provenance['files']:
        if name=='LICENSE':continue
        target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/name,target)
    license_text=subprocess.check_output(['git','show','HEAD:20260311/third_party/packingsolver-0.1.1397/LICENSE'],cwd=repo)
    (destination/'LICENSE').write_bytes(license_text)
    target=destination/'src/rectangle/optimize.cpp';text=target.read_text()
    anchor='#include "algorithms/sequential_value_correction.hpp"'
    text=replace_once(text,anchor,'#include "svc_trace.hpp"\n#define GRADUATE_SVC_TRACE\n'+anchor)
    target.write_text(text)
    target=destination/'src/algorithms/sequential_value_correction.hpp';text=target.read_text()
    patches=[
        ('    SequentialValueCorrectionOutput<Instance, Solution, Output> output(instance);',
         '#ifdef GRADUATE_SVC_TRACE\n    graduate_svc_trace::begin(instance);\n#endif\n'),
        ('                SolutionPool<Instance, Solution> kp_solution_pool = function(kp_instance);',
         '\n#ifdef GRADUATE_SVC_TRACE\n                graduate_svc_trace::subproblem(kp_instance, kp_solution_pool, kp2orig,\n                        output.number_of_iterations, solution.number_of_bins());\n#endif'),
        ('            solution.append_bin(\n                    kp_solution_best,\n                    0,\n                    number_of_copies);',
         '\n#ifdef GRADUATE_SVC_TRACE\n            graduate_svc_trace::selected(kp_solution_best, output.number_of_iterations,\n                    solution.number_of_bins(), number_of_copies);\n#endif'),
    ]
    for index,(anchor,insertion) in enumerate(patches):
        text=replace_once(text,anchor,insertion+anchor if index==0 else anchor+insertion)
    target.write_text(text)
    manifest=dict(upstream='https://github.com/fontanf/packingsolver',version='0.1.1397',
        original_files_sha256=provenance['files'],
        modified_files_sha256={name:sha(destination/name) for name in
            ('src/rectangle/optimize.cpp','src/algorithms/sequential_value_correction.hpp')},
        modifications='passive SVC begin, subproblem and adopted-pattern observations',
        license_sha256=sha(destination/'LICENSE'),original_tree_modified=False)
    (destination/'graduate-trace-overlay.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    result=prepare(Path(__file__).resolve().parents[2],args.destination)
    print(json.dumps(dict(version=result['version'],modified_files=list(result['modified_files_sha256']),original_tree_modified=False)))
