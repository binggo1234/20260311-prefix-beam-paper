"""Exercise empty, K1 and K2 completion through the compiled default backend."""
from pathlib import Path
import json
import sys
import tempfile
import subprocess
import os
from dataclasses import asdict

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT), str(PROJECT/'src')]
from inrp.handoff import PackingRequest, PackingPart
from research.default_packingsolver_20261130.prefix_solver import run
from research.prefix_packingsolver_interface_20261130.completion import validate


def main():
    binary = Path(sys.argv[1]).resolve()
    reports = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, board, shape in [('two_frozen_boards',(100,60),(60,60)),
                                   ('rotated_prefix',(40,60),(60,40))]:
            request = PackingRequest(case_id=name,
                parts=tuple(PackingPart(str(i),str(i),*shape) for i in range(1,4)),
                board_width_mm=board[0], board_height_mm=board[1], trim_mm=0,
                tool_diameter_mm=0, time_limit_s=10, solver_variant='rh_mcts_prefix_short_completion_on')
            result = run(request,binary,Path(tmp)/name,prefixes=[(),(1,),(1,2)],max_evaluations=3)
            assert result['native_calls']==3
            assert [len(r['prefix']) for r in result['evaluations']]==[0,1,2]
            shapes={u:(shape[0]*100,shape[1]*100) for u in range(1,4)}
            for r in result['evaluations']:
                assert r['complete'] and r['status']=='completed'
                assert validate(shapes,r['placements'],board[0]*100,board[1]*100)==3
                assert r['placements'][:len(r['prefix'])]==[
                    p for p in r['placements'] if p['uid'] in r['prefix']]
            reports.append(dict(case=name,complete_prefix_lengths=[0,1,2],boards=3))
        source = Path(tmp)/'request.json'
        source.write_text(json.dumps(asdict(request)))
        cli_folder = Path(tmp)/'cli'
        environment = dict(os.environ, PYTHONPATH=str(PROJECT/'src'))
        process = subprocess.run([sys.executable,'-m','research.default_packingsolver_20261130.prefix_solver',
            str(source),str(cli_folder),'--binary',str(binary),'--mode','PAIR','--seconds','10','--evaluations','1'],
            cwd=PROJECT,env=environment,capture_output=True,text=True,timeout=15)
        assert process.returncode==0,process.stderr
        cli=json.loads((cli_folder/'result.json').read_text())
        assert cli['evaluations'][0]['complete'] and len(cli['evaluations'][0]['prefix'])==2

    print(json.dumps(dict(cases=reports,passed=True)))


if __name__=='__main__':
    main()
