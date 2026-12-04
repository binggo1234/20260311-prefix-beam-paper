"""Exercise the actual native process, mapping and full-order bridge."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

P=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(P/'src'));sys.path.insert(0,str(P))
from inrp.budget import TotalBudget
from inrp.independent_constructor import ConstructiveInstance,Item,verify
from research.native_board_bridge_20261204.solver import NativeBoardBackend,solve


def main():
    binary=Path(sys.argv[1]).resolve()
    cases=[ConstructiveInstance(1000,1000,tuple(Item(str(i),'s'+str(i),600,400) for i in range(4))),
        ConstructiveInstance(700,1000,(Item('R','sR',800,400,(90,)),),trim=10,tool=20),
        ConstructiveInstance(1000,1000,tuple(Item(str(i),'s'+str(i),600,600,(0,)) for i in range(3)))]
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for i,(data,expected) in enumerate(zip(cases,[1,1,3])):
            backend=NativeBoardBackend(binary,folder/f'case{i}')
            result=solve(data,TotalBudget(5,1),backend=backend,request_scope=f'integration{i}')
            verify(data,result)
            assert result.meta['candidate_complete'],result.meta
            assert result.boards==expected
            assert all(b['backend'].startswith('PackingSolver') for b in result.meta['board_calls'])
        source=folder/'bad.json';output=folder/'existing.json'
        source.write_text(json.dumps(dict(objective='bin-packing',bin_types=[dict(x=10,y=10,copies=1)],item_types=[dict(x=2,y=2,copies=1)])))
        assert subprocess.run([str(binary),str(source),str(output),'1'],capture_output=True).returncode!=0
        # Use a valid objective: a rejection must come from output protection.
        source.write_text(json.dumps(dict(objective='knapsack',bin_types=[dict(x=10,y=10,copies=1,copies_min=0)],item_types=[dict(x=2,y=2,copies=1,profit=4)])))
        output.write_text('preserve')
        assert subprocess.run([str(binary),str(source),str(output),'1'],capture_output=True).returncode!=0
        assert output.read_text()=='preserve'
        dangling=folder/'dangling.json';target=folder/'must-not-be-created.json'
        dangling.symlink_to(target)
        assert subprocess.run([str(binary),str(source),str(dangling),'1'],capture_output=True).returncode!=0
        assert dangling.is_symlink() and not target.exists()
        try:NativeBoardBackend(binary,folder/'case0')
        except FileExistsError:pass
        else:raise AssertionError('existing directory must not be reused')
    print(json.dumps(dict(real_backend_cases=3,source_geometry=True,rotation_only=True,
        repeated_demand=True,partial_single_board_inventory=True,invalid_objective_rejected=True,overwrite_protected=True)))


if __name__=='__main__':main()
