"""Project-owned standard-C++ typed contour backend, no upstream runtime."""
from pathlib import Path
import os
import subprocess
import tempfile

from inrp.board_order import pack_types,decode_pattern,solve
from inrp.budget import BudgetExpired


def build(output,*,compiler='c++'):
    output=Path(output).resolve()
    if output.exists():raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix='typed-contour-build-',dir=output.parent) as tmp:
        target=Path(tmp)/'core'
        subprocess.run([str(compiler),'-std=c++14','-O3','-pthread',
            str(Path(__file__).with_name('core.cpp')),'-o',str(target)],
            capture_output=True,text=True,check=True,timeout=45)
        os.link(target,output)
    return output


class Backend:
    def __init__(self,binary,new_directory):
        self.binary=Path(binary).resolve()
        if not self.binary.is_file():raise ValueError('standalone binary missing')
        self.directory=Path(new_directory);self.directory.mkdir(mode=0o700,exist_ok=False)
        self.calls=0

    def __call__(self,data,budget,scope):
        budget.require_open('search');payload,groups=pack_types(data)
        stock=payload['bin_types'][0];self.calls+=1;prefix=self.directory/f'board{self.calls:04d}'
        budget.require_open('search');seconds=budget.search_remaining_s()
        rows=[f"IC1 {stock['x']} {stock['y']} {len(groups)} {seconds:.17g}"]
        rows.extend(f"{t['x']} {t['y']} {t['copies']} {int(t['oriented'])} {t['profit']:.17g}" for t in payload['item_types'])
        text='\n'.join(rows)+'\n';prefix.with_suffix('.input.txt').write_text(text)
        try:process=subprocess.run([str(self.binary)],input=text,text=True,capture_output=True,timeout=budget.search_remaining_s())
        except subprocess.TimeoutExpired as error:raise BudgetExpired('standalone_core_process') from error
        prefix.with_suffix('.output.txt').write_text(process.stdout)
        prefix.with_suffix('.stderr.log').write_text(process.stderr)
        budget.require_open('search')
        if process.returncode!=0:raise RuntimeError('standalone core failed')
        lines=process.stdout.splitlines();head=lines[0].split() if lines else []
        if len(head)!=8 or head[0]!='OK':raise ValueError('invalid standalone response')
        count=int(head[1]);placements=[]
        for line in lines[1:]:
            tid,x,y,rot=map(int,line.split())
            if rot not in (0,1):raise ValueError('invalid standalone rotation')
            placements.append(dict(type=tid,x=x,y=y,rotate=bool(rot)))
        pieces=decode_pattern(data,groups,dict(feasible=True,items=count,placements=placements),scope,budget=budget)
        return pieces,dict(backend='project standalone typed contour',profit=float(head[2]),
            direction=head[3],interrupted=bool(int(head[4])),nodes_expanded=int(head[5]),
            children_generated=int(head[6]),dominance_rejections=int(head[7]),
            upstream_runtime_used=False)
