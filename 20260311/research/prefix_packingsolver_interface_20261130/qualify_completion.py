from pathlib import Path
import sys,tempfile,json
from completion import build,make_instance,audit,validate
import packingsolver.rectangle as psr

cases=[
 ('one_board',{1:(60,60),2:(40,60)},[dict(uid=1,board=1,x=0,y=0,w=60,h=60)],1),
 ('new_board',{1:(60,60),2:(50,60)},[dict(uid=1,board=1,x=0,y=0,w=60,h=60)],2),
 ('two_frozen',{1:(60,60),2:(60,60),3:(40,60),4:(40,60)},[dict(uid=i,board=i,x=0,y=0,w=60,h=60) for i in (1,2)],2),
 ('unused_frozen',{1:(100,60),2:(100,60),3:(10,10)},[dict(uid=i,board=i,x=0,y=0,w=100,h=60) for i in (1,2)],3),
 ('empty_prefix',{1:(60,60),2:(40,60)},[],1),
 ('rotation',{1:(60,60),2:(60,40)},[dict(uid=1,board=1,x=0,y=0,w=60,h=60)],1),
]
out=[]
with tempfile.TemporaryDirectory() as tmp:
 for name,shapes,prefix,expected in cases:
  spec=build(shapes,prefix,100,60)
  p=psr.OptimizeParameters();p.time_limit=2;p.verbosity_level=0
  result=psr.optimize(make_instance(spec,psr),p)
  assert result.solution.full() and result.solution.feasible(),name
  path=Path(tmp)/'certificate.csv';result.solution.write(str(path))
  a=audit(spec,path.read_text());assert a['boards']==expected,(name,a['boards'])
  try:validate(shapes,a['placements'][:-1],100,60)
  except ValueError:pass
  else:raise AssertionError('missing inventory accepted')
  out.append(dict(case=name,boards=expected,geometry=True))
with (Path(__file__).parent/'completion_qualification.json').open('x') as f:json.dump(out,f,indent=2)
print(json.dumps(out))
