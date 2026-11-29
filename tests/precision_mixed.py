"""80-digit oracle with genuinely distinct transfers in each SIMD batch."""
from pathlib import Path
import sys,json,time
import numpy as np
import precision as P
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'python'))
from fastlambert2 import solve_batch
cases=P.make_cases(3000,202611011339)
# Normalize all cases to mu=1 without changing their endpoints or conic branch.
for c in cases:
 c['dt']*=np.sqrt(c['mu']);c['mu']=1.
a=np.array([c['r1'] for c in cases]);b=np.array([c['r2'] for c in cases]);dt=np.array([c['dt'] for c in cases]);lw=np.array([c['long_way'] for c in cases])
s=solve_batch(a,b,dt,1.,lw)
scalar=P.Solver(ROOT/'build/libfastlambert2.so');rows=[];start=time.time()
for i,c in enumerate(cases):
 st,va,vb,d=scalar.solve(c);ra,rb=P.reference(c,d['x'])
 err=P.relative(s.v1[i],s.v2[i],ra,rb) if s.status[i]==0 else None
 rows.append({'label':c['label'],'status':int(s.status[i]),'error':err})
v=[r['error'] for r in rows if r['error'] is not None]
result={'dps':80,'seed':202611011339,'cases':len(cases),'distinct_lanes':True,'failures':s.failures,'scalar_calls':s.scalar_calls,'max':max(v),'p50':float(np.median(v)),'p95':float(np.quantile(v,.95)),'p99':float(np.quantile(v,.99)),'elapsed_seconds':time.time()-start,'rows':rows}
(ROOT/'results/precision_mixed.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
