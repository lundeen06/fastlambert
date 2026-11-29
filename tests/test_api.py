#!/usr/bin/env python3
from pathlib import Path
import sys, json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'python'))
from fastlambert2 import solve_batch
checks=0

def check(c):
 global checks
 checks+=1
 assert c, f'check {checks}'

for n in [0,1,2,7,8,9,15,16,31,32,127,1024]:
 theta=np.linspace(.001,6.25,n)
 a=np.broadcast_to([1.,0.,0.],(n,3))
 b=np.column_stack((np.cos(theta),np.sin(theta),np.zeros(n)))
 s=solve_batch(a,b,theta,1.,theta>np.pi)
 check(s.v1.shape==(n,3));check(s.failures==0);check(np.all(s.status==0))
 if n:
  check(np.max(np.abs(s.v1-[0,1,0]))<1e-12)
  check(np.max(np.abs(s.v2-np.column_stack((-np.sin(theta),np.cos(theta),np.zeros(n)))))<1e-12)
  check(np.max(s.relative_tof_error)<8.1e-15)
  check(s.vector_successes+s.scalar_calls==n)
s=solve_batch([1,0,0],[0,1,0],[1.,0.,-1.,np.nan,np.inf],1)
check(s.status[0]==0);check(np.all(s.status[1:]!=0));check(np.all(np.isnan(s.v1[1:])));check(s.failures==4)
for r in ([1,0,0],[-1,0,0],[0,0,0],[np.nan,1,0],[np.inf,1,0]):
 s=solve_batch([1,0,0],r,np.ones(16),1)
 check(s.failures==16);check(np.all(np.isnan(s.v1)))
for kw in [dict(mu=0),dict(mu=np.inf),dict(long_way=2),dict(r1=[1,2]),dict(tof=[[1.]])]:
 base=dict(r1=[1,0,0],r2=[0,1,0],tof=1.,mu=1.)
 base.update(kw)
 try:solve_batch(**base)
 except (ValueError,TypeError):check(True)
 else:check(False)
try:solve_batch([1,0,0],[0,1,0],0.,1,raise_on_failure=True)
except RuntimeError:check(True)
else:check(False)
print(json.dumps({'checks':checks,'failures':0,'backend':s.backend}))
