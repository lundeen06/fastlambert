"""80-decimal-digit reference for the exact binary64 Cartesian inputs.
Independent Python/mpmath implementation and secant root solve. This isolates
arithmetic error from changes introduced when a generating orbit is rounded.
"""
import sys, math, json, ctypes as ct, argparse, time
from pathlib import Path
import numpy as np
import mpmath as mp
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'references/v1/tests'))
from validate import Solver,make_cases,conic_case,random_rotation
ROOT=Path(__file__).resolve().parents[1]
mp.mp.dps=80

def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross(a,b):return mp.matrix([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]])
def norm(a):return mp.sqrt(dot(a,a))
def reference(c,seed):
 r1=mp.matrix(list(map(mp.mpf,map(float,c['r1']))));r2=mp.matrix(list(map(mp.mpf,map(float,c['r2']))))
 mu=mp.mpf(float(c['mu']));dt=mp.mpf(float(c['dt']))
 a,b=norm(r1),norm(r2);ch=norm(r2-r1);s=(a+b+ch)/2;q=ch/s;l=mp.sqrt(1-q)
 if c['long_way']:l=-l
 T=mp.sqrt(2*mu/s**3)*dt
 def tof(w):
  x=w-1;u=w*(2-w);y=mp.sqrt(q+l*l*x*x);eta=y-l*x;ss=(1-l-x*eta)/2
  if x>0 and abs(ss)<mp.mpf('.2'):
   return mp.mpf(2)/3*eta**3*mp.hyp2f1(3,1,mp.mpf('2.5'),ss)+2*l*eta
  if u>0:psi=mp.atan2(eta*mp.sqrt(u),x*y+l*u)
  else:psi=mp.asinh(eta*mp.sqrt(-u))
  return (psi/mp.sqrt(abs(u))-x+l*y)/u
 w0=mp.mpf(float(seed))+1
 if not w0>0:w0=mp.mpf('.001')
 try:
  w=mp.findroot(lambda w:tof(w)-T,(w0*mp.mpf('.9999'),w0*mp.mpf('1.0001')),solver='secant',tol=mp.mpf('1e-72'),maxsteps=100,verify=False)
  if not isinstance(w,mp.mpf) or not w>0 or abs(tof(w)/T-1)>mp.mpf('1e-55'):raise ValueError('reference root')
 except Exception:
  lo=mp.mpf('1e-50');hi=mp.mpf(2)
  while tof(hi)>T:hi*=2
  for k in range(280):
   mid=(lo+hi)/2
   if tof(mid)>T:lo=mid
   else:hi=mid
  w=(lo+hi)/2
  if abs(tof(w)/T-1)>mp.mpf('1e-50'):raise ValueError('reference bisection residual')
 x=w-1;y=mp.sqrt(q+l*l*x*x);rho=(a-b)/ch;sigma=mp.sqrt(1-rho*rho);gamma=mp.sqrt(mu*s/2)
 er1=r1/a;er2=r2/b;h=cross(r1,r2);h=h/norm(h)
 if c['long_way']:h=-h
 et1=cross(h,er1);et2=cross(h,er2)
 vr1=gamma/a*((l*y-x)-rho*(l*y+x));vr2=-gamma/b*((l*y-x)+rho*(l*y+x))
 vt1=gamma/a*sigma*(y+l*x);vt2=gamma/b*sigma*(y+l*x)
 va=er1*vr1+et1*vt1;vb=er2*vr2+et2*vt2
 return va,vb

def relative(a,b,ra,rb):
 da=mp.matrix([mp.mpf(float(v)) for v in a])-ra;db=mp.matrix([mp.mpf(float(v)) for v in b])-rb
 return float(max(norm(da),norm(db))/max(norm(ra),norm(rb)))

class RefSolver:
 def __init__(self, mode):
  self.mode=mode;self.lib=ct.CDLL(str(ROOT/'bench/references.so'));self.ptr=ct.POINTER(ct.c_double)
  self.lib.ref_solve.argtypes=[ct.c_int,self.ptr,self.ptr,ct.c_double,ct.c_double,ct.c_int,self.ptr,self.ptr]
 def solve(self,c):
  a,b=(np.ascontiguousarray(c[k]) for k in ('r1','r2'));v1,v2=np.empty(3),np.empty(3)
  status=self.lib.ref_solve(self.mode,a.ctypes.data_as(self.ptr),b.ctypes.data_as(self.ptr),c['dt'],c['mu'],int(c['long_way']),v1.ctypes.data_as(self.ptr),v2.ctypes.data_as(self.ptr))
  return status,v1,v2
class BatchSolver:
 def __init__(self):
  self.lib=ct.CDLL(str(ROOT/'build/libfastlambert2.so'));p=ct.POINTER(ct.c_double);ip=ct.POINTER(ct.c_int)
  self.lib.fl2_batch.argtypes=[ct.c_size_t,p,p,p,ct.c_double,ip,p,p,ip,p,ct.POINTER(ct.c_size_t)]
 def solve(self,c):
  a=np.tile(c['r1'],(8,1));b=np.tile(c['r2'],(8,1));dt=np.full(8,c['dt']);lw=np.full(8,int(c['long_way']),dtype=np.int32)
  v1=np.empty_like(a);v2=np.empty_like(b);status=np.empty(8,dtype=np.int32);r=np.empty(8);counts=np.empty(3,dtype=np.uint64)
  p=ct.POINTER(ct.c_double);ip=ct.POINTER(ct.c_int)
  self.lib.fl2_batch(8,a.ctypes.data_as(p),b.ctypes.data_as(p),dt.ctypes.data_as(p),c['mu'],lw.ctypes.data_as(ip),v1.ctypes.data_as(p),v2.ctypes.data_as(p),status.ctypes.data_as(ip),r.ctypes.data_as(p),counts.ctypes.data_as(ct.POINTER(ct.c_size_t)))
  return int(status[0]),v1[0],v2[0]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=500);ap.add_argument('--out',default='precision.json');args=ap.parse_args()
 v1=Solver(ROOT/'references/v1/build/libfastlambert.so');v2=Solver(ROOT/'build/libfastlambert2.so')
 cases=make_cases(args.n,20261102)
 ref=ct.CDLL(str(ROOT/'bench/references.so'));ref.ref_init.argtypes=[ct.c_char_p]
 data=str(ROOT/'references/v1/bench/third_party/ivLam2/ivLamV2p50_739981p74401/fortranInterface/ivLamTree_20210202_160219_i2d8.bin').encode()
 assert ref.ref_init(data)==0
 others={'ivLam2':RefSolver(0),'Gooding':RefSolver(1),'Izzo_FAT':RefSolver(2),'v2_batch':BatchSolver()}

 # Additional nearly parallel and antipodal tests, at exact rounded endpoints.
 rng=np.random.default_rng(7337)
 for e in (0.,.5,1.,1.000001,10.,1e8):
  for angle in (1e-14,1e-12,1e-10,1e-8,1e-6,.01):
   for nu in (-.3,.1):
    for rot in (np.eye(3),random_rotation(rng)):
     c=conic_case(e,nu,nu+angle,rotation=rot,label=f'stress_short_e{e}_a{angle}');cases.append(c)
 for e in (0.,.5,.99,1.):
  for angle in (1e-14,1e-12,1e-10,1e-8,1e-6):
   for side in (-1,1):
    c=conic_case(e,-math.pi/2-side*angle/2,math.pi/2+side*angle/2,rotation=random_rotation(rng),label=f'stress_anti_e{e}_a{angle}');cases.append(c)
 rows=[];start=time.time()
 for idx,c in enumerate(cases):
  s1,a1,b1,d1=v1.solve(c);s2,a2,b2,d2=v2.solve(c)
  refa,refb=reference(c,d2['x'] if s2==0 else d1['x'])
  row={'label':c['label'],'angle':c['nu2']-c['nu1'],'v1_status':s1,'v2_status':s2,'v1_error':relative(a1,b1,refa,refb) if s1==0 else None,'v2_error':relative(a2,b2,refa,refb) if s2==0 else None}
  for name,solver in others.items():
   status,a,b=solver.solve(c)
   success=(status>=0 if name=='ivLam2' else status==0) and np.all(np.isfinite(a)) and np.all(np.isfinite(b))
   row[name+'_status']=status
   row[name+'_error']=relative(a,b,refa,refb) if success else None
  rows.append(row)
  if(idx+1)%100==0:print('precision cases',idx+1,'elapsed',round(time.time()-start,2),flush=True)
 def stats(rs):
  return {key:{'max':max(vals),'p50':float(np.median(vals)),'p95':float(np.quantile(vals,.95)),'p99':float(np.quantile(vals,.99))} for key in ('v1_error','v2_error','v2_batch_error','ivLam2_error','Gooding_error','Izzo_FAT_error') if (vals:=[r[key] for r in rs if r[key] is not None])}
 out={'dps':80,'normalization':'max(norm(v1_ref),norm(v2_ref))','cases':len(rows),'all':stats(rows),'ordinary':stats([r for r in rows if not r['label'].startswith('stress')]),'stress':stats([r for r in rows if r['label'].startswith('stress')]),'failures':{key:sum(r[key] is None for r in rows) for key in ('v1_error','v2_error','v2_batch_error','ivLam2_error','Gooding_error','Izzo_FAT_error')},'elapsed_seconds':time.time()-start,'rows':rows}
 Path(args.out).write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
