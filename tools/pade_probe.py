import mpmath as mp, numpy as np
mp.mp.dps=80
for k in (4,5,6,7):
 c=[mp.rf(3,j)/mp.rf(mp.mpf('2.5'),j) for j in range(2*k+1)]
 p,q=mp.pade(c,k,k)
 errs=[]
 for s in np.linspace(-.2,.2,1001):
  z=mp.mpf(float(s));y=mp.polyval(list(reversed(p)),z)/mp.polyval(list(reversed(q)),z)
  errs.append(float(abs(y/mp.hyp2f1(3,1,mp.mpf('2.5'),z)-1)))
 print(k,max(errs),'p',list(map(float,p)),'q',list(map(float,q)))
