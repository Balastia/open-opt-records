# SPDX-License-Identifier: MIT
# Author: @guillaume-ottolini
# Parent node: 13
import json,time,numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import pdist
rng=np.random.default_rng(); parent=np.array(json.load(open('work/parent.json'))['points']); n=len(parent); i,j=np.triu_indices(n,1)
best=min(parent.min(),1-parent.max(),pdist(parent).min()/2); start=time.time(); bestp=parent.copy(); trial=0
while time.time()-start<100:
 p=bestp+rng.normal(0,0.0015 if trial%3 else .004,(n,2)); trial+=1
 target=2*(best+0.00015)
 def fun(v):
  p=v.reshape(n,2); d=p[i]-p[j]; lengths=np.maximum(np.linalg.norm(d,axis=1),1e-12); v=np.minimum(lengths-target,0); val=v@v
  f=(2*v/lengths)[:,None]*d; grad=np.stack([np.bincount(i,weights=f[:,k],minlength=n)-np.bincount(j,weights=f[:,k],minlength=n) for k in (0,1)],axis=1)
  z=np.minimum(p-target/2,0); w=np.maximum(p-(1-target/2),0); return val+np.sum(z*z+w*w),(grad+2*(z+w)).ravel()
 p=minimize(fun,p.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':1600,'ftol':1e-16,'gtol':1e-9}).x.reshape(n,2)
 score=min(p.min(),1-p.max(),pdist(p).min()/2)
 if score>best+1e-9:
  best=score; bestp=p.copy(); json.dump({'points':p.tolist()},open('work/sol.json','w')); print(best,flush=True)
