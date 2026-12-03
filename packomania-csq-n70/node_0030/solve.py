# SPDX-License-Identifier: MIT
# Author: @guillaume-ottolini
# Parent node: 9
import json, sys
import numpy as np
from scipy.optimize import minimize

src = sys.argv[1] if len(sys.argv) > 1 else 'work/parent.json'
dst = sys.argv[2] if len(sys.argv) > 2 else 'work/sol.json'
target = float(sys.argv[3]) if len(sys.argv) > 3 else float(json.load(open('work/mission.json'))['instance']['reference_score_exact'])
pts = np.array(json.load(open(src))['points'], dtype=float)
n = len(pts); cur = pts.ravel()
iu, ju = np.triu_indices(n, 1)

def energy_grad(flat, r):
    p = flat.reshape(n, 2)
    dx = p[iu,0]-p[ju,0]; dy = p[iu,1]-p[ju,1]
    d = np.sqrt(dx*dx+dy*dy)+1e-30
    over = np.maximum(0.0, 2*r-d)
    E = over@over
    coef = -2.0*over/d
    g = np.zeros_like(p)
    np.add.at(g[:,0], iu, coef*dx); np.add.at(g[:,0], ju, -coef*dx)
    np.add.at(g[:,1], iu, coef*dy); np.add.at(g[:,1], ju, -coef*dy)
    for c in (0,1):
        v=p[:,c]; lo=np.maximum(0.0,r-v); hi=np.maximum(0.0,v-(1-r))
        E += lo@lo + hi@hi
        g[:,c] += -2*lo + 2*hi
    return E, g.ravel()

def radius_of(flat):
    p=flat.reshape(n,2); dx=p[iu,0]-p[ju,0]; dy=p[iu,1]-p[ju,1]
    d=np.sqrt(dx*dx+dy*dy)
    wall=np.minimum(np.minimum(p[:,0],p[:,1]),np.minimum(1-p[:,0],1-p[:,1]))
    return min(d.min()/2, wall.min())

def opt(flat, r, it=4000):
    res=minimize(energy_grad, flat, args=(r,), jac=True, method='L-BFGS-B',
                 bounds=[(0,1)]*(2*n), options={'maxiter':it,'ftol':1e-22,'gtol':1e-16,'maxls':60})
    return res.x, res.fun

r = radius_of(cur); best=(r,cur.copy())
print('start',repr(r),'target',target,flush=True)
step = 0.00005
while r < target*1.002:
    rt = r + step
    xnew,E = opt(cur, rt)
    if E < 1e-20:
        cur=xnew; r=radius_of(cur)
        if r > best[0]+1e-16:
            best=(r,cur.copy())
            print('feasible',repr(r),'E',E,'step',step,flush=True)
            json.dump({'points':[[float(a),float(b)] for a,b in cur.reshape(n,2)]},open(dst,'w'),indent=2)
        step=min(step*1.5,0.0001)
    else:
        step*=0.5
        if step < 2e-10:
            print('stall E',E,'at',repr(r)); break
print('BEST',repr(best[0]))
json.dump({'points':[[float(a),float(b)] for a,b in best[1].reshape(n,2)]},open(dst,'w'),indent=2)
