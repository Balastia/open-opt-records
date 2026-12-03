# SPDX-License-Identifier: MIT
# Author: @guillaume-ottolini
# Parent node: 7
import json, math, sys
import numpy as np
from scipy.optimize import minimize

pts = np.array(json.load(open(sys.argv[1] if len(sys.argv)>1 else 'work/parent.json'))['points'], dtype=float)
n = len(pts)
x0 = pts.ravel()
iu, ju = np.triu_indices(n, 1)

def energy_grad(flat, r):
    p = flat.reshape(n, 2)
    dx = p[iu, 0] - p[ju, 0]
    dy = p[iu, 1] - p[ju, 1]
    d = np.sqrt(dx*dx + dy*dy) + 1e-30
    over = np.maximum(0.0, 2*r - d)
    E = np.dot(over, over)
    coef = -2.0 * over / d
    g = np.zeros_like(p)
    np.add.at(g[:, 0], iu, coef*dx)
    np.add.at(g[:, 0], ju, -coef*dx)
    np.add.at(g[:, 1], iu, coef*dy)
    np.add.at(g[:, 1], ju, -coef*dy)
    
    for c in (0, 1):
        v = p[:, c]
        lo = np.maximum(0.0, r - v)
        hi = np.maximum(0.0, v - (1.0 - r))
        E += np.dot(lo, lo) + np.dot(hi, hi)
        g[:, c] += -2.0*lo + 2.0*hi
    return E, g.ravel()

def optimize(flat, r, maxiter=3000):
    res = minimize(energy_grad, flat, args=(r,), jac=True, method='L-BFGS-B',
                   bounds=[(0.0, 1.0)]*(2*n),
                   options={'maxiter': maxiter, 'ftol': 1e-20, 'gtol': 1e-14, 'maxls': 50})
    return res.x, res.fun

def radius_of(flat):
    p = flat.reshape(n, 2)
    dx = p[iu, 0]-p[ju, 0]; dy = p[iu, 1]-p[ju, 1]
    d = np.sqrt(dx*dx+dy*dy)
    wall = np.minimum(np.minimum(p[:, 0], p[:, 1]), np.minimum(1-p[:, 0], 1-p[:, 1]))
    return min(d.min()/2, wall.min())

cur = x0.copy()
r = radius_of(cur)
print('start radius', repr(r), 'E', energy_grad(cur, r)[0])
best = (r, cur.copy())
target = 0.068055360559
step = 0.00002
while r < target*1.003:
    rt = r + step
    xnew, E = optimize(cur, rt)
    if E < 1e-24:
        cur = xnew; r = radius_of(cur)
        if r > best[0]+1e-16:
            best = (r, cur.copy())
            print('feasible', repr(r), 'E', E, 'step', step, flush=True)
        step = min(step*1.5, 0.00003)
    else:
        step *= 0.5
        if step < 1e-10:
            print('stall E', E, 'at', repr(r))
            break
rbest, xbest = best
print('BEST', repr(rbest))
out = [{'points': [[float(a), float(b)] for a, b in xbest.reshape(n, 2)]}]
json.dump(out[0], open('work/sol.json', 'w'), indent=2)
