# SPDX-License-Identifier: MIT
# Author: @guillaume-ottolini
# Parent node: none


import json
import math

import numpy as np

N = 100
SEED = 11
D_LATTICE = 0.1015
TARGET = 0.102


def initial_patch(rng):
    h = math.sqrt(3) / 2 * D_LATTICE
    pts = []
    for j in range(-12, 13):
        off = (j % 2) * D_LATTICE / 2
        for i in range(-12, 13):
            pts.append((i * D_LATTICE + off, j * h))
    pts = np.array(pts)
    
    dist = np.max(np.abs(pts - 0.5), axis=1) * 0.6 + np.linalg.norm(pts - 0.5, axis=1)
    p = pts[np.argsort(dist)[:N]].copy()
    lo, hi = p.min(axis=0), p.max(axis=0)
    p = (p - lo) / (hi - lo).max()
    p = 0.5 + (p - 0.5) * 0.97
    p += rng.normal(0, 2e-4, p.shape)
    
    p = (p - p.min()) / (p.max() - p.min())
    return 0.05 + p * 0.9


def relax(p, target, iterations, rng):
    m = target / 2
    v = np.zeros_like(p)
    best, best_e = p.copy(), np.inf
    for it in range(iterations):
        diff = p[:, None, :] - p[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=2) + 1e-30)
        np.fill_diagonal(dist, np.inf)
        overlap = np.maximum(0.0, target - dist)
        coeff = overlap / dist
        np.fill_diagonal(coeff, 0.0)
        force = np.einsum("ij,ijk->ik", coeff, diff)
        lo = np.minimum(p - m, 0.0)
        hi = np.maximum(p - (1 - m), 0.0)
        force += -lo * 40.0 - hi * 40.0
        energy = np.sum(overlap ** 2) + 20.0 * (np.sum(lo ** 2) + np.sum(hi ** 2))
        if energy < best_e:
            best_e, best = energy, p.copy()
        if energy < 1e-18:
            break
        v = 0.75 * v + 0.25 * force
        p = np.clip(p + v, m, 1 - m)
        if it % 2000 == 1999 and best_e > 1e-12:
            p = np.clip(p + rng.normal(0, 1e-5, p.shape), m, 1 - m)
    return best


def main():
    rng = np.random.default_rng(SEED)
    p = initial_patch(rng)
    q = relax(p, TARGET, 60000, rng)
    q = np.clip(q, 1e-9, 1 - 1e-9)
    json.dump({"points": q.tolist()}, open("work/sol.json", "w"))


if __name__ == "__main__":
    main()
