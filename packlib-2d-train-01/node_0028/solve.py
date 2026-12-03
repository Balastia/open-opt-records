# SPDX-License-Identifier: MIT
# Author: @guillaume-ottolini
# Parent node: 2

import json
from collections import defaultdict
from ortools.sat.python import cp_model

inst = json.load(open("work/instance.json"))
parent = json.load(open("work/parent.json"))["placements"]
P = {p["id"]: p for p in inst["pieces"]}
W, H = inst["W"], inst["H"]

bins = defaultdict(list)
for q in parent:
    bins[q["bin_index"]].append(q["piece_id"])

def area(ids):
    return sum(P[i]["width"] * P[i]["height"] for i in ids)


slack_bin = max(bins, key=lambda b: 1_000_000 - area(bins[b]))
sparse_bin = min(bins, key=len)
ids = sorted(set(bins[slack_bin]) | set(bins[sparse_bin]))
assert sum(P[i]["width"] * P[i]["height"] for i in ids) <= W * H

m = cp_model.CpModel()
xs, ys, rs, xivs, yivs = {}, {}, {}, [], []
for i in ids:
    w, h = P[i]["width"], P[i]["height"]
    r = m.NewBoolVar(f"r{i}"); nr = r.Not(); rs[i] = r
    x = m.NewIntVar(0, W, f"x{i}"); y = m.NewIntVar(0, H, f"y{i}")
    xs[i], ys[i] = x, y
    xh = m.NewOptionalIntervalVar(x, w, x + w, nr, f"xh{i}")
    xv = m.NewOptionalIntervalVar(x, h, x + h, r, f"xv{i}")
    yh = m.NewOptionalIntervalVar(y, h, y + h, nr, f"yh{i}")
    yv = m.NewOptionalIntervalVar(y, w, y + w, r, f"yv{i}")
    xivs += [xh, xv]; yivs += [yh, yv]
    m.Add(x + w <= W).OnlyEnforceIf(nr)
    m.Add(x + h <= W).OnlyEnforceIf(r)
    m.Add(y + h <= H).OnlyEnforceIf(nr)
    m.Add(y + w <= H).OnlyEnforceIf(r)
m.AddNoOverlap2D(xivs, yivs)

solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = 300
solver.parameters.num_search_workers = 6
status = solver.Solve(m)
assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE)

out = [q for q in parent if q["bin_index"] not in (slack_bin, sparse_bin)]
for i in ids:
    out.append({"piece_id": i, "bin_index": slack_bin,
                "x": solver.Value(xs[i]), "y": solver.Value(ys[i]),
                **({"rotated": 1} if solver.Value(rs[i]) else {})})
out.sort(key=lambda q: q["piece_id"])
json.dump({"placements": out}, open("work/sol.json", "w"), indent=2)
print("bins", len({q["bin_index"] for q in out}))
