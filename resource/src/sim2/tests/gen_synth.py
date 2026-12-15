#!/usr/bin/env python3
"""Synthetic unified trace for clustersim tests and timing.
usage: gen_synth.py OUTDIR N_JOBS N_NODES [--seed S] [--rho R] [--types]
Heavy-tailed durations (lognormal body + Pareto tail), widths 25..800 centi-GPUs,
some multi-unit gang jobs, offered load ~R (default 0.9). Adds p_hist, p_lgbm, split."""
import argparse, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("n", type=int); ap.add_argument("nodes", type=int)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--rho", type=float, default=0.9)
ap.add_argument("--types", action="store_true", help="3 GPU types (one with 4-GPU nodes)")
ap.add_argument("--maxdur", type=float, default=7 * 86400)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
os.makedirs(a.out, exist_ok=True)

M = a.nodes
if a.types:
    ntype = np.where(np.arange(M) < M // 2, 0, np.where(np.arange(M) < (9 * M) // 10, 1, 2))
    cap = np.where(ntype == 2, 400, 800)
    tier = ntype.copy()
else:
    ntype = np.zeros(M, int); cap = np.full(M, 800); tier = np.zeros(M, int)
with open(os.path.join(a.out, "nodes.csv"), "w") as f:
    f.write("nid,type,cap,tier\n")
    for i in range(M):
        f.write(f"{i},{ntype[i]},{cap[i]},{tier[i]}\n")
C = cap.sum()

n = a.n
# widths
gchoices = np.array([25, 50, 100, 200, 400, 800])
gp = np.array([0.08, 0.07, 0.45, 0.15, 0.10, 0.15])
gpi = rng.choice(gchoices, size=n, p=gp)
ninst = np.ones(n, int)
multi = (gpi >= 400) & (rng.random(n) < 0.35)
ninst[multi] = rng.choice([2, 3, 4, 8, 16], size=multi.sum(), p=[0.4, 0.15, 0.25, 0.15, 0.05])
dur = np.exp(rng.normal(np.log(600), 1.8, n))
tail = rng.random(n) < 0.05
dur[tail] = 3600 * (1 + rng.pareto(1.3, tail.sum()))
dur = np.clip(np.round(dur, 3), 1.0, a.maxdur)
treq = np.full(n, -1)
if a.types:
    pick = rng.random(n) < 0.3
    treq[pick] = rng.choice([0, 1, 2], size=pick.sum(), p=[0.5, 0.35, 0.15])
    treq[(treq == 2) & (gpi > 400)] = 1
work = ninst * gpi * dur
span = work.sum() / (a.rho * C)
submit = np.sort(rng.random(n) * span)
submit -= submit[0]
user = rng.integers(0, 200, n)
p_lgbm = dur * np.exp(rng.normal(0, 0.8, n))
p_hist = dur * np.exp(rng.normal(0, 1.5, n))
split = (np.arange(n) >= int(0.6 * n)).astype(int)
with open(os.path.join(a.out, "jobs.csv"), "w") as f:
    f.write("jid,submit,dur,ninst,gpi,treq,user,grp,state,orig_wait,p_hist,p_lgbm,split\n")
    for i in range(n):
        f.write(f"{i},{submit[i]:.3f},{dur[i]:.3f},{ninst[i]},{gpi[i]},{treq[i]},{user[i]},-1,1,-1,"
                f"{p_hist[i]:.3f},{p_lgbm[i]:.3f},{split[i]}\n")
print(f"wrote {a.out}: n={n} nodes={M} C={C} span={span:.0f}s rho={work.sum()/(C*(submit[-1]-submit[0])):.3f}")
