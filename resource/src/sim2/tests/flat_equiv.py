#!/usr/bin/env python3
"""clustersim_flat against clustersim: the two binaries must print the same output for the same command.

usage: python3 src/sim2/tests/flat_equiv.py [--n 300] [--seed 1] [--max-wall 20] [--slow K] [--out FILE] [--reverse]

Ground truth: rows of results_w0/*.jsonl that clustersim (src/sim2) produced with --window 1000000000.
The script draws --n of them at random (only rows that took at most --max-wall seconds), plus the --slow
slowest rows, runs each command with clustersim_flat in place of clustersim, and compares every field of
the output with the stored row.  Wall-clock fields are not compared.  It also runs a few commands with a
scan bound through both binaries (the flat arrays are then not used; the outputs must still agree).
--reverse: the other direction.  Ground truth are the rows that clustersim_flat produced; each drawn command
runs with clustersim and must give the stored output.
Exit status 0 only if every run agrees.
"""
import argparse
import glob
import json
import os
import random
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SIMDIR = "sim3" if "--sim3" in sys.argv else "sim2"       # --sim3: the same test for src/sim3/clustersim and its flat variant
OLD = os.path.join(ROOT, "src", SIMDIR, "clustersim")
NEW = os.path.join(ROOT, "src", SIMDIR, "clustersim_flat")

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--max-wall", type=float, default=20.0)
ap.add_argument("--slow", type=int, default=0)
ap.add_argument("--bounded", type=int, default=24)
ap.add_argument("--out", default=None)
ap.add_argument("--reverse", action="store_true")
ap.add_argument("--sim3", action="store_true")
args = ap.parse_args()
MADE_BY, RUN_WITH = (NEW, OLD) if args.reverse else (OLD, NEW)


def is_timing(k):
    return k in ("wall_s", "runner_wall_s") or k.startswith("wall")


def run(cmd):
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-300:])
    return json.loads(p.stdout.strip().splitlines()[-1]), time.time() - t0


pool = []
for path in sorted(glob.glob(os.path.join(ROOT, "results_w0", "*.jsonl")) + glob.glob(os.path.join(ROOT, "results_val_w0", "*.jsonl"))):
    for line in open(path):
        line = line.strip()
        if not line.endswith("}"):
            continue
        r = json.loads(line)
        c = shlex.split(r.get("cmd", ""))
        if not c or os.path.abspath(c[0]) != MADE_BY or "--window" not in c or c[c.index("--window") + 1] != "1000000000" or r.get("error"):
            continue
        pool.append((os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path), r, c))
rng = random.Random(args.seed)
cheap = [x for x in pool if float(x[1].get("runner_wall_s", x[1].get("wall_s", 0)) or 0) <= args.max_wall]
sample = rng.sample(cheap, min(args.n, len(cheap)))
slow = sorted(pool, key=lambda x: -float(x[1].get("runner_wall_s", x[1].get("wall_s", 0)) or 0))[:args.slow]
print(f"rows of {os.path.basename(MADE_BY)} without a bound: {len(pool)}; run again with {os.path.basename(RUN_WITH)}; drawn: {len(sample)} (at most {args.max_wall:g} s each) + {len(slow)} slowest", flush=True)

bad, done, t_old, t_new = 0, 0, 0.0, 0.0
log = open(args.out, "a") if args.out else None
kinds = {}
for name, r, c in sample + slow:
    new, w = run([RUN_WITH] + c[1:])
    diff = {k: [r.get(k), v] for k, v in new.items() if not is_timing(k) and r.get(k) != v}
    missing = [k for k in r if k not in new and k not in ("trace", "run", "cmd", "runner_wall_s", "policy", "rho", "predcol", "extra", "grid", "tseed")]
    ow = float(r.get("runner_wall_s", r.get("wall_s", 0)) or 0)
    t_old += ow
    t_new += w
    done += 1
    k = r.get("run", {})
    kind = (k.get("_world", k.get("world")), c[c.index("--queue") + 1] if "--queue" in c else "?", c[c.index("--order") + 1] if "--order" in c else "?")
    kinds[kind] = kinds.get(kind, 0) + 1
    if diff:
        bad += 1
        print("DIFFERENT:", name, " ".join(c[1:]), json.dumps(diff)[:400], flush=True)
    if log:
        log.write(json.dumps(dict(file=name, cmd=" ".join(c), same=not diff, diff=diff, wall_old=ow, wall_new=w, missing=missing)) + "\n")
        log.flush()
    if ow > 60 or done % 100 == 0:
        print(f"  {done}/{len(sample) + len(slow)}  different so far {bad}  last: stored wall {ow:.1f} s, flat {w:.1f} s  ({name})", flush=True)
print(f"no bound: {done} runs, different: {bad}; summed wall of the stored runs {t_old:.0f} s, of the runs with {os.path.basename(RUN_WITH)} {t_new:.0f} s")
print("kinds (world, queue, order):", ", ".join(f"{k}: {v}" for k, v in sorted(kinds.items(), key=str)))

# bounded commands: both binaries, same output
bsel = rng.sample(cheap, min(args.bounded, len(cheap)))
bbad = 0
for name, r, c in bsel:
    cb = list(c)
    cb[cb.index("--window") + 1] = rng.choice(["3", "64", "256"])
    a, _ = run([OLD] + cb[1:])
    b, _ = run([NEW] + cb[1:])
    d = {k: [a.get(k), v] for k, v in b.items() if not is_timing(k) and a.get(k) != v}
    if d or set(a) != set(b):
        bbad += 1
        print("DIFFERENT (bounded):", " ".join(cb[1:]), json.dumps(d)[:300], flush=True)
print(f"with a scan bound: {len(bsel)} commands through both binaries, different: {bbad}")
sys.exit(1 if (bad or bbad) else 0)
