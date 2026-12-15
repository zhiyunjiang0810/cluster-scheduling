#!/usr/bin/env python3
"""fluid1 tests: (1) four-job example, (2) brute-force reference on random instances, (3) SRPT optimality.
Usage: python3 run_tests.py [--speed]"""
import csv, json, os, random, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "..", "fluid1")
POLS = [("fifo", None), ("spjf", None), ("psjf", None), ("sprpt", None), ("srpt", None), ("rr", None), ("las", None), ("prr", 0.5), ("prr", 0.25), ("prr", 1.0)]

def write_inputs(d, jobs, cap=1):
    """jobs: list of dict(submit,dur,pred,ninst,gpi)"""
    with open(os.path.join(d, "jobs.csv"), "w") as f:
        f.write("jid,submit,dur,ninst,gpi,treq,user,grp,state,orig_wait,pred\n")
        for i, j in enumerate(jobs):
            f.write(f"{i},{j['submit']},{j['dur']},{j.get('ninst',1)},{j.get('gpi',1)},-1,0,-1,1,-1,{j['pred']}\n")
    with open(os.path.join(d, "nodes.csv"), "w") as f:
        f.write("nid,type,cap,tier\n0,0,%s,0\n" % cap)

def run(d, pol, lam=None, extra=()):
    pj = os.path.join(d, "pj.csv")
    cmd = [BIN, "--jobs", os.path.join(d, "jobs.csv"), "--nodes", os.path.join(d, "nodes.csv"), "--policy", pol,
           "--pred", "pred", "--warm_frac", "0", "--perjob", pj] + list(extra)
    if lam is not None: cmd += ["--lambda", str(lam)]
    out = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    ends = [float(r["end"]) for r in csv.DictReader(open(pj))]
    return out, ends

def reference(pol, lam, sub, size, pred, dt):
    """brute-force time-stepping simulation of one unit-speed preemptive machine; returns completion times.
    Policy decisions (who runs, at what rate) are re-taken every dt, at completions and at attained-level merges (LAS);
    arrivals are seen at the next step boundary (they sit on the dt grid in the tests)."""
    n = len(sub); rem = list(size); att = [0.0] * n; end = [None] * n; done = 0
    t = 0.0; running = None; eps = 1e-9
    while done < n:
        act = [i for i in range(n) if end[i] is None and sub[i] <= t + eps]
        if not act:
            t = min(sub[i] for i in range(n) if end[i] is None); continue
        left = dt
        while left > 1e-12:
            act = [i for i in act if end[i] is None]
            if not act: break
            rate = {}; merge = float("inf")
            if pol in ("fifo", "spjf"):
                if running is None or end[running] is not None:
                    running = min(act, key=(lambda i: (sub[i], i)) if pol == "fifo" else (lambda i: (pred[i], sub[i], i)))
                rate[running] = 1.0
            elif pol in ("psjf", "sprpt", "srpt"):
                key = {"psjf": lambda i: pred[i], "sprpt": lambda i: max(0.0, pred[i] - att[i]), "srpt": lambda i: rem[i]}[pol]
                rate[min(act, key=lambda i: (round(key(i), 9), sub[i], i))] = 1.0
            elif pol == "rr":
                for i in act: rate[i] = 1.0 / len(act)
            elif pol == "prr":
                top = min(act, key=lambda i: (pred[i], sub[i], i))
                for i in act: rate[i] = (1 - lam) / len(act) + (lam if i == top else 0.0)
            elif pol == "las":
                lo = min(att[i] for i in act); grp = [i for i in act if att[i] <= lo + 1e-12]
                for i in grp: rate[i] = 1.0 / len(grp)
                nxt = [att[i] for i in act if att[i] > lo + 1e-12]
                if nxt: merge = (min(nxt) - lo) * len(grp)
            tau = min(rem[i] / r for i, r in rate.items() if r > 0)
            adv = min(tau, left, merge)
            for i, r in rate.items():
                rem[i] -= r * adv; att[i] += r * adv
            left -= adv
            for i in list(rate):
                if rem[i] <= 1e-11:
                    rem[i] = 0; end[i] = t + dt - left; done += 1
        t += dt
    return end

def test_example():
    jobs = [dict(submit=s, dur=d, pred=p) for s, d, p in [(0, 4, 3), (0, 10, 11), (1, 1, 2), (2, 3, 1)]]
    exp = {"fifo": 51, "rr": 46.0 + 1/3, "spjf": 37, "srpt": 33}
    with tempfile.TemporaryDirectory() as d:
        write_inputs(d, jobs)
        for pol, v in exp.items():
            _, ends = run(d, pol)
            assert abs(sum(ends) - v) < 1e-9, (pol, sum(ends), v)
        # scaling: machine of 4 units, jobs 2 instances x gpi 1 => work 2*dur, C=4
        write_inputs(d, [dict(submit=s, dur=2*du, pred=2*pr, ninst=2, gpi=1) for s, du, pr in [(0,4,3),(0,10,11),(1,1,2),(2,3,1)]], cap=4)
        for pol, v in exp.items():
            _, ends = run(d, pol)
            assert abs(sum(ends) - v) < 1e-9, ("scaled", pol, sum(ends), v)  # work/C = dur*... processing time equals original size
    print("test 1 ok: FIFO 51, RR 46.33, SPJF 37, SRPT 33 (also with C=4 scaling)")

def rand_instance(rng, grid):
    n = rng.randint(5, 30)
    sub = sorted(rng.randint(0, 80) * grid for _ in range(n))
    size = [rng.randint(1, 100) * grid for _ in range(n)]
    pred = [max(grid, s * rng.choice([0.3, 0.7, 1, 1, 1.5, 3]) * rng.uniform(0.8, 1.2)) for s in size]
    return [dict(submit=a, dur=b, pred=c) for a, b, c in zip(sub, size, pred)]

def test_random(N=200, dt=0.02):
    rng = random.Random(12345); worst = {}; bad = 0; viol = 0
    grid = 0.1
    with tempfile.TemporaryDirectory() as d:
        for it in range(N):
            jobs = rand_instance(rng, grid); n = len(jobs); write_inputs(d, jobs)
            sub = [j["submit"] for j in jobs]; size = [j["dur"] for j in jobs]; pred = [j["pred"] for j in jobs]
            sums = {}
            for pol, lam in POLS:
                out, ends = run(d, pol, lam)
                assert all(e >= s + z - 1e-9 for e, s, z in zip(ends, sub, size)), "job finished before it could"
                ref = reference(pol, lam, sub, size, pred, dt)
                diff = abs(sum(ends) - sum(ref)); tol = n * 3 * dt + 1e-6
                name = pol if lam is None else f"{pol}{lam}"
                worst[name] = max(worst.get(name, 0), diff / (n * dt))
                if diff > tol: bad += 1; print("MISMATCH", it, name, sum(ends), sum(ref), tol)
                sums[name] = sum(ends)
            for k, v in sums.items():
                if v < sums["srpt"] - 1e-7 * max(1, sums["srpt"]): viol += 1; print("SRPT beaten", it, k, v, sums["srpt"])
    assert bad == 0, f"{bad} reference mismatches"
    assert viol == 0, "SRPT not minimal"
    print(f"test 2 ok: {N} instances x {len(POLS)} policies match reference (tol 3*n*dt, dt={dt}); worst |diff|/(n*dt) per policy:",
          {k: round(v, 3) for k, v in worst.items()})
    print(f"test 3 ok: SRPT minimal total completion time on all {N} instances")

def test_options():
    # --rho / --load / --split / --noise sanity
    rng = random.Random(7); jobs = rand_instance(rng, 0.1)
    with tempfile.TemporaryDirectory() as d:
        write_inputs(d, jobs)
        o, _ = run(d, "fifo", extra=["--rho", "0.8"]); assert abs(o["applied_load"] - 0.8) < 1e-9, o
        o2, _ = run(d, "fifo", extra=["--load", "2"]); assert abs(o2["applied_load"] / o2["natural_load"] - 2) < 1e-9
        o3, _ = run(d, "spjf", extra=["--noise", "1", "--noise_mode", "under", "--seed", "3"]); assert o3["n"] == len(jobs)
        o4, _ = run(d, "las", extra=["--noise", "0"]); assert o4["util"] <= 1 + 1e-9
    print("test 4 ok: --rho/--load/--noise/--seed options")

def speed(n=1_000_000):
    import numpy as np
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        ninst = rng.choice([1, 1, 1, 2, 4, 8], n); gpi = rng.choice([100, 100, 100, 50, 25], n)
        dur = np.exp(rng.normal(6, 1.8, n)); sub = np.sort(rng.uniform(0, 1e7, n)); pred = dur * np.exp(rng.normal(0, 0.5, n))
        with open(os.path.join(d, "jobs.csv"), "w") as f:
            f.write("jid,submit,dur,ninst,gpi,treq,user,grp,state,orig_wait,split,pred\n")
            for i in range(n): f.write(f"{i},{sub[i]:.3f},{dur[i]:.3f},{ninst[i]},{gpi[i]},-1,0,-1,1,-1,1,{pred[i]:.3f}\n")
        with open(os.path.join(d, "nodes.csv"), "w") as f:
            f.write("nid,type,cap,tier\n" + "".join(f"{i},0,800,0\n" for i in range(2000)))
        for pol, lam in POLS[:8]:
            t = time.time(); cmd = [BIN, "--jobs", d + "/jobs.csv", "--nodes", d + "/nodes.csv", "--policy", pol, "--pred", "pred", "--split", "1", "--rho", "0.9"]
            if lam: cmd += ["--lambda", str(lam)]
            o = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
            print(f"{pol:6s} n={o['n_selected']} total {time.time()-t:.2f}s (sim wall_s {o['wall_s']:.2f}) mean_jct={o['mean_jct']:.1f}")

if __name__ == "__main__":
    if not os.path.exists(BIN): subprocess.run([os.path.join(HERE, "..", "build.sh")], check=True)
    test_example(); test_random(); test_options()
    if "--speed" in sys.argv: speed()
