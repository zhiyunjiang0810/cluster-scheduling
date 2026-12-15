#!/usr/bin/env python3
"""Tests of psim.

1. Random small instances with integer times: psim against the independent reference (ref.py); every job's
   completion time, first start and number of preemptions must be equal.
2. Hand-computed cases.
3. (--traces) Non-preemptive mode against src/sim2/clustersim --world pooled on the real traces.

usage: python3 run_tests.py [--n 300] [--traces]
"""
import csv, json, os, random, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PSIM = os.path.join(HERE, "..", "psim")
sys.path.insert(0, HERE)
import ref                                                    # noqa: E402


def write_instance(d, jobs, cap):
    with open(os.path.join(d, "jobs.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["jid", "submit", "dur", "ninst", "gpi", "treq", "split", "p"])
        for k, j in enumerate(jobs):
            w.writerow([k, j["submit"], j["dur"], j["ninst"], j["gpi"], -1, 1, j["phat"]])
    with open(os.path.join(d, "nodes.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["nid", "type", "cap", "tier"])
        for k, c in enumerate(cap):
            w.writerow([k, 0, c, 0])


def run_psim(d, **kw):
    pj = os.path.join(d, "perjob.csv")
    cmd = [PSIM, "--jobs", os.path.join(d, "jobs.csv"), "--nodes", os.path.join(d, "nodes.csv"), "--pred", "p", "--split", "1",
           "--warm_frac", "0", "--perjob", pj]
    for k, v in kw.items():
        cmd += ["--" + k, str(v)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    out = json.loads(p.stdout.strip().splitlines()[-1])
    rows = list(csv.DictReader(open(pj)))
    return out, [(float(r["end"]), int(r["npre"]), float(r["first"])) for r in rows]


def random_instance(rng):
    ngpu = rng.choice([2, 4, 8, 16])
    cap = [100 * ngpu]
    n = rng.randint(5, 70)
    jobs = []; t = 0
    for _ in range(n):
        t += rng.choice([0, 0, 1, 3, 10, 40, 200])
        dur = rng.choice([1, 2, 5, 20, 60, 300, 900, 2500])
        if rng.random() < 0.5: dur = rng.randint(1, 3000)
        g = rng.choice([1, 1, 1, 2, 4, 8]); g = min(g, ngpu)
        ninst = 1 if rng.random() < 0.8 else rng.randint(1, max(1, ngpu // g))
        phat = max(1, int(round(dur * rng.choice([0.1, 0.5, 1, 1, 2, 10]))))
        jobs.append(dict(submit=float(t), dur=float(dur), ninst=ninst, gpi=100 * g, phat=float(phat), dem=100 * g * ninst))
    return jobs, cap


def test_random(N, seed=1):
    rng = random.Random(seed); bad = 0; nrun = 0; npre_tot = [0]; nwait = 0
    for it in range(N):
        jobs, cap = random_instance(rng)
        order = rng.choice(["fifo", "size", "sprpt", "srpt", "las", "rr", "prr", "plas", "mlp", "mlp", "sprptd", "minr", "lasb", "lasb", "pmlf", "pmlf", "pmlp", "pmlp"])
        kw = dict(order=order, metric=rng.choice(["dur", "work"]), queue=rng.choice(["greedy", "greedy", "strict"]),
                  preempt=1, delta=rng.choice([0, 0, 7, 120]), quantum=rng.choice([13, 50, 600]), **{"lambda": rng.choice([0, 0.25, 0.5, 1])})
        if kw["delta"] >= kw["quantum"]:
            kw["quantum"] = 600
        kw["window"] = rng.choice([0, 1, 2, 5, 256, 256, 1000000000])
        kw["level0"] = rng.choice([50, 600]); kw["levelbase"] = rng.choice([2, 4])
        kw["beta"] = rng.choice([0, 0.25, 0.5, 1]); kw["repredict"] = rng.choice(["floor", "double"]); kw["within"] = rng.choice(["pred", "fifo", "start", "size", "dbl"]); kw["discount"] = rng.choice([1, 1, 2, 8]); kw["maxlevel"] = rng.choice([1e18, 1e18, 1, 2])
        if order in ("fifo", "size") and rng.random() < 0.5:
            kw["preempt"] = 0
        with tempfile.TemporaryDirectory() as d:
            write_instance(d, jobs, cap)
            out, got = run_psim(d, **kw)
        exp, nrounds = ref.simulate(jobs, float(sum(cap)), kw["order"], kw["metric"], kw["queue"], kw["preempt"], float(kw["delta"]), float(kw["quantum"]), float(kw["lambda"]), kw["window"], float(kw["level0"]), float(kw["levelbase"]), float(kw["beta"]), kw["repredict"], kw["within"], float(kw["discount"]), float(kw["maxlevel"]))
        nrun += 1; npre_tot[0] += sum(g[1] for g in got); nwait += sum(1 for g, j in zip(got, jobs) if g[2] > j["submit"])
        if got != [(e, p, f) for e, p, f in exp] or out["n_rounds"] != nrounds:
            bad += 1
            npre_tot[0] += 0
            if bad <= 5:
                k = next((i for i in range(len(got)) if got[i] != tuple(exp[i])), None)
                print("MISMATCH", it, kw, "n", len(jobs), "cap", cap, "first differing job", k, None if k is None else (got[k], exp[k]), "rounds", out["n_rounds"], nrounds)
    print("random instances: %d run, %d mismatches (%d preemptions and %d delayed starts exercised)" % (nrun, bad, npre_tot[0], nwait))
    return bad


def test_hand():
    bad = 0

    def check(name, jobs, cap, exp_end, **kw):
        nonlocal bad
        for j in jobs:
            j.setdefault("ninst", 1); j.setdefault("phat", j["dur"]); j["dem"] = j["gpi"] * j["ninst"]
        with tempfile.TemporaryDirectory() as d:
            write_instance(d, jobs, cap)
            out, got = run_psim(d, **kw)
        ends = [g[0] for g in got]
        ok = ends == exp_end
        bad += not ok
        print("ok  " if ok else "FAIL", name, ends, "expected", exp_end)
    # one GPU, round every 10 s, no resume cost.  A (100 s) at 0, B (5 s) at 3.
    two = lambda: [dict(submit=0.0, dur=100.0, gpi=100), dict(submit=3.0, dur=5.0, gpi=100)]
    # SRPT: at the round at t=10 B (5) outranks A (90 left): B runs 10-15, A resumes at 15 and ends at 105.
    check("srpt, round 10, delta 0", two(), [100], [105.0, 15.0], order="srpt", quantum=10, delta=0)
    # with a resume cost of 4 s A pays it once: 15 + 4 + 90 = 109.
    check("srpt, round 10, delta 4", two(), [100], [109.0, 15.0], order="srpt", quantum=10, delta=4)
    # no preemption: B waits for A.
    check("fifo, no preemption", two(), [100], [100.0, 105.0], order="fifo", preempt=0)
    # LAS: at t=10 B (0 attained) outranks A (10): B 10-15; A back at 15, ends 105.
    check("las, round 10", two(), [100], [105.0, 15.0], order="las", quantum=10, delta=0)
    # RR, two 30 s jobs on one GPU, round 10: A 0-10, B 10-20, A 20-30, B 30-40, A 40-50 (done), B 50-60.
    rr2 = [dict(submit=0.0, dur=30.0, gpi=100), dict(submit=0.0, dur=30.0, gpi=100)]
    check("rr, round 10, delta 0", rr2, [100], [50.0, 60.0], order="rr", quantum=10, delta=0)
    # RR with resume cost 2: A 0-10 | B 10-20 | A 20-30 (2 s cost, 8 s work, 18 done) | B 30-40 (18 done) | A 40-50 (26) |
    # B 50-60 (26) | A 60-70: cost to 62, needs 4 more: ends 66 | B starts at 66 (fill): cost to 68, needs 4: ends 72.
    check("rr, round 10, delta 2", [dict(j) for j in rr2], [100], [66.0, 72.0], order="rr", quantum=10, delta=2)
    # two GPUs; B and C need one GPU for 50 s and arrive first; A needs both for 19 s and arrives at 1.  SRPT-work at the round t=10:
    # A (work 2 x 19 = 38) outranks B and C (1 x 40 left each): both stop, A runs 10-29, B and C resume 29-69.
    three = lambda da: [dict(submit=0.0, dur=50.0, gpi=100), dict(submit=0.0, dur=50.0, gpi=100), dict(submit=1.0, dur=da, gpi=200)]
    check("srpt work, 2 GPUs", three(19.0), [200], [69.0, 69.0, 29.0], order="srpt", metric="work", quantum=10, delta=0)
    # with 20 s A's work (40) ties with B and C; ties go to the earlier submit, so A waits until both end at 50.
    check("srpt work, 2 GPUs, tie", three(20.0), [200], [50.0, 50.0, 70.0], order="srpt", metric="work", quantum=10, delta=0)
    # by duration A (20 s) outranks B and C (40 s left) outright: A runs 10-30, B and C resume 30-70.
    check("srpt dur, 2 GPUs", three(20.0), [200], [70.0, 70.0, 30.0], order="srpt", metric="dur", quantum=10, delta=0)
    # PRR, lambda 0.5, 2 GPUs, round 10: budget 1 GPU for the predicted-size order.  A (60 s), B (40 s), C (20 s), one GPU each, at 0.
    # t=0 fill: first pass takes C (smallest; budget 1 GPU); second pass by submit takes A.  B waits.
    # t=10 round: first pass C again (kept); second pass: waiting B first, then running A (does not fit): A stops (50 left), B starts.
    # t=20: C ends (20 s) at 20; fill at 20: first pass smallest waiting is A (budget free): A resumes (first-pass job), 50 left -> ends 70.
    # t=20 is also a round time but nobody waited just before 20?  A was waiting: the round at 20 is due.  Round: first pass by size:
    #   B (40) outranks A (60): B takes the budget; second pass: waiting A fits (1 GPU free): A starts.  B ends at 10+40=50, A at 20+50=70.
    prr = [dict(submit=0.0, dur=60.0, gpi=100), dict(submit=0.0, dur=40.0, gpi=100), dict(submit=0.0, dur=20.0, gpi=100)]
    check("prr 0.5, 2 GPUs", prr, [200], [70.0, 50.0, 20.0], order="prr", quantum=10, delta=0, **{"lambda": 0.5})
    # PMLF (queue = level of max(predicted size, service received); levels [0,10), [10,20), [20,40), ...; first in first out in a queue).
    # One GPU, round 10.  A: 50 s, predicted 5 (queue 0).  B: 12 s, predicted 12 (queue 1, joined at 0).
    # t=0: A (queue 0) starts.  t=10: A has received 10 s and joins the end of queue 1 at t=10, behind B: A stops, B runs 10-22.
    # t=20: B (queue 1, joined 0) stays ahead of A (joined 10).  t=22: B ends, A resumes with 40 s left and ends at 62.
    pm = [dict(submit=0.0, dur=50.0, phat=5.0, gpi=100), dict(submit=0.0, dur=12.0, phat=12.0, gpi=100)]
    check("pmlf, level0 10, base 2", pm, [100], [62.0, 22.0], order="pmlf", quantum=10, delta=0, level0=10, levelbase=2)
    # the same two jobs under LAS: t=10 B (0 s) outranks A (10 s): B 10-20; t=20 tie at 10 s, earlier index A: A 20-30, B waits;
    # t=30 B (10) outranks A (20): B 30-32 (done); A resumes at 32 with 30 s left: ends 62.  (Different schedule, B ends at 32.)
    check("las on the pmlf instance", [dict(j) for j in pm], [100], [62.0, 32.0], order="las", quantum=10, delta=0)
    # Two queues with the bound at 20 s (levelbase huge), order by first start inside a queue, no prediction used.
    # One GPU, round 10.  A (30 s) at 0, B (30 s) at 1, C (5 s) at 2.
    # t=10: A (queue 0, started) stays ahead of B and C (not started).  t=20: A has 20 s and drops to queue 1: B starts.
    # t=30: B continues.  t=40: B drops to queue 1: C runs 40-45.  t=45: A (first start 0) resumes with 10 s left: ends 55.
    # t=50: A stays ahead of B (first start 20).  t=55: B resumes with 10 s left: ends 65.
    tq = lambda: [dict(submit=0.0, dur=30.0, gpi=100), dict(submit=1.0, dur=30.0, gpi=100), dict(submit=2.0, dur=5.0, gpi=100)]
    check("two queues, by first start", tq(), [100], [55.0, 65.0, 45.0], order="mlp", within="start", quantum=10, delta=0, level0=20, levelbase=1e9)
    # Order by first start against order by submit time.  Two GPUs, round 10, one queue (bound 1000 s).
    # A (1 GPU, 25 s) at 0; B (2 GPUs, 100 s) at 1; C (1 GPU, 100 s) at 2.  C starts at 2 beside A (B does not fit).  A ends at 25.
    # by first start: at t=30 C (started) is ahead of B: C keeps its GPU to 102, B runs 102-202.
    # by submit time: at t=30 B (submitted first) takes both GPUs: C stops with 72 s left, B runs 30-130, C resumes 130-202.
    sk = lambda: [dict(submit=0.0, dur=25.0, gpi=100), dict(submit=1.0, dur=100.0, gpi=200), dict(submit=2.0, dur=100.0, gpi=100)]
    check("one queue, by first start", sk(), [200], [25.0, 202.0, 102.0], order="mlp", within="start", quantum=10, delta=0, level0=1000, levelbase=2)
    check("one queue, by submit time", sk(), [200], [25.0, 130.0, 202.0], order="mlp", within="fifo", quantum=10, delta=0, level0=1000, levelbase=2)
    # pmlp: level of max(predicted size / discount, service received), predicted remaining size inside a level.  Levels [0,10), [10,20), [20,40).
    # One GPU, round 10.  A: 30 s, predicted 30.  B: 30 s, predicted 8.
    # discount 1: A starts in level 2, B in level 0.  B runs first; at t=10 B is in level 1, at t=20 in level 2 with predicted remaining 0 (A: 30):
    # B keeps the GPU to 30, A runs 30-60.
    pp = lambda: [dict(submit=0.0, dur=30.0, phat=30.0, gpi=100), dict(submit=0.0, dur=30.0, phat=8.0, gpi=100)]
    check("pmlp, discount 1", pp(), [100], [60.0, 30.0], order="pmlp", quantum=10, delta=0, level0=10, levelbase=2, discount=1)
    # discount 4: both start in level 0 (7.5 and 2); B first (predicted remaining 8 < 30).  t=10: B in level 1, A (level 0) runs.
    # t=20: both in level 1, B first (predicted remaining 0).  t=30: B in level 2, A runs.  t=40: both in level 2, B first: B ends at 50, A at 60.
    check("pmlp, discount 4", pp(), [100], [60.0, 50.0], order="pmlp", quantum=10, delta=0, level0=10, levelbase=2, discount=4)
    # a cap on the levels: with levels [0,20), [20,40), [40,...) and at most two levels (maxlevel 1) the two-queue case above is reproduced
    check("two queues by a cap on the levels", tq(), [100], [55.0, 65.0, 45.0], order="mlp", within="start", quantum=10, delta=0, level0=20, levelbase=2, maxlevel=1)
    return bad


def test_traces():
    """Non-preemptive psim against clustersim --world pooled on the eight traces (offered load 0.85, LightGBM)."""
    CS = os.path.join(ROOT, "src", "sim2", "clustersim"); bad = 0
    cases = [("fifo", "dur", "strict", ["--order", "fifo", "--queue", "strict"]),
             ("size", "dur", "strict", ["--order", "spjf", "--queue", "strict"]),
             ("size", "work", "strict", ["--order", "swf", "--queue", "strict"]),
             ("fifo", "dur", "greedy", ["--order", "fifo", "--queue", "greedy"]),
             ("size", "work", "greedy", ["--order", "swf", "--queue", "greedy"]),
             ("fifo", "dur", "greedy", ["--order", "fifo", "--queue", "greedy", "--window", "1000000000"]),
             ("size", "work", "greedy", ["--order", "swf", "--queue", "greedy", "--window", "1000000000"])]
    for tr in ["philly", "helios_venus", "helios_earth", "helios_saturn", "helios_uranus", "acme_seren", "acme_kalos", "pai"]:
        base = ["--jobs", f"{ROOT}/data/unified/{tr}/jobs.csv", "--nodes", f"{ROOT}/data/unified/{tr}/nodes.csv", "--pred", "p_lgbm", "--split", "1",
                "--warm_frac", "0.1", "--rho", "0.85"]
        for order, metric, queue, cs in cases:
            win = ["--window", cs[cs.index("--window") + 1]] if "--window" in cs else []
            a = json.loads(subprocess.run([PSIM] + base + ["--order", order, "--metric", metric, "--queue", queue, "--preempt", "0"] + win,
                                          capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
            b = json.loads(subprocess.run([CS] + base + ["--world", "pooled", "--place", "pack", "--repredict", "none"] + cs,
                                          capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
            same = all(abs(a[k] - b[k]) <= 1e-9 * max(1.0, abs(b[k])) for k in ("wait_mean", "jct_mean", "wait_p99", "n", "bsld_mean"))
            bad += not same
            print("ok  " if same else "FAIL", tr, order, metric, queue, "window", (win or ["", "256"])[1], "wait %.6f vs %.6f, n %d vs %d, %.1f s vs %.1f s" % (a["wait_mean"], b["wait_mean"], a["n"], b["n"], a["wall_s"], b["wall_s"]), flush=True)
    return bad


if __name__ == "__main__":
    N = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 300
    bad = test_hand() + test_random(N)
    if "--traces" in sys.argv:
        bad += test_traces()
    print("ALL PASS" if bad == 0 else "%d FAILURES" % bad)
    sys.exit(1 if bad else 0)
