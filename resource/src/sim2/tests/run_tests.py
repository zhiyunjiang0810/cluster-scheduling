#!/usr/bin/env python3
"""Test driver for clustersim v2.
usage: python3 tests/run_tests.py [--quick]"""
import itertools, json, math, os, random, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(os.path.dirname(HERE), "clustersim")
sys.path.insert(0, HERE)
import checker  # noqa: E402

TMP = tempfile.mkdtemp(prefix="clustersim_tests_")
results = []


def ok(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def write(path, header, rows):
    with open(path, "w") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")


def run(cfg, perjob=True, placement=True, shadow=False):
    tag = f"r{len(os.listdir(TMP))}"
    args = [SIM]
    for k, v in cfg.items():
        if k in ("noise",) and v == 0:
            continue
        if v is None:
            continue
        if k == "beta" and v == math.inf:
            v = "inf"
        args += [f"--{k}", str(v)]
    files = {}
    if perjob:
        files["perjob"] = os.path.join(TMP, tag + "_pj.csv"); args += ["--perjob", files["perjob"]]
    if placement:
        files["placement"] = os.path.join(TMP, tag + "_pl.csv"); args += ["--placement", files["placement"]]
    if shadow:
        files["shadow"] = os.path.join(TMP, tag + "_sh.csv"); args += ["--shadow", files["shadow"]]
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"clustersim failed: {' '.join(args)}\n{p.stderr}")
    return json.loads(p.stdout), files


def perjob(path):
    return {int(r["jid"]): r for r in checker.read_csv(path)}


# ------------------------------------------------------------------ (a) toy cluster
def test_toy():
    d = os.path.join(TMP, "toy"); os.makedirs(d)
    write(f"{d}/jobs.csv", "jid,submit,dur,ninst,gpi,treq,user,grp,state,orig_wait",
          [(0, 0, 3600, 1, 100, -1, 0, -1, 1, -1), (1, 0, 3600, 1, 100, -1, 0, -1, 1, -1),
           (2, 0, 5400, 1, 200, -1, 0, -1, 1, -1)])
    write(f"{d}/nodes.csv", "nid,type,cap,tier", [(0, 0, 200, 0), (1, 0, 200, 0)])
    for place, want in [("spread", 16200), ("pack", 12600)]:
        cfg = dict(jobs=f"{d}/jobs.csv", nodes=f"{d}/nodes.csv", world="nodes", pred="oracle", order="spjf",
                   queue="strict", place=place, repredict="none", warm_frac=0)
        js, f = run(cfg)
        pj = perjob(f["perjob"])
        tot = sum(float(r["end"]) - float(r["submit"]) for r in pj.values())
        checker.check_run(cfg, js, f["perjob"], f["placement"])
        ok(f"(a) toy nodes+{place}: completion sum {tot:g} == {want}", abs(tot - want) < 1e-9)
        ok(f"(a) toy nodes+{place}: JSON jct_mean*3 == {want}", abs(js["jct_mean"] * 3 - want) < 1e-6)
    ok("(s5) empty duration class d1 prints null, d2_n == 3", js["d1_n"] == 0 and js["d1_wait_mean"] is None
       and js["d1_bsld_mean"] is None and js["d2_n"] == 3 and js["w1_n"] == 2 and js["w2_n"] == 1)


# ------------------------------------------------------------------ (b) pooled hand-checked
def test_pooled_hand():
    d = os.path.join(TMP, "hand"); os.makedirs(d)
    write(f"{d}/jobs.csv", "jid,submit,dur,ninst,gpi,treq,user,grp,state,orig_wait",
          [(0, 0, 10, 2, 150, -1, 0, -1, 1, -1),   # 300 of 400
           (1, 1, 5, 1, 200, -1, 0, -1, 1, -1),
           (2, 2, 3, 1, 100, -1, 0, -1, 1, -1),
           (3, 3, 4, 2, 200, -1, 0, -1, 1, -1),    # whole capacity
           (4, 4, 1, 1, 50, -1, 0, -1, 1, -1)])
    write(f"{d}/nodes.csv", "nid,type,cap,tier", [(0, 0, 200, 0), (1, 0, 200, 0)])
    base = dict(jobs=f"{d}/jobs.csv", nodes=f"{d}/nodes.csv", pred="oracle", order="fifo",
                place="first", repredict="none", warm_frac=0)
    expect = {
        ("pooled", "strict"): {0: (0, 10), 1: (10, 15), 2: (10, 13), 3: (15, 19), 4: (19, 20)},
        ("pooled", "greedy"): {0: (0, 10), 1: (10, 15), 2: (2, 5), 3: (15, 19), 4: (5, 6)},
        ("pooled", "easy"): {0: (0, 10), 1: (10, 15), 2: (2, 5), 3: (15, 19), 4: (5, 6)},
        ("serial", "strict"): {0: (0, 7.5), 1: (7.5, 10), 2: (10, 10.75), 3: (10.75, 14.75), 4: (14.75, 14.875)},
    }
    for (world, q), exp in expect.items():
        cfg = dict(base, world=world, queue=q)
        js, f = run(cfg)
        pj = perjob(f["perjob"])
        got = {k: (float(r["start"]), float(r["end"])) for k, r in pj.items()}
        checker.check_run(cfg, js, f["perjob"], f["placement"])
        ok(f"(b) {world} FIFO-{q} hand-checked schedule", got == exp, "" if got == exp else f"got {got}")
    # mean JCT for pooled strict: (10+14+11+16+16)/5
    js, _ = run(dict(base, world="pooled", queue="strict"))
    ok("(b) pooled FIFO-strict mean JCT == 13.4", abs(js["jct_mean"] - 13.4) < 1e-9)


# ------------------------------------------------------------------ random instances
def gen_instance(d, seed, n=200, nn=8, types=True, rho=1.1, discrete=False):
    rng = random.Random(seed)
    os.makedirs(d, exist_ok=True)
    nodes = []
    for i in range(nn):
        t = (i % 3) if types else 0
        cap = 400 if (types and t == 2) else 800
        nodes.append((i, t, cap, t))
    write(f"{d}/nodes.csv", "nid,type,cap,tier", nodes)
    C = sum(x[2] for x in nodes)
    rows = []
    for i in range(n):
        g = rng.choice([25, 50, 100, 100, 200, 400, 800])
        k = rng.choice([1, 1, 1, 2, 3, 4]) if g >= 200 else 1
        dur = math.exp(rng.gauss(math.log(300), 1.5))
        if discrete:
            dur = float(rng.choice([60, 120, 300, 600]))
        treq = rng.choice([-1, -1, -1, 0, 1, 2]) if types else -1
        if treq == 2 and g > 400:
            treq = 1
        if rng.random() < 0.02:
            g = 1600 if not discrete else g   # some infeasible jobs (unit larger than any node)
        rows.append([g, k, dur, treq])
    work = sum(g * k * dur for g, k, dur, _ in rows)
    span = work / (rho * C)
    subs = sorted(rng.random() * span for _ in range(n))
    if discrete:
        subs = sorted(float(int(s / 120) * 120) for s in subs)
    subs = [s - subs[0] for s in subs]
    out = []
    for i, ((g, k, dur, treq), s) in enumerate(zip(rows, subs)):
        p_l = dur * math.exp(rng.gauss(0, 0.7))
        p_h = dur * math.exp(rng.gauss(-0.3, 1.2))
        out.append((i, round(s, 3), round(dur, 3), k, g, treq, rng.randrange(10), -1, 1, -1,
                    round(p_h, 3), round(p_l, 3), int(i >= n * 0.4), rng.random()))
    write(f"{d}/jobs.csv", "jid,submit,dur,ninst,gpi,treq,user,grp,state,orig_wait,p_hist,p_lgbm,split,extra", out)
    return f"{d}/jobs.csv", f"{d}/nodes.csv"


def test_invariants(quick):
    worlds = ["serial", "pooled", "nodes", "typed"]
    orders = [("fifo", "dur", 1), ("spjf", "dur", 1), ("swf", "dur", 1), ("boost", "work", 4),
              ("boost", "dur", math.inf), ("vsrpt", "dur", 1), ("vsrpt-wc", "dur", 1)]
    queues = ["strict", "greedy", "easy"]
    places = ["pack", "spread", "first", "align"]
    ninst = 3 if quick else 8
    nrun = nfail = 0
    sh_tot = {}
    fifo_ok = True
    first_fail = ""
    for s in range(ninst):
        d = os.path.join(TMP, f"rand{s}")
        jobs, nodes = gen_instance(d, 1000 + s, n=120 if quick else 200, nn=6 + s % 5, discrete=(s % 3 == 2),
                                   rho=[0.8, 1.1, 1.5][s % 3])
        rng = random.Random(s)
        combos = list(itertools.product(worlds, orders, queues, places))
        if quick:
            combos = rng.sample(combos, 60)
        for world, (order, metric, beta), q, place in combos:
            pred = rng.choice(["oracle", "oracle", "p_lgbm", "p_hist"])
            rep = rng.choice(["none", "double"])
            vmode = "wc" if order == "vsrpt-wc" else "paper"
            cfg = dict(jobs=jobs, nodes=nodes, world=world, pred=pred, order=order.split("-")[0], vsrpt=vmode,
                       metric=metric, beta=beta,
                       queue=q, place=place, repredict=rep, typepref=rng.choice(["low", "any"]),
                       window=rng.choice([4, 256]), warm_frac=0.1, load=rng.choice([1.0, 1.3]),
                       easy=rng.choice(["agg", "node"]), pscale=rng.choice([1.0, 1.0, 1.0, 0.25, 3.0]))
            if q == "greedy" and world in ("pooled", "serial") and rng.random() < 0.5:
                cfg["window"] = 100000
            if rng.random() < 0.2:
                cfg["split"] = 1
            want_shadow = (q == "easy" and pred == "oracle" and cfg["pscale"] == 1.0)
            try:
                js, f = run(cfg, shadow=want_shadow)
                info = checker.check_run(cfg, js, f["perjob"], f.get("placement"), f.get("shadow"))
                if "shadow_checked" in info:
                    a = sh_tot.setdefault((world, cfg["easy"]), [0, 0])
                    a[0] += info["shadow_checked"]; a[1] += info["shadow_violations"]
                if order == "fifo" and q == "strict":
                    pj = sorted(perjob(f["perjob"]).values(), key=lambda r: (float(r["submit"]), int(r["jid"])))
                    st = [float(r["start"]) for r in pj]
                    if any(b < a - 1e-9 for a, b in zip(st, st[1:])):
                        fifo_ok = False
            except Exception as e:  # noqa
                nfail += 1
                if not first_fail:
                    first_fail = f"{cfg}: {e}"
            nrun += 1
    ok(f"(c) invariants on {nrun} random runs (capacity per node and total, exact durations, no start before "
       f"submit, type eligibility, keys, strict order, metrics recomputed)", nfail == 0,
       f"{nfail} failed; first: {first_fail[:600]}" if nfail else "")
    ok("(c) FIFO-strict start order equals arrival order", fifo_ok)
    for w in ("pooled", "serial"):
        c = sum(sh_tot.get((w, m), [0, 0])[0] for m in ("agg", "node"))
        v = sum(sh_tot.get((w, m), [0, 0])[1] for m in ("agg", "node"))
        ok(f"(c) easy+oracle ({w}): head never starts after first shadow time ({c} heads checked)", c > 0 and v == 0,
           f"{v} violations")
    for w in ("nodes", "typed"):
        c, v = sh_tot.get((w, "node"), [0, 0])
        ok(f"(s2) easy node+oracle ({w}, random configs): no head starts after its first shadow time unless "
           f"overtaken ({c} heads)", c > 0 and v == 0, f"{v} violations")
        c, v = sh_tot.get((w, "agg"), [0, 0])
        print(f"INFO easy agg+oracle ({w}, random configs): {v}/{c} heads started after their first shadow time")


# ------------------------------------------------------------------ extras
def test_extras():
    d = os.path.join(TMP, "extra")
    jobs, nodes = gen_instance(d, 77, n=250, nn=9, rho=1.2)
    base = dict(jobs=jobs, nodes=nodes, world="nodes", pred="p_lgbm", order="spjf", queue="greedy",
                place="pack", repredict="none", warm_frac=0.1)
    # determinism and noise
    a, fa = run(dict(base, noise=1.0, noise_mode="sym", seed=3))
    b, fb = run(dict(base, noise=1.0, noise_mode="sym", seed=3))
    c, fc = run(dict(base, noise=1.0, noise_mode="sym", seed=4))
    same = open(fa["perjob"]).read() == open(fb["perjob"]).read()
    diff = open(fa["perjob"]).read() != open(fc["perjob"]).read()
    ok("deterministic given --seed; different seed changes the schedule", same and diff)
    # noise modes: under => key <= phat, over => key >= phat (spjf key == phat)
    _, fu = run(dict(base, noise=1.0, noise_mode="under", seed=1))
    _, fo = run(dict(base, noise=1.0, noise_mode="over", seed=1))
    nod, jl = checker.load_inputs(jobs, nodes, "p_lgbm")
    ph = {j["jid"]: j["phat"] for j in jl}
    ku = perjob(fu["perjob"]); ko = perjob(fo["perjob"])
    ok("noise under/over only shrink/grow predictions",
       all(float(r["key"]) <= ph[k] * (1 + 1e-12) for k, r in ku.items()) and
       all(float(r["key"]) >= ph[k] * (1 - 1e-12) for k, r in ko.items()))
    # boost beta=inf == pure size order
    for metric, ref in [("dur", "spjf"), ("work", "swf")]:
        for q in ("strict", "easy"):
            _, f1 = run(dict(base, order="boost", metric=metric, beta=math.inf, queue=q))
            _, f2 = run(dict(base, order=ref, queue=q))
            s1 = {k: (r["start"], r["end"]) for k, r in perjob(f1["perjob"]).items()}
            s2 = {k: (r["start"], r["end"]) for k, r in perjob(f2["perjob"]).items()}
            ok(f"boost metric={metric} beta=inf schedules exactly like {ref} ({q})", s1 == s2)
    # boost beta=0 == fifo
    _, f1 = run(dict(base, order="boost", beta=0, queue="strict"))
    _, f2 = run(dict(base, order="fifo", queue="strict"))
    ok("boost beta=0 schedules exactly like fifo",
       {k: r["start"] for k, r in perjob(f1["perjob"]).items()} == {k: r["start"] for k, r in perjob(f2["perjob"]).items()})
    # --split
    cfg = dict(base, split=1)
    js, f = run(cfg)
    checker.check_run(cfg, js, f["perjob"], f["placement"])
    ok("--split 1 keeps only split==1 rows", js["n_selected"] == sum(1 for j in checker.read_csv(jobs) if j["split"] == "1"))
    # --rho
    cfg = dict(base, rho=0.7)
    js, f = run(cfg)
    checker.check_run(cfg, js, f["perjob"], f["placement"])
    ok("--rho rescales arrivals to the requested offered load", abs(js["rho_applied"] - 0.7) < 1e-9,
       f"natural {js['rho_natural']:.3f}")
    # repredict double changes easy decisions under underestimates but keeps invariants
    for rep in ("none", "double"):
        cfg = dict(base, queue="easy", noise=1.5, noise_mode="under", seed=2, repredict=rep)
        js, f = run(cfg)
        checker.check_run(cfg, js, f["perjob"], f["placement"])
    ok("easy with heavy underestimates runs and satisfies invariants for both repredict modes", True)
    # vsrpt: virtual finish times match an independent SRPT computation (checked in check_run)
    for world in ("serial", "pooled", "typed"):
        cfg = dict(base, order="vsrpt", world=world, queue="greedy", pred="p_lgbm")
        js, f = run(cfg)
        checker.check_run(cfg, js, f["perjob"], f["placement"])
    ok("vsrpt: virtual SRPT finish times match independent recomputation; no job starts before it", True)
    # serial world: one job at a time
    cfg = dict(base, world="serial", queue="easy")
    js, f = run(cfg)
    rows = sorted(perjob(f["perjob"]).values(), key=lambda r: float(r["start"]))
    ok("serial world runs one job at a time",
       all(float(b["start"]) >= float(a["end"]) - 1e-6 for a, b in zip(rows, rows[1:])))
    # typed world: typepref low puts any-type jobs on lowest tier when free (first job on empty cluster)
    cfg = dict(base, world="typed", typepref="low", order="fifo", queue="strict")
    js, f = run(cfg)
    checker.check_run(cfg, js, f["perjob"], f["placement"])
    pl = checker.read_csv(f["placement"])
    nt = {int(r["nid"]): int(r["type"]) for r in checker.read_csv(nodes)}
    first_any = next(j for j in checker.load_inputs(jobs, nodes)[1] if j["treq"] == -1 and checker.feasible(j, nod))
    units = [int(r["nid"]) for r in pl if int(r["jid"]) == first_any["jid"]]
    ok("typepref low: first any-type job lands on tier-0 nodes", all(nt[u] == 0 for u in units))


def test_shadow_uniform_units():
    """In the nodes world with one unit size that divides every node, per-node fit equals aggregate fit,
    so EASY's guarantee must hold exactly there too."""
    d = os.path.join(TMP, "uniform"); os.makedirs(d)
    rng = random.Random(5)
    write(f"{d}/nodes.csv", "nid,type,cap,tier", [(i, 0, 800, 0) for i in range(5)])
    rows = []
    t = 0.0
    for i in range(300):
        t += rng.expovariate(1 / 40.0)
        rows.append((i, round(t, 3), round(math.exp(rng.gauss(5, 1.3)), 3), rng.choice([1, 1, 2, 4, 8, 16]), 100,
                     -1, 0, -1, 1, -1))
    write(f"{d}/jobs.csv", "jid,submit,dur,ninst,gpi,treq,user,grp,state,orig_wait", rows)
    tc = tv = 0
    for order, place in itertools.product(["fifo", "spjf", "boost"], ["pack", "spread", "first"]):
        cfg = dict(jobs=f"{d}/jobs.csv", nodes=f"{d}/nodes.csv", world="nodes", pred="oracle", order=order,
                   metric="work", beta=4, queue="easy", place=place, repredict="double", warm_frac=0.1, load=1.2)
        js, f = run(cfg, shadow=True)
        info = checker.check_run(cfg, js, f["perjob"], f["placement"], f["shadow"])
        tc += info["shadow_checked"]; tv += info["shadow_violations"]
    ok(f"(c) easy+oracle (nodes, uniform 1-GPU units): head never starts after first shadow time ({tc} heads)",
       tc > 0 and tv == 0, f"{tv} violations")


def test_checker_catches_bugs():
    """Mutation test: the independent checker must reject corrupted schedules."""
    d = os.path.join(TMP, "mut")
    jobs, nodes = gen_instance(d, 9, n=150, nn=6, rho=1.3)
    cfg = dict(jobs=jobs, nodes=nodes, world="typed", pred="oracle", order="spjf", queue="strict",
               place="pack", repredict="none", warm_frac=0.1)
    js, f = run(cfg)
    rows = checker.read_csv(f["perjob"])
    pl = checker.read_csv(f["placement"])
    caught = 0; tried = 0

    def attempt(mrows, mpl, mjs=None):
        nonlocal caught, tried
        tried += 1
        p1 = f["perjob"] + ".mut"; p2 = f["placement"] + ".mut"
        write(p1, ",".join(rows[0].keys()), [list(r.values()) for r in mrows])
        write(p2, ",".join(pl[0].keys()), [list(r.values()) for r in mpl])
        try:
            checker.check_run(cfg, mjs or js, p1, p2)
            print(f"  mutation {tried} not detected")
        except checker.Fail:
            caught += 1

    waited = [i for i, r in enumerate(rows) if float(r["start"]) > float(r["submit"]) + 1]
    i = waited[len(waited) // 2]
    m = [dict(r) for r in rows]; m[i]["start"] = str(float(m[i]["start"]) - 1); attempt(m, pl)   # wrong duration
    m = [dict(r) for r in rows]; m[i]["start"] = m[i]["submit"]
    m[i]["end"] = str(float(m[i]["submit"]) + float(m[i]["dur_w"])); attempt(m, pl)               # jumps the queue
    m = [dict(r) for r in rows]; m[0]["start"] = str(float(m[0]["submit"]) - 5)
    m[0]["end"] = str(float(m[0]["end"]) - 5); attempt(m, pl)                                     # before submit
    treq = {jj["jid"]: jj["treq"] for jj in checker.load_inputs(jobs, nodes)[1]}
    mp = [dict(r) for r in pl]
    j = next(k for k, r in enumerate(mp) if treq[int(r["jid"])] >= 0)
    mp[j]["nid"] = str((int(mp[j]["nid"]) + 1) % 6); attempt(rows, mp)                   # unit on wrong GPU type
    # overload: put every unit of the 3 longest concurrent jobs onto node 0
    mp = [dict(r) for r in pl]
    for r in mp:
        r["nid"] = "0"
    attempt(rows, mp)                                                                       # node over capacity
    m = [dict(r) for r in rows]; m[5]["key"] = str(float(m[5]["key"]) * 1.5); attempt(m, pl)      # wrong key
    attempt(rows, pl, dict(js, wait_p99=js["wait_p99"] * 1.01 + 1))                              # s5 metric
    attempt(rows, pl, dict(js, w3_bsld_mean=(js["w3_bsld_mean"] or 1) * 1.01 + 0.01))            # class metric
    # unit moved to another node of the same type that has room (capacity ok, placement rule violated)
    ntyp = {int(r["nid"]): int(r["type"]) for r in checker.read_csv(nodes)}
    mp = [dict(r) for r in pl]
    k = next(k for k, r in enumerate(mp) if int(r["amount"]) <= 50)
    v = int(mp[k]["nid"]); alt = next(u for u in sorted(ntyp) if u != v and ntyp[u] == ntyp[v])
    mp[k]["nid"] = str(alt)
    try:
        attempt(rows, mp)                                                                   # pack rule violated
    except Exception:
        pass
    ok(f"checker rejects corrupted schedules ({caught}/{tried})", caught == tried)


# ------------------------------------------------------------------ Extended tests
def same_schedule(f1, f2, placement=True):
    a = {k: (r["start"], r["end"]) for k, r in perjob(f1["perjob"]).items()}
    b = {k: (r["start"], r["end"]) for k, r in perjob(f2["perjob"]).items()}
    if a != b:
        return False
    if placement and "placement" in f1:
        return open(f1["placement"]).read() == open(f2["placement"]).read()
    return True


def test_vsrpt_wc():
    d = os.path.join(TMP, "vwc"); os.makedirs(d)
    # A: 4 GPUs x 100 s at t=0; B: 1 GPU x 10 s at t=1; pooled capacity 400; oracle
    write(f"{d}/jobs.csv", "jid,submit,dur,ninst,gpi,treq,user,grp,state,orig_wait",
          [(0, 0, 100, 2, 200, -1, 0, -1, 1, -1), (1, 1, 10, 1, 100, -1, 0, -1, 1, -1)])
    write(f"{d}/nodes.csv", "nid,type,cap,tier", [(0, 0, 200, 0), (1, 0, 200, 0)])
    base = dict(jobs=f"{d}/jobs.csv", nodes=f"{d}/nodes.csv", world="pooled", pred="oracle", order="vsrpt",
                queue="strict", place="first", repredict="none", warm_frac=0)
    exp = {"paper": {0: (102.5, 202.5), 1: (3.5, 13.5)}, "wc": {0: (0.0, 100.0), 1: (100.0, 110.0)}}
    for m, e in exp.items():
        cfg = dict(base, vsrpt=m)
        js, f = run(cfg)
        checker.check_run(cfg, js, f["perjob"], f["placement"])
        got = {k: (float(r["start"]), float(r["end"])) for k, r in perjob(f["perjob"]).items()}
        ok(f"(s1) vsrpt {m} hand-checked schedule (virtual finishes B 3.5, A 102.5)", got == e, f"got {got}")
    # wc on random instances: dynamic-order strict invariant, greedy work conservation (pooled, unlimited window)
    nrun = 0; fails = []
    for sd in range(4):
        jobs, nodes = gen_instance(os.path.join(TMP, f"vwc{sd}"), 300 + sd, n=150, nn=6, rho=1.2)
        for world, q, pred in itertools.product(["pooled", "nodes", "typed"], ["strict", "greedy", "easy"],
                                                ["oracle", "p_lgbm"]):
            cfg = dict(jobs=jobs, nodes=nodes, world=world, pred=pred, order="vsrpt", vsrpt="wc", queue=q,
                       place="pack", repredict="double", warm_frac=0.1, window=100000 if q == "greedy" else 256)
            try:
                js, f = run(cfg)
                checker.check_run(cfg, js, f["perjob"], f["placement"])
            except Exception as ex:  # noqa
                fails.append(f"{cfg}: {ex}")
            nrun += 1
    ok(f"(s1) vsrpt wc: strict order (dynamic virtual-SRPT order), greedy work conservation, all invariants "
       f"({nrun} runs)", not fails, fails[0][:500] if fails else "")


def test_easy_node():
    # pooled/serial: agg == node exactly
    same = True; n = 0
    for sd in range(3):
        jobs, nodes = gen_instance(os.path.join(TMP, f"en{sd}"), 400 + sd, n=200, nn=6, rho=1.3)
        for world, order, pred in itertools.product(["pooled", "serial"], ["fifo", "spjf", "boost"],
                                                    ["oracle", "p_lgbm"]):
            cfgs = [dict(jobs=jobs, nodes=nodes, world=world, pred=pred, order=order, metric="work", beta=4,
                         queue="easy", place="pack", repredict="double", warm_frac=0.1, easy=m) for m in ("agg", "node")]
            fa = run(cfgs[0])[1]; fb = run(cfgs[1])[1]
            same &= same_schedule(fa, fb); n += 1
    ok(f"(s2) pooled/serial: --easy agg and node give identical schedules ({n} pairs)", same)
    # late heads, agg vs node, same configs, random mixed-width instances, oracle, repredict none
    tot = {}
    fails = []
    for sd in range(6):
        jobs, nodes = gen_instance(os.path.join(TMP, f"el{sd}"), 500 + sd, n=200, nn=6 + sd % 4,
                                   rho=[1.1, 1.5][sd % 2])
        for world, order, place, m in itertools.product(["nodes", "typed"], ["fifo", "spjf", "boost"],
                                                        ["pack", "spread", "first", "align"], ["agg", "node"]):
            cfg = dict(jobs=jobs, nodes=nodes, world=world, pred="oracle", order=order, metric="work", beta=4,
                       queue="easy", place=place, repredict="none", warm_frac=0.1, easy=m)
            js, f = run(cfg, shadow=True)
            try:
                info = checker.check_run(cfg, js, f["perjob"], f["placement"], f["shadow"])
            except Exception as ex:  # noqa
                fails.append(f"{cfg}: {ex}"); continue
            a = tot.setdefault((world, m), [0, 0]); a[0] += info["shadow_checked"]; a[1] += info["shadow_violations"]
    for w in ("nodes", "typed"):
        ca, va = tot[(w, "agg")]; cn, vn = tot[(w, "node")]
        print(f"INFO late heads ({w}, oracle, repredict none, 6 instances x 3 orders x 4 placements): "
              f"agg {va}/{ca} = {va / max(ca, 1):.1%}, node {vn}/{cn} = {vn / max(cn, 1):.1%}")
        ok(f"(s2) easy node ({w}): blocked head starts by its first shadow time unless overtaken ({cn} heads)",
           cn > 0 and vn == 0 and not fails, f"{vn} late; {fails[:1]}")


def test_align():
    d = os.path.join(TMP, "align"); os.makedirs(d)
    # 2 nodes x 800. A(600, 10000 s) -> node 0; B(500, 100 s) -> node 1; C(100, 50 s): pack -> node 0 (free 200),
    # align -> node 1 (its busy period ends at 100, the closest after C's end at 50)
    write(f"{d}/jobs.csv", "jid,submit,dur,ninst,gpi,treq,user,grp,state,orig_wait",
          [(0, 0, 10000, 1, 600, -1, 0, -1, 1, -1), (1, 0, 100, 1, 500, -1, 0, -1, 1, -1),
           (2, 0, 50, 1, 100, -1, 0, -1, 1, -1)])
    write(f"{d}/nodes.csv", "nid,type,cap,tier", [(0, 0, 800, 0), (1, 0, 800, 0)])
    got = {}
    for place in ("pack", "align"):
        cfg = dict(jobs=f"{d}/jobs.csv", nodes=f"{d}/nodes.csv", world="nodes", pred="oracle", order="fifo",
                   queue="strict", place=place, repredict="none", warm_frac=0)
        js, f = run(cfg)
        checker.check_run(cfg, js, f["perjob"], f["placement"])
        got[place] = {int(r["jid"]): int(r["nid"]) for r in checker.read_csv(f["placement"])}
    ok("(s3) align hand example: pack puts C on node 0, align on node 1",
       got["pack"] == {0: 0, 1: 1, 2: 0} and got["align"] == {0: 0, 1: 1, 2: 1}, str(got))
    # pooled/serial: align == first
    jobs, nodes = gen_instance(os.path.join(TMP, "al_p"), 610, n=150, nn=6, rho=1.2)
    same = True
    for world in ("pooled", "serial"):
        for q in ("greedy", "easy"):
            c = dict(jobs=jobs, nodes=nodes, world=world, pred="p_lgbm", order="spjf", queue=q, repredict="double",
                     warm_frac=0.1)
            same &= same_schedule(run(dict(c, place="align"))[1], run(dict(c, place="first"))[1])
    ok("(s3) pooled/serial: align schedules exactly like first", same)
    # placement replay of align on random instances (both repredict modes, typepref low/any, all queues)
    fails = []; units = 0; nrun = 0
    for sd in range(4):
        jobs, nodes = gen_instance(os.path.join(TMP, f"al{sd}"), 620 + sd, n=200, nn=7 + sd, rho=1.2)
        for world, q, rp, tp, pred in itertools.product(["nodes", "typed"], ["strict", "greedy", "easy"],
                                                        ["none", "double"], ["low", "any"], ["p_lgbm", "oracle"]):
            if world == "nodes" and tp == "low":
                continue
            cfg = dict(jobs=jobs, nodes=nodes, world=world, pred=pred, order="boost", metric="work", beta=4,
                       queue=q, place="align", repredict=rp, typepref=tp, warm_frac=0.1)
            try:
                js, f = run(cfg)
                info = checker.check_run(cfg, js, f["perjob"], f["placement"])
                units += info["placement_units_checked"]
            except Exception as ex:  # noqa
                fails.append(f"{cfg}: {ex}")
            nrun += 1
    ok(f"(s3) align: every unit's node equals an independent replay of the rule ({nrun} runs, {units} units)",
       not fails, fails[0][:500] if fails else "")


def test_boost_orig():
    jobs, nodes = gen_instance(os.path.join(TMP, "bo"), 700, n=200, nn=6, rho=1.2)
    keys = {}
    for world in ("serial", "pooled", "nodes", "typed"):
        for metric in ("work", "dur"):
            cfg = dict(jobs=jobs, nodes=nodes, world=world, pred="p_lgbm", order="boost", metric=metric, beta=4,
                       queue="strict", place="pack", warm_frac=0.1)
            js, f = run(cfg)
            checker.check_run(cfg, js, f["perjob"], f["placement"])
            keys[(world, metric)] = {k: r["key"] for k, r in perjob(f["perjob"]).items()}
    w = [keys[(x, "work")] for x in ("serial", "pooled", "nodes", "typed")]
    ok("(s4) boost --metric work: identical keys in serial, pooled, nodes, typed", all(k == w[0] for k in w))
    ok("(s4) serial: boost --metric dur uses the work form (keys equal metric work)",
       keys[("serial", "dur")] == keys[("serial", "work")])
    ok("(s4) nodes: boost --metric dur keys differ from work", keys[("nodes", "dur")] != keys[("nodes", "work")])


def test_pscale():
    jobs, nodes = gen_instance(os.path.join(TMP, "ps"), 800, n=200, nn=7, rho=1.3)
    inv = True; n = 0
    for world, (order, beta), q, place in itertools.product(["nodes", "typed", "pooled"],
                                                            [("spjf", 1), ("swf", 1), ("boost", math.inf)],
                                                            ["strict", "greedy"], ["pack", "spread", "first"]):
        c = dict(jobs=jobs, nodes=nodes, world=world, pred="p_lgbm", order=order, metric="work", beta=beta, queue=q,
                 place=place, repredict="none", warm_frac=0.1)
        f1 = run(c)[1]
        for X in (0.25, 3.0):
            cfg = dict(c, pscale=X)
            js, f2 = run(cfg)
            checker.check_run(cfg, js, f2["perjob"], f2["placement"])
            inv &= same_schedule(f1, f2); n += 1
    ok(f"(s7) --pscale X leaves size-order strict/greedy schedules unchanged ({n} pairs, X in 0.25, 3)", inv)
    diff = []
    for name, extra in [("vsrpt", dict(order="vsrpt", queue="strict")), ("easy", dict(order="spjf", queue="easy")),
                        ("boost beta=4", dict(order="boost", beta=4, queue="strict")),
                        ("align", dict(order="spjf", queue="greedy", place="align"))]:
        c = dict(jobs=jobs, nodes=nodes, world="nodes", pred="oracle", metric="work", place="pack",
                 repredict="none", warm_frac=0.1)
        c.update(extra)
        f1 = run(c)[1]
        cfg = dict(c, pscale=0.25)
        js, f2 = run(cfg)
        checker.check_run(cfg, js, f2["perjob"], f2["placement"])
        diff.append((name, not same_schedule(f1, f2)))
    print("INFO --pscale 0.25 changes the schedule for: " + ", ".join(f"{a}={b}" for a, b in diff))
    ok("(s7) --pscale is applied (changes vsrpt / easy / finite-beta / align schedules)", all(b for _, b in diff),
       str(diff))


def main():
    quick = "--quick" in sys.argv
    if not os.path.exists(SIM):
        subprocess.check_call([os.path.join(os.path.dirname(HERE), "build.sh")])
    t = time.time()
    test_toy()
    test_pooled_hand()
    test_invariants(quick)
    test_extras()
    test_shadow_uniform_units()
    test_checker_catches_bugs()
    test_vsrpt_wc()
    test_easy_node()
    test_align()
    test_boost_orig()
    test_pscale()
    nf = sum(1 for r in results if not r[1])
    print(f"\n{len(results) - nf}/{len(results)} tests passed in {time.time() - t:.1f}s (tmp: {TMP})")
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
