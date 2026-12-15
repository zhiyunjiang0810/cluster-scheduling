"""Independent checker for clustersim output.

Reads only the input CSVs, the command-line configuration, and the simulator's --perjob /
--placement / --shadow files.  Everything is recomputed here from first principles; nothing
from the simulator's internal bookkeeping is trusted (the JSON metrics are compared against
values recomputed from the per-job schedule).
"""
import csv, heapq, math
from collections import defaultdict

EPS = 1e-6


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


class Fail(AssertionError):
    pass


def req(cond, msg):
    if not cond:
        raise Fail(msg)


def close(a, b, rel=1e-7, ab=1e-6):
    if a is None or b is None:
        return a is b
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return abs(a - b) <= ab + rel * max(abs(a), abs(b))


def load_inputs(jobs_csv, nodes_csv, pred="oracle", split=None, pscale=1.0):
    nodes = [dict(nid=int(r["nid"]), type=int(r["type"]), cap=int(float(r["cap"])),
                  tier=int(r["tier"])) for r in read_csv(nodes_csv)]
    rows = read_csv(jobs_csv)
    col = "dur" if pred == "oracle" else pred
    jobs = []
    for r in rows:
        if split is not None and int(float(r["split"])) != split:
            continue
        jobs.append(dict(jid=int(r["jid"]), submit=float(r["submit"]), dur=float(r["dur"]),
                         ninst=int(r["ninst"]), gpi=int(r["gpi"]), treq=int(r["treq"]),
                         phat=float(r[col]) * pscale))
    jobs.sort(key=lambda j: j["submit"])  # stable
    return nodes, jobs


def feasible(j, nodes):
    slots = sum(n["cap"] // j["gpi"] for n in nodes if j["treq"] < 0 or n["type"] == j["treq"])
    return j["dur"] > 0 and slots >= j["ninst"]


def pct(v, q):  # numpy 'linear'
    v = sorted(v)
    pos = q * (len(v) - 1)
    lo = int(math.floor(pos)); hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def check_run(cfg, js, perjob_csv, placement_csv=None, shadow_csv=None, nodes=None, jobs=None):
    """cfg: dict of the simulator arguments (world, order, queue, ...). js: parsed JSON line.
    Returns a dict of informational counters; raises Fail on any violated invariant."""
    world = cfg["world"]
    if nodes is None:
        nodes, jobs = load_inputs(cfg["jobs"], cfg["nodes"], cfg.get("pred", "oracle"), cfg.get("split"),
                                  cfg.get("pscale", 1.0))
    req(close(js.get("pscale"), cfg.get("pscale", 1.0)), "pscale not echoed")
    vmode = cfg.get("vsrpt", "paper")
    C = sum(n["cap"] for n in nodes)
    req(js["capacity"] == C, "capacity mismatch")
    feas = [j for j in jobs if feasible(j, nodes)]
    req(js["n_sim"] == len(feas), f"n_sim {js['n_sim']} != feasible {len(feas)}")
    req(js["n_infeasible"] == len(jobs) - len(feas), "n_infeasible mismatch")
    # load rescaling, recomputed
    t0 = feas[0]["submit"]
    span_nat = feas[-1]["submit"] - t0
    work = sum(j["ninst"] * j["gpi"] * j["dur"] for j in feas)
    rho_nat = work / (C * span_nat) if span_nat > 0 else math.inf
    if cfg.get("rho"):
        X = cfg["rho"] / rho_nat
    else:
        X = cfg.get("load", 1.0)
    if math.isfinite(rho_nat):
        req(close(js["rho_natural"], rho_nat), f"rho_natural {js['rho_natural']} vs {rho_nat}")
        req(close(js["rho_applied"], rho_nat * X), "rho_applied mismatch")
    pj = read_csv(perjob_csv)
    req(len(pj) == len(feas), "perjob row count")
    S = {}
    for r in pj:
        S[int(r["jid"])] = dict(submit=float(r["submit"]), start=float(r["start"]), end=float(r["end"]),
                                dur_w=float(r["dur_w"]), demand=int(r["demand"]), key=float(r["key"]),
                                seq=int(r["seq"]))
    req(sorted(s["seq"] for s in S.values()) == list(range(len(S))), "seq is not a permutation")
    bys = sorted(S.values(), key=lambda s: s["seq"])
    req(all(x["start"] <= y["start"] for x, y in zip(bys, bys[1:])), "seq inconsistent with start times")
    req(set(S) == {j["jid"] for j in feas}, "perjob jid set differs from feasible input jobs")
    J = {j["jid"]: j for j in feas}
    for jid, s in S.items():
        j = J[jid]
        sub = t0 + (j["submit"] - t0) / X
        req(close(s["submit"], sub, 1e-9, 1e-6), f"job {jid}: submit {s['submit']} != {sub}")
        tot = j["ninst"] * j["gpi"]
        dw = tot * j["dur"] / C if world == "serial" else j["dur"]
        dem = C if world == "serial" else tot
        req(close(s["dur_w"], dw, 1e-9, 1e-9), f"job {jid}: dur_w")
        req(s["demand"] == dem, f"job {jid}: demand")
        req(s["start"] >= s["submit"] - 1e-9, f"job {jid}: starts before submit")
        req(close(s["end"] - s["start"], dw, 1e-9, 1e-6), f"job {jid}: runs {s['end']-s['start']} != {dw}")
    # ---- capacity (aggregate, all worlds)
    ev = []
    for jid, s in S.items():
        ev.append((s["end"], 0, -s["demand"]))
        ev.append((s["start"], 1, s["demand"]))
    ev.sort()
    used = 0
    for t, k, d in ev:
        used += d
        req(used <= C, f"aggregate capacity exceeded at t={t}: {used} > {C}")
    # ---- per-node capacity with placement
    if placement_csv is not None and world in ("nodes", "typed"):
        pl = defaultdict(list)
        for r in read_csv(placement_csv):
            pl[int(r["jid"])].append((int(r["nid"]), int(r["amount"])))
        cap = {n["nid"]: n["cap"] for n in nodes}
        ntype = {n["nid"]: n["type"] for n in nodes}
        nev = defaultdict(list)
        for jid, units in pl.items():
            j = J[jid]
            req(len(units) == j["ninst"], f"job {jid}: {len(units)} units != ninst {j['ninst']}")
            for nid, amt in units:
                req(amt == j["gpi"], f"job {jid}: unit size")
                if world == "typed" and j["treq"] >= 0:
                    req(ntype[nid] == j["treq"], f"job {jid}: placed on wrong type")
                nev[nid].append((S[jid]["end"], 0, -amt))
                nev[nid].append((S[jid]["start"], 1, amt))
        for nid, e in nev.items():
            e.sort(); u = 0
            for t, k, d in e:
                u += d
                req(u <= cap[nid], f"node {nid} over capacity at t={t}")
    # ---- order keys (recomputed for size-based orders with no noise)
    order = cfg.get("order", "fifo")
    if cfg.get("noise", 0) == 0 and order != "vsrpt":
        dem = {jid: S[jid]["demand"] for jid in S}
        gbar_o = sum(J[jid]["ninst"] * J[jid]["gpi"] for jid in S) / len(S)  # boost: original quantities
        for jid, s in S.items():
            j = J[jid]
            tot = j["ninst"] * j["gpi"]
            ph = tot * j["phat"] / C if world == "serial" else j["phat"]
            if order == "fifo":
                k = s["submit"]
            elif order == "spjf":
                k = ph
            elif order == "swf":
                k = ph * dem[jid]
            else:  # boost: original phat and demand, work form in serial
                work_form = cfg.get("metric", "dur") == "work" or world == "serial"
                m = j["phat"] * tot / gbar_o if work_form else j["phat"]
                b = cfg.get("beta", 1.0)
                k = m if b == math.inf else s["submit"] + b * m
            req(close(s["key"], k, 1e-9, 1e-9), f"job {jid}: key {s['key']} != {k}")
    vsegs = None
    if order == "vsrpt" and cfg.get("noise", 0) == 0:
        vk, vsegs, vsize = virtual_srpt(S, J, world, C)
        for jid, s in S.items():
            req(close(s["key"], vk[jid], 1e-9, 1e-5), f"job {jid}: virtual finish {s['key']} != {vk[jid]}")
            if vmode == "paper":
                req(s["start"] >= vk[jid] - 1e-6, f"job {jid}: started before virtual completion")
    # ---- strict: starts follow policy order
    queue = cfg.get("queue", "strict")
    ordered = sorted(S, key=lambda jid: (S[jid]["key"], S[jid]["submit"], jid))
    if queue == "strict" and order == "vsrpt" and vmode == "wc":
        if vsegs is not None:
            check_wc_strict(S, vk, vsegs, vsize, C)
    elif queue == "strict":
        # when b starts, every job ahead of b in the policy order that was already waiting
        # (submitted; for vsrpt also virtually complete) must have started
        rank = {jid: r for r, jid in enumerate(ordered)}
        for b in S:
            tb = S[b]["start"]
            for a in ordered[:rank[b]]:
                sa = S[a]
                if sa["submit"] <= tb + 1e-9 and (order != "vsrpt" or sa["key"] <= tb + 1e-9):
                    req(sa["start"] <= tb + 1e-9, f"strict order violated: {a} waits while {b} starts at {tb}")
    # ---- greedy with unlimited window in aggregate worlds: no waiting eligible job fits at an event
    info = {}
    if queue == "greedy" and world in ("pooled", "serial") and cfg.get("window", 256) >= len(S):
        times = sorted({s["start"] for s in S.values()} | {s["end"] for s in S.values()} |
                       {s["submit"] for s in S.values()} | ({s["key"] for s in S.values()} if order == "vsrpt" else set()))
        st = sorted(S.values(), key=lambda s: s["start"])
        for t in times:
            usedt = sum(s["demand"] for s in S.values() if s["start"] <= t + 1e-9 and s["end"] > t + 1e-9)
            for s in S.values():
                elig = s["submit"] <= t + 1e-9 and (order != "vsrpt" or vmode == "wc" or s["key"] <= t + 1e-9)
                if elig and s["start"] > t + 1e-9:
                    req(s["demand"] > C - usedt, f"greedy left a fitting job waiting at t={t}")
    # ---- easy + oracle: head never starts after its first shadow time unless a higher-priority job arrived
    if shadow_csv is not None and not (order == "vsrpt" and vmode == "wc"):
        viol = 0; checked = 0
        for r in read_csv(shadow_csv):
            jid = int(r["jid"]); ts = float(r["t_computed"]); T = float(r["shadow0"])
            h = S[jid]; hk = (h["key"], h["submit"], jid)
            # release = submit, or virtual completion for vsrpt (paper)
            rel = (lambda s: max(s["submit"], s["key"])) if order == "vsrpt" else (lambda s: s["submit"])
            preempted = any(ts < rel(s) <= h["start"] and (s["key"], s["submit"], k) < hk
                            for k, s in S.items())
            if preempted:
                continue
            checked += 1
            if h["start"] > T + 1e-6:
                viol += 1
        info["shadow_checked"] = checked; info["shadow_violations"] = viol
    # ---- placement rule replayed independently (nodes/typed; align needs the predictions, so noise == 0)
    if placement_csv is not None and world in ("nodes", "typed") and \
            (cfg.get("place", "first") != "align" or cfg.get("noise", 0) == 0):
        info["placement_units_checked"] = check_placement(cfg, S, J, placement_csv, nodes, world)
    # ---- metrics recomputed from the schedule
    span = (feas[-1]["submit"] - t0) / X
    warm = t0 + cfg.get("warm_frac", 0.1) * span
    M = [s for s in S.values() if s["submit"] >= warm]
    jct = [s["end"] - s["submit"] for s in M]
    sd = [max(1.0, (s["end"] - s["submit"]) / max(s["dur_w"], 60.0)) for s in M]
    req(js["n"] == len(M), "n measured")
    if M:
        for k, v in [("jct_mean", sum(jct) / len(jct)), ("jct_p50", pct(jct, .5)), ("jct_p95", pct(jct, .95)),
                     ("jct_p99", pct(jct, .99)), ("wait_mean", sum(s["start"] - s["submit"] for s in M) / len(M)),
                     ("bsld_mean", sum(sd) / len(sd)), ("bsld_p99", pct(sd, .99)),
                     ("max_stretch", max((s["end"] - s["submit"]) / s["dur_w"] for s in M))]:
            req(close(js[k], v, 1e-8, 1e-5), f"metric {k}: {js[k]} vs {v}")
    # Class metrics
    if M:
        wts = [s["start"] - s["submit"] for s in M]
        for k, v in [("wait_p50", pct(wts, .5)), ("wait_p95", pct(wts, .95)), ("wait_p99", pct(wts, .99)),
                     ("wait_max", max(wts))]:
            req(close(js[k], v, 1e-8, 1e-5), f"metric {k}: {js[k]} vs {v}")
        MJ = [k for k, s in S.items() if s["submit"] >= warm]
        wk = {k: J[k]["ninst"] * J[k]["gpi"] * J[k]["dur"] for k in MJ}
        ww = sum(wk[k] * (S[k]["start"] - S[k]["submit"]) for k in MJ) / sum(wk.values())
        req(close(js["wwait_mean"], ww, 1e-8, 1e-5), f"wwait_mean {js['wwait_mean']} vs {ww}")
        def cls_of(k):
            d = J[k]["ninst"] * J[k]["gpi"]; u = J[k]["dur"]
            return ("w1" if d <= 100 else "w2" if d <= 799 else "w3",
                    "d1" if u < 600 else "d2" if u < 14400 else "d3")
        groups = defaultdict(list)
        for k in MJ:
            for c in cls_of(k):
                groups[c].append(k)
        for c in ("w1", "w2", "w3", "d1", "d2", "d3"):
            g = groups.get(c, [])
            req(js[c + "_n"] == len(g), f"{c}_n {js[c+'_n']} vs {len(g)}")
            if not g:
                for suf in ("_wait_mean", "_wait_p99", "_bsld_mean"):
                    req(js[c + suf] is None, f"{c}{suf} should be null for an empty class")
                continue
            wv = [S[k]["start"] - S[k]["submit"] for k in g]
            bv = [max(1.0, (S[k]["end"] - S[k]["submit"]) / max(S[k]["dur_w"], 60.0)) for k in g]
            for suf, v in (("_wait_mean", sum(wv) / len(wv)), ("_wait_p99", pct(wv, .99)),
                           ("_bsld_mean", sum(bv) / len(bv))):
                req(close(js[c + suf], v, 1e-8, 1e-5), f"metric {c}{suf}: {js[c+suf]} vs {v}")
    mk = max(s["end"] for s in S.values()) - t0
    req(close(js["makespan"], mk, 1e-9, 1e-5), "makespan")
    req(close(js["util"], sum(s["demand"] * s["dur_w"] for s in S.values()) / (C * mk), 1e-8, 1e-8), "util")
    # deficit and queue length by sweep: waiting = submitted and not started
    pts = []
    for s in S.values():
        pts.append((s["submit"], 1, 0)); pts.append((s["start"], -1, 0))
        pts.append((s["start"], 0, s["demand"])); pts.append((s["end"], 0, -s["demand"]))
    pts.sort(key=lambda p: p[0])
    w = 0; u = 0; tprev = t0; idle = qt = ql = 0.0
    i = 0
    while i < len(pts):
        t = pts[i][0]
        if t > tprev:
            if w > 0:
                idle += (C - u) * (t - tprev); qt += t - tprev; ql += w * (t - tprev)
            tprev = t
        while i < len(pts) and pts[i][0] == t:
            w += pts[i][1]; u += pts[i][2]; i += 1
    req(close(js["delta"], idle / (C * qt) if qt > 0 else 0, 1e-6, 1e-7), f"delta {js['delta']} vs {idle/(C*qt) if qt else 0}")
    req(close(js["qlen_mean"], ql / mk, 1e-6, 1e-7), "qlen_mean")
    return info


def virtual_srpt(S, J, world, C):
    """Preemptive SRPT on predicted work, one machine of speed C, ties by (submit, jid)."""
    arr = sorted(S, key=lambda jid: (S[jid]["submit"], jid))
    rem = {}
    for jid in arr:
        j = J[jid]
        tot = j["ninst"] * j["gpi"]
        ph = tot * j["phat"] / C if world == "serial" else j["phat"]
        rem[jid] = S[jid]["demand"] * ph
    size = dict(rem)
    segs = defaultdict(list)  # jid -> [(t_from, t_to)] intervals served on the virtual machine
    t = S[arr[0]]["submit"]; h = []; fin = {}; i = 0
    while i < len(arr) or h:
        if not h:
            t = max(t, S[arr[i]]["submit"])
        while i < len(arr) and S[arr[i]]["submit"] <= t:
            a = arr[i]; heapq.heappush(h, (rem[a], S[a]["submit"], a)); i += 1
        r, sb, jid = heapq.heappop(h)
        tn = S[arr[i]]["submit"] if i < len(arr) else math.inf
        tf = t + r / C
        if tf <= tn:
            fin[jid] = tf; segs[jid].append((t, tf)); t = tf
        else:
            heapq.heappush(h, (r - (tn - t) * C, sb, jid)); segs[jid].append((t, tn)); t = tn
    return fin, segs, size


def check_wc_strict(S, fin, segs, size, C, tol=1e-6):
    """vsrpt wc + strict: when b starts at tb, no job that was waiting then may be strictly ahead of b in the
    order at tb: virtually finished jobs first (by virtual finish), then the rest by remaining virtual work
    at tb, ties (submit, jid). Near-ties (within tol) are not judged."""
    def state(k, t):
        if fin[k] < t - tol:
            return (0, fin[k])
        if fin[k] <= t + tol:
            return None  # ambiguous: finishing right at t
        done = sum(max(0.0, min(b, t) - a) for a, b in segs[k] if a < t)
        return (1, (size[k] - done * C) / C)  # remaining, in seconds of the virtual machine
    for b, sb in S.items():
        tb = sb["start"]
        kb = state(b, tb)
        if kb is None:
            continue
        for a, sa in S.items():
            if a == b or sa["submit"] > tb + 1e-9:
                continue
            waiting = sa["start"] > tb or (sa["start"] == tb and sa["seq"] > sb["seq"])
            if not waiting:
                continue
            ka = state(a, tb)
            if ka is None:
                continue
            if ka[0] < kb[0]:
                ahead = True
            elif ka[0] > kb[0]:
                ahead = False
            elif ka[1] < kb[1] - tol:
                ahead = True
            elif ka[1] > kb[1] + tol:
                ahead = False
            else:
                continue
            req(not ahead, f"vsrpt wc strict: {a} {ka} waits while {b} {kb} starts at {tb}")


def check_placement(cfg, S, J, placement_csv, nodes, world):
    """Replays the placement rule of every started job, in start-sequence order, from the schedule alone.
    pack: smallest sufficient free; spread: largest free; first: lowest nid; align: min (ext, slack, free, nid)
    with R_v = max(t, largest predicted end on v), predicted end per --repredict. Ties lowest nid.
    typepref low (typed, any-type job): lowest tier group with room first."""
    place = cfg.get("place", "first"); rep = cfg.get("repredict", "none")
    low = world == "typed" and cfg.get("typepref", "any") == "low"
    cap = {n["nid"]: n["cap"] for n in nodes}; ntype = {n["nid"]: n["type"] for n in nodes}
    tier = {n["nid"]: n["tier"] for n in nodes}
    units = defaultdict(list)
    for r in read_csv(placement_csv):
        units[int(r["jid"])].append(int(r["nid"]))
    running = []  # (jid, end, start, phat, [nids])
    checked = 0

    def pend_at(st, ph, t):
        if rep == "none":
            return st + ph
        while st + ph <= t:
            ph *= 2
        return st + ph
    for jid in sorted(S, key=lambda k: S[k]["seq"]):
        s = S[jid]; j = J[jid]; t = s["start"]
        running = [r for r in running if r[1] > t]
        free = dict(cap); R = {v: t for v in cap}
        for (k, en, st, ph, nl) in running:
            pe = pend_at(st, ph, t)
            for v in nl:
                free[v] -= J[k]["gpi"]
                R[v] = max(R[v], pe)
        g = j["gpi"]; e = t + j["phat"]
        for v in units[jid]:
            cands = [u for u in cap if free[u] >= g and (world != "typed" or j["treq"] < 0 or ntype[u] == j["treq"])]
            req(cands, f"job {jid}: no node with room at {t}")
            if low and j["treq"] < 0:
                mt = min(tier[u] for u in cands)
                cands = [u for u in cands if tier[u] == mt]
            if place == "pack":
                want = min(cands, key=lambda u: (free[u], u))
            elif place == "spread":
                want = min(cands, key=lambda u: (-free[u], u))
            elif place == "first":
                want = min(cands)
            else:
                want = min(cands, key=lambda u: (max(0.0, e - R[u]), max(0.0, R[u] - e), free[u], u))
            req(v == want, f"job {jid} at t={t}: unit placed on node {v}, rule '{place}' gives {want}")
            free[v] -= g; R[v] = max(R[v], e)
            checked += 1
        running.append((jid, s["end"], t, j["phat"], units[jid]))
    return checked
