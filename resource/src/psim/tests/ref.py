#!/usr/bin/env python3
"""Slow reference implementation of the preemptive pooled world (see ../README.md), written from the
specification and independent of psim.cpp: plain lists, everything re-sorted at every event.
Used by run_tests.py on small instances; returns each job's completion time and preemption count."""
import math

INF = float("inf")


def simulate(jobs, C, order, metric="dur", queue="greedy", preempt=1, delta=0.0, Q=600.0, lam=0.5, window=256, level0=600.0, levelbase=2.0, beta=0.5, repredict="floor", within="pred", discount=1.0, maxlevel=1e18):
    """jobs: list of dicts with submit, dur, phat, dem, sorted by submit (list position breaks ties)."""
    n = len(jobs)
    work = metric == "work"
    strict = queue == "strict"
    J = [dict(j, rem=float(j["dur"]), att=0.0, seg=0.0, ovh=0.0, rrkey=float(j["submit"]), lstart=0.0,
              running=False, started=False, done=False, arrived=False, s1=False, end=None, npre=0, first=None) for j in jobs]
    t0 = J[0]["submit"]
    mult = (lambda j: float(j["dem"])) if work else (lambda j: 1.0)
    H = 4294967296.0   # horizon used to pack a time into the fractional part of a level key

    def level_of(x):
        return 0.0 if x < level0 else min(maxlevel, 1.0 + math.floor(math.log(x / level0) / math.log(levelbase)))

    def pmlf_queue(j, att):
        """Queue of a job (level of max(predicted size, service received)) and the time it joined that queue.
        j['att'] is the service received when the current segment began."""
        k = level_of(max(j["phat"] / discount, att) * mult(j)); qenter = j["qenter"]
        if k > j["qlev"]:
            th = level0 * levelbase ** (k - 1.0)
            qenter = j["seg"] + j["ovh"] + max(0.0, th / mult(j) - j["att"])
        return k, qenter

    for j in J:
        j["qlev"] = level_of(j["phat"] / discount * mult(j)); j["qenter"] = j["submit"]

    def psize(j):
        return j["phat"] * mult(j)

    two_pass = order in ("prr", "plas")
    within_mode = within

    def dynkey(j, att, rem):
        """Rank from the run time received (att) and the true remaining run time (rem)."""
        if order == "fifo": return j["submit"]
        if order == "size": return psize(j)
        if order == "sprpt": return max(0.0, j["phat"] - att) * mult(j)
        if order == "srpt": return rem * mult(j)
        if order in ("las", "plas"): return att * mult(j)
        if order in ("sprptd", "minr"):
            pr = j["phat"]
            while pr <= att: pr *= 2
            return (min(att, pr - att) if order == "minr" else pr - att) * mult(j)
        if order == "lasb":
            pr = j["phat"]
            if repredict == "double":
                while pr <= att: pr *= 2
            else:
                pr = max(pr, att)
            return ((1.0 - beta) * att + beta * pr) * mult(j)
        if order == "mlp":
            lev = level_of(att * mult(j))
            if within_mode == "start":
                return lev + (0.5 * (j["first"] - t0) / H if j["started"] else 0.5 + 0.5 * (j["submit"] - t0) / H)
            within = (j["submit"] - t0) if within_mode == "fifo" else max(0.0, j["phat"] - att) * mult(j)
            if within_mode == "size":
                within = j["phat"] * mult(j)
            if within_mode == "dbl":
                pr = j["phat"]
                while pr <= att: pr *= 2
                within = (pr - att) * mult(j)
            return lev + within / (1.0 + within)
        if order == "pmlf":
            k, qe = pmlf_queue(j, att)
            return k + 0.5 * (qe - t0) / H
        if order == "pmlp":
            lev = level_of(max(j["phat"] / discount, att) * mult(j)); within = max(0.0, j["phat"] - att) * mult(j)
            return lev + within / (1.0 + within)
        return j["rrkey"]

    def wkey(j):
        return dynkey(j, j["att"], j["rem"])

    def gained(j, t):
        return max(0.0, t - j["seg"] - j["ovh"])

    def rkey(j, t):
        g = gained(j, t)
        if order in ("rr", "prr"): return (2, -j["lstart"])
        return (1, dynkey(j, j["att"] + g, j["rem"] - g))

    def used():
        return sum(j["dem"] for j in J if j["running"])

    def used1():
        return sum(j["dem"] for j in J if j["running"] and j["s1"])

    def start(i, t, first_pass):
        j = J[i]
        j["seg"] = t; j["ovh"] = delta if j["started"] else 0.0
        if not j["started"]: j["first"] = t
        j["started"] = True; j["running"] = True; j["lstart"] = t; j["s1"] = first_pass

    def stop(i, t):
        j = J[i]; g = gained(j, t)
        if order == "pmlf":
            j["qlev"], j["qenter"] = pmlf_queue(j, j["att"] + g)
        j["rem"] -= g; j["att"] += g; j["running"] = False; j["npre"] += 1; j["rrkey"] = t; j["s1"] = False

    def waiting():
        return [i for i in range(n) if J[i]["arrived"] and not J[i]["running"] and not J[i]["done"]]

    def fill(t):
        # heads start while they fit; after the first job that does not fit, at most `window` more are examined
        if two_pass:
            blocked = False; scanned = 0
            for i in sorted(waiting(), key=lambda i: (psize(J[i]), J[i]["submit"], i)):
                if blocked:
                    if scanned >= window: break
                    scanned += 1
                room = min(C - used(), lam * C - used1())
                if J[i]["dem"] <= room: start(i, t, True)
                elif strict: break
                else: blocked = True
        blocked = False; scanned = 0
        for i in sorted(waiting(), key=lambda i: (wkey(J[i]), J[i]["submit"], i)):
            if blocked:
                if scanned >= window: break
                scanned += 1
            if J[i]["dem"] <= C - used(): start(i, t, False)
            elif strict: break
            else: blocked = True

    def round_(t):
        act = [i for i in range(n) if J[i]["arrived"] and not J[i]["done"]]
        free = C; chosen = {}
        if two_pass:
            b = lam * C; blocked = False; scanned = 0
            for i in sorted(act, key=lambda i: (psize(J[i]), J[i]["submit"], i)):
                if blocked and not J[i]["running"]:          # the scan bound applies to waiting jobs only
                    if scanned >= window: continue
                    scanned += 1
                if J[i]["dem"] <= b and J[i]["dem"] <= free:
                    b -= J[i]["dem"]; free -= J[i]["dem"]; chosen[i] = True
                elif strict: break
                else: blocked = True
        rest = [i for i in act if i not in chosen]

        def rank(i):
            j = J[i]
            if j["running"]:
                c, k = rkey(j, t)
            else:
                c, k = 1, wkey(j)
            return (c, k, j["submit"], i)
        blocked = False; scanned = 0
        for i in sorted(rest, key=rank):
            if blocked and not J[i]["running"]:
                if scanned >= window: continue
                scanned += 1
            if J[i]["dem"] <= free:
                free -= J[i]["dem"]; chosen[i] = False
            elif strict: break
            else: blocked = True
        for i in act:
            if J[i]["running"] and i not in chosen: stop(i, t)
        for i in act:
            if i in chosen:
                if J[i]["running"]: J[i]["s1"] = chosen[i]
                else: start(i, t, chosen[i])

    ai = 0; ndone = 0; tlast = t0; nrounds = 0
    while ndone < n:
        ta = J[ai]["submit"] if ai < n else INF
        tc = min([(j["seg"] + j["ovh"]) + j["rem"] for j in J if j["running"]], default=INF)
        tq = INF
        if preempt and waiting():
            k = math.floor((tlast - t0) / Q) + 1; tq = t0 + k * Q
            while tq <= tlast:
                k += 1; tq = t0 + k * Q
        t = min(ta, tc, tq)
        assert t < INF
        for j in J:
            if j["running"] and (j["seg"] + j["ovh"]) + j["rem"] <= t:
                j["end"] = (j["seg"] + j["ovh"]) + j["rem"]; j["running"] = False; j["done"] = True; j["s1"] = False
                j["att"] += j["rem"]; j["rem"] = 0.0; ndone += 1
        while ai < n and J[ai]["submit"] <= t:
            J[ai]["arrived"] = True; ai += 1
        if t == tq:
            round_(t); nrounds += 1
        else:
            fill(t)
        assert used() <= C
        tlast = t
    return [(j["end"], j["npre"], j["first"]) for j in J], nrounds
