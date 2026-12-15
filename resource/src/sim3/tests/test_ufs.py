#!/usr/bin/env python3
"""Tests of --order ufs (fair share across users) on instances small enough to schedule by hand.
Run: python3 src/sim3/tests/test_ufs.py"""
import csv, json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(os.path.dirname(HERE), "clustersim")


def run(jobs, cap, extra):
    """jobs: list of (jid, submit, dur, gpus, user). One node with `cap` GPUs, pooled world."""
    d = tempfile.mkdtemp(prefix="ufs_")
    with open(os.path.join(d, "jobs.csv"), "w") as f:
        f.write("jid,submit,dur,ninst,gpi,treq,user,one\n")
        for jid, sub, dur, g, u in jobs:
            f.write(f"{jid},{sub},{dur},1,{g * 100},-1,{u},0\n")
    with open(os.path.join(d, "nodes.csv"), "w") as f:
        f.write(f"nid,type,cap,tier\n0,0,{cap * 100},0\n")
    pj = os.path.join(d, "pj.csv")
    cmd = [SIM, "--jobs", os.path.join(d, "jobs.csv"), "--nodes", os.path.join(d, "nodes.csv"), "--world", "pooled",
           "--pred", "oracle", "--warm_frac", "0", "--load", "1", "--place", "pack", "--perjob", pj] + extra
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    with open(pj) as f:
        st = {int(r["jid"]): float(r["start"]) for r in csv.DictReader(f)}
    return st, json.loads(p.stdout.strip().splitlines()[-1])


npass = nfail = 0


def check(name, got, want):
    global npass, nfail
    if got == want:
        npass += 1; print("PASS", name)
    else:
        nfail += 1; print("FAIL", name, "\n  got ", got, "\n  want", want)


G = ["--queue", "greedy", "--repredict", "none"]
# 1. one GPU, users A = 1 and B = 2. A submits three 10 s jobs at 0, B a 10 s and a 4 s job at 1.
J1 = [(0, 0, 10, 1, 1), (1, 0, 10, 1, 1), (2, 0, 10, 1, 1), (3, 1, 10, 1, 2), (4, 1, 4, 1, 2)]
check("FIFO order on one GPU", run(J1, 1, ["--order", "fifo"] + G)[0], {0: 0, 1: 10, 2: 20, 3: 30, 4: 40})
# usage: at 10 A has 10 GPU-s, B none -> B's job 3; at 20 both have 10 -> tie, earlier submit (job 1);
# at 30 A has 20, B 10 -> job 4; at 34 B has 14 but no job left -> job 2
check("fair share alternates users (no decay)", run(J1, 1, ["--order", "ufs"] + G)[0], {0: 0, 3: 10, 1: 20, 4: 30, 2: 34})
check("same schedule with a long half-life", run(J1, 1, ["--order", "ufs", "--fs_half", "1e9"] + G)[0], {0: 0, 3: 10, 1: 20, 4: 30, 2: 34})
# one user for everybody (column `one`): fair share must reduce to FIFO
check("a single user gives FIFO", run(J1, 1, ["--order", "ufs", "--fs_col", "one"] + G)[0], {0: 0, 1: 10, 2: 20, 3: 30, 4: 40})
# 2. two GPUs, A submits three jobs and B one, all at 0 (B last). Without the charge for running capacity all
# keys are 0 at time 0, so A takes both GPUs; with it, A's key rises when its first job starts and B goes next.
J2 = [(0, 0, 10, 1, 1), (1, 0, 10, 1, 1), (2, 0, 10, 1, 1), (3, 0, 10, 1, 2)]
check("no charge for running capacity: the first user takes both GPUs", run(J2, 2, ["--order", "ufs"] + G)[0], {0: 0, 1: 0, 2: 10, 3: 10})
check("charge for running capacity interleaves users (head loop)", run(J2, 2, ["--order", "ufs", "--fs_run", "5"] + G)[0], {0: 0, 3: 0, 1: 10, 2: 10})
# 3. three GPUs; job 0 (user 9) holds one from 0 to 100. At 1 arrive W (3 GPUs, user 3), A1, A2 (user 1), B1 (user 2).
# W is blocked; the scan starts A1; without the charge A2 follows, with it B1 follows (scan loop re-keying).
J3 = [(0, 0, 100, 1, 9), (1, 1, 5, 3, 3), (2, 1, 10, 1, 1), (3, 1, 10, 1, 1), (4, 1, 10, 1, 2)]
s0 = run(J3, 3, ["--order", "ufs"] + G)[0]
s5 = run(J3, 3, ["--order", "ufs", "--fs_run", "5"] + G)[0]
check("blocked head, no charge: A1 and A2 skip ahead", {k: s0[k] for k in (2, 3, 4)}, {2: 1, 3: 1, 4: 11})
check("blocked head, with charge: A1 and B1 skip ahead (scan loop)", {k: s5[k] for k in (2, 3, 4)}, {2: 1, 4: 1, 3: 11})
# 4. decay: A used 10 GPU-s long ago, B used 5 GPU-s just now; with a short half-life A's usage has faded.
J4 = [(0, 0, 10, 1, 1), (1, 1000, 5, 1, 2), (2, 1003, 50, 1, 9), (3, 1004, 1, 1, 1), (4, 1004, 1, 1, 2)]
# job 2 (user 9) starts at 1005 and blocks until 1055; A's job 3 and B's job 4 wait. No decay: A (10) > B (5) -> B first.
check("no decay: the user with less total usage goes first", {k: v for k, v in run(J4, 1, ["--order", "ufs"] + G)[0].items() if k in (3, 4)}, {4: 1055, 3: 1056})
# half-life 100 s: at 1055 A's 10 GPU-s have decayed by 2^-10.45, B's 5 by 2^-0.5 -> A first.
check("short half-life: old usage is forgotten", {k: v for k, v in run(J4, 1, ["--order", "ufs", "--fs_half", "100"] + G)[0].items() if k in (3, 4)}, {3: 1055, 4: 1056})
# 5. --fs_w: usage^w * (predicted work)^(1-w). One GPU; A = 1 runs job 0 (10 s), then B = 2 runs job 1 (5 s;
# B had no usage, so it goes first). At 15 A has 10 GPU-s and a 2 s job (job 2), B has 5 GPU-s and a 100 s job (job 3).
# w = 1: B has less usage -> job 3 first. w = 0.5: 10*2 < 5*100 -> job 2 first.
# w = 0.9: 0.9 ln 10 + 0.1 ln 2 = 2.142 > 0.9 ln 5 + 0.1 ln 100 = 1.909 -> job 3 first.
J5 = [(0, 0, 10, 1, 1), (1, 1, 5, 1, 2), (2, 2, 2, 1, 1), (3, 3, 100, 1, 2)]
check("w = 1: pure fair share", run(J5, 1, ["--order", "ufs"] + G)[0], {0: 0, 1: 10, 3: 15, 2: 115})
check("w = 0.5: usage x predicted work", run(J5, 1, ["--order", "ufs", "--fs_w", "0.5"] + G)[0], {0: 0, 1: 10, 2: 15, 3: 17})
check("w = 0.9: usage dominates", run(J5, 1, ["--order", "ufs", "--fs_w", "0.9"] + G)[0], {0: 0, 1: 10, 3: 15, 2: 115})
check("w = 0.5 with a long half-life: same schedule", run(J5, 1, ["--order", "ufs", "--fs_w", "0.5", "--fs_half", "1e9"] + G)[0], {0: 0, 1: 10, 2: 15, 3: 17})
check("w = 0.5 with timed refresh: same schedule", run(J5, 1, ["--order", "ufs", "--fs_w", "0.5", "--fs_period", "1"] + G)[0], {0: 0, 1: 10, 2: 15, 3: 17})
# one user for everybody and w < 1: once the user has usage, waiting jobs go shortest predicted work first
J6 = [(0, 0, 10, 1, 1), (1, 1, 8, 1, 1), (2, 2, 3, 1, 1), (3, 3, 5, 1, 1)]
check("a single user and w = 0.5 gives shortest-work-first", run(J6, 1, ["--order", "ufs", "--fs_w", "0.5", "--fs_col", "one"] + G)[0], {0: 0, 2: 10, 3: 13, 1: 18})
check("same as --order swf", run(J6, 1, ["--order", "swf"] + G)[0], {0: 0, 2: 10, 3: 13, 1: 18})
print(f"\n{npass}/{npass + nfail} fair-share tests passed")
sys.exit(1 if nfail else 0)
