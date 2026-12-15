#!/usr/bin/env python3
"""Repeat a sample of recorded pool runs with the current psim binary and compare every field except
wall-clock ones.  usage: python3 regress.py [seed] [runs per result file]   (default 7 and 18; five smaller traces)"""
import json, os, random, shlex, subprocess, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
per = int(sys.argv[2]) if len(sys.argv) > 2 else 18
files = ["GQ_pooled_preemptive.jsonl", "GQa_pooled_preemptive_augmented_las.jsonl", "GQb_pooled_preemptive_las_plus_prediction.jsonl", "GQc_pooled_preemptive_levels_no_prediction.jsonl",
         "GQd_pooled_preemptive_las_plus_prediction_noise.jsonl", "GQ0_pooled_nonpreemptive_check.jsonl"]
rows = []
for f in files:
    rs = [json.loads(l) for l in open(os.path.join(ROOT, "results", f))]
    rs = [r for r in rs if r["trace"] in ("helios_venus", "helios_earth", "acme_kalos", "philly", "helios_uranus")]
    rows += [(f, r) for r in random.sample(rs, per)]
bad = 0; newf = set()
for f, r in rows:
    cmd = r["cmd"] if isinstance(r["cmd"], list) else shlex.split(r["cmd"])
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    new = json.loads(out.stdout.strip().splitlines()[-1])
    diff = [k for k in new if not k.startswith("wall") and k in r and new[k] != r[k] and not (isinstance(new[k], float) and new[k] != new[k] and r[k] != r[k])]
    newf |= {k for k in new if k not in r and not k.startswith("wall")}
    if diff:
        bad += 1; print("DIFF", f, r["trace"], r["rho"], r["order"], diff[:6])
print("%d recorded runs repeated, %d differ; fields new since the recording: %s" % (len(rows), bad, sorted(newf)))
sys.exit(1 if bad else 0)
