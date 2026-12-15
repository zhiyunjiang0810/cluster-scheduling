#!/usr/bin/env python3
"""Closed-loop predictions for every stored run that uses a history-based predictor.

usage: closed_prep.py refs     -> results_closed/ref/<trace>_<tag>.npz     (reference replay with per-job start times)
       closed_prep.py preds    -> data/closed/<tag>/<path of the source file under data/>, data/closed/MANIFEST.json

Visibility rule: a job's duration becomes visible to the predictor when the job
ends in the replay of the reference rule (FIFO with skipping, cluster world, no scan bound) at the same offered load.
Training jobs keep the recorded timeline.  The models are those of src/pred/predict.py and predict_seeds.py (same
features, parameters, seeds, training rows); only the history features of the test jobs change.

History-based columns: p_lgbm, p_hist, p_lgbm_s1..5, and p_lgbm_c4 / p_lgbm_c10 (LightGBM's predicted work rounded to
a power of 4 or 10).  <tag> is rho<load> or load1 (recorded arrival times).  Every source jobs file that a stored
command of results_w0/ reads at that load is written again with these columns replaced on the test rows; all other
columns and rows are copied.  Both steps skip what already exists, so they can be restarted.
"""
import glob
import json
import os
import shlex
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "pred"))
import predict as P  # noqa: E402

HIST = {"p_lgbm", "p_hist", "p_lgbm_c4", "p_lgbm_c10"} | {f"p_lgbm_s{k}" for k in range(1, 6)}
REFDIR = os.path.join(ROOT, "results_closed", "ref")
DST = os.path.join(ROOT, "data", "closed")
FLAT = os.path.join(ROOT, "src", "sim2", "clustersim_flat")


def arg(c, k):
    return c[c.index(k) + 1] if k in c else None


def tag_of(c):
    if "--rho" in c:
        return "rho" + arg(c, "--rho")
    assert arg(c, "--load") == "1", c
    return "load1"


def scan():
    """need[(trace, tag)] = source job files read by stored commands with a history-based predictor; refcmd[(trace, tag)] = stored reference command."""
    need, refcmd, refwait = {}, {}, {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results_w0", "*.jsonl"))):
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            c = shlex.split(r.get("cmd", ""))
            if not c or "--pred" not in c or "--jobs" not in c:
                continue
            tr = r.get("trace") or os.path.basename(os.path.dirname(arg(c, "--jobs")))
            if arg(c, "--pred") in HIST:
                need.setdefault((tr, tag_of(c)), set()).add(os.path.abspath(arg(c, "--jobs")))
            if (os.path.basename(c[0]).startswith("clustersim") and arg(c, "--world") == "nodes" and arg(c, "--order") == "fifo" and arg(c, "--queue") == "greedy"
                    and arg(c, "--pred") == "oracle" and arg(c, "--window") == "1000000000" and "--noise" not in c and "unified" in arg(c, "--jobs")):
                refcmd[(tr, tag_of(c))] = c
                refwait[(tr, tag_of(c))] = r.get("wait_mean")
    return need, refcmd, refwait


def refs():
    need, refcmd, refwait = scan()
    os.makedirs(REFDIR, exist_ok=True)
    for (tr, tag) in sorted(need):
        out = os.path.join(REFDIR, f"{tr}_{tag}.npz")
        if os.path.exists(out):
            continue
        c = refcmd.get((tr, tag))
        built = c is None
        if built:                                                   # no stored reference at this load: take the trace's command at 0.85 and change the load
            c = list(refcmd[(tr, "rho0.85")])
            i = c.index("--rho")
            c[i:i + 2] = ["--load", "1"] if tag == "load1" else ["--rho", tag[3:]]
        c = [FLAT] + list(c[1:])
        pj = out + ".csv"
        p = subprocess.run(c + ["--perjob", pj], capture_output=True, text=True)
        assert p.returncode == 0, (tr, tag, p.stderr[:300])
        w = json.loads(p.stdout.strip().splitlines()[-1])["wait_mean"]
        if not built and refwait[(tr, tag)] is not None:
            assert abs(w - refwait[(tr, tag)]) <= 1e-9 * max(1.0, abs(w)), (tr, tag, w, refwait[(tr, tag)])
        d = pd.read_csv(pj, usecols=["jid", "submit", "start"])
        np.savez_compressed(out, jid=d.jid.to_numpy(np.int64), submit=d.submit.to_numpy(float), start=d.start.to_numpy(float))
        os.remove(pj)
        print(f"{tr:14s} {tag:9s} reference mean wait {w:12.1f} s{' (command built from the one at 0.85)' if built else ', equal to the stored run'}", flush=True)
    print("references ready:", len(need))


def round_class(pred, gp, base):
    g = gp / 100.0                                                  # GPUs (the job files count GPUs in hundredths)
    return base ** np.round(np.log(pred * g) / np.log(base)) / g


def preds():
    import lightgbm as lgb
    need, _, _ = scan()
    man_path = os.path.join(DST, "MANIFEST.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else {}
    traces = sorted(set(tr for tr, _ in need))
    for tr in traces:
        tags = sorted(t for (x, t) in need if x == tr)
        todo = [(t, s) for t in tags for s in sorted(need[(tr, t)]) if f"{s}|{t}" not in man]
        if not todo:
            continue
        seedf = pd.read_csv(os.path.join(ROOT, "data", "derived", "predseed", tr, "jobs.csv"))
        df = seedf[[c for c in seedf.columns if not c.startswith("p_") and c != "split"]]
        n = len(df)
        submit = df["submit"].to_numpy(float)
        dur = df["dur"].to_numpy(float)
        tot = df["ninst"].to_numpy(np.int64) * df["gpi"].to_numpy(np.int64)
        gp = tot.astype(float)
        user = df["user"].to_numpy(np.int64)
        grp = df["grp"].to_numpy(np.int64)
        H, _ = P.history_features(submit, dur, df["orig_wait"].to_numpy(float), user, grp, tot)
        X = P.build_features(df, H)
        y = np.log1p(dur).astype(np.float32)
        ntr = int(np.floor(0.6 * n))
        nfit = int(np.floor(0.85 * ntr))
        jid = df["jid"].to_numpy()
        models = {}
        for seed in range(1, 6):
            params = dict(objective="regression", learning_rate=0.1, num_leaves=63, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
                          bagging_freq=1, max_bin=127, num_threads=2, verbose=-1, seed=seed)
            dtr = lgb.Dataset(X[:nfit], y[:nfit], free_raw_data=False)
            dva = lgb.Dataset(X[nfit:ntr], y[nfit:ntr], reference=dtr)
            m = lgb.train(params, dtr, num_boost_round=400, valid_sets=[dva], callbacks=[lgb.early_stopping(30, verbose=False)])
            rec = np.maximum(np.expm1(m.predict(X[ntr:], num_iteration=m.best_iteration)), 1.0)
            assert np.max(np.abs(rec / seedf[f"p_lgbm_s{seed}"].to_numpy(float)[ntr:] - 1)) < 1e-9, (tr, seed)     # the stored model
            models[seed] = m
        assert np.max(np.abs(seedf["p_lgbm"].to_numpy(float)[ntr:] / seedf["p_lgbm_s1"].to_numpy(float)[ntr:] - 1)) < 1e-9
        cache = {}
        for tag, src in todo:
            if tag not in cache:
                z = np.load(os.path.join(REFDIR, f"{tr}_{tag}.npz"))
                o = pd.Series(np.arange(len(z["jid"])), index=z["jid"]).loc[jid[ntr:]].to_numpy()
                assert len(o) == n - ntr and abs(z["submit"][o][0] - submit[ntr]) < 1e-6
                sub_e = submit.copy()
                sub_e[ntr:] = z["submit"][o]
                wait_e = np.maximum(df["orig_wait"].to_numpy(float), 0.0)
                wait_e[ntr:] = (z["start"] - z["submit"])[o]
                assert (np.diff(sub_e) >= -1e-6).all() and (wait_e[ntr:] >= -1e-6).all()
                Hc, phc = P.history_features(sub_e, dur, wait_e, user, grp, tot)
                Xc = P.build_features(df, Hc)[ntr:]
                new = {f"p_lgbm_s{s}": np.maximum(np.expm1(models[s].predict(Xc, num_iteration=models[s].best_iteration)), 1.0) for s in models}
                new["p_lgbm"] = new["p_lgbm_s1"]
                new["p_hist"] = np.maximum(phc[ntr:], 1.0)
                new["p_lgbm_c4"] = round_class(new["p_lgbm"], gp[ntr:], 4.0)
                new["p_lgbm_c10"] = round_class(new["p_lgbm"], gp[ntr:], 10.0)
                cache = {tag: new}                                     # keep one load in memory
            new = cache[tag]
            S = pd.read_csv(src)
            assert len(S) == n and (S["jid"].to_numpy() == jid).all(), (src, "rows differ from the unified trace")
            cols = [c for c in S.columns if c in HIST]
            assert cols, src
            for c in cols:
                if c in ("p_lgbm_c4", "p_lgbm_c10"):                   # the rounding rule has to reproduce the stored column from the stored p_lgbm
                    chk = round_class(seedf["p_lgbm"].to_numpy(float)[ntr:], gp[ntr:], 4.0 if c.endswith("c4") else 10.0)
                    assert np.max(np.abs(chk / S[c].to_numpy(float)[ntr:] - 1)) < 1e-9, (src, c, "rounding rule does not reproduce the stored column")
                v = S[c].to_numpy(float).copy()
                v[ntr:] = new[c]
                S[c] = v
            rel = os.path.relpath(src, os.path.join(ROOT, "data"))
            out = os.path.join(DST, tag, rel)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            S.to_csv(out + ".tmp", index=False)
            os.replace(out + ".tmp", out)
            man[f"{src}|{tag}"] = out
            json.dump(man, open(man_path + ".tmp", "w"), indent=0)
            os.replace(man_path + ".tmp", man_path)
        print(f"{tr}: {len(todo)} files written for loads {sorted(set(t for t, _ in todo))}", flush=True)
    print("manifest entries:", len(man))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "refs":
        refs()
    elif len(sys.argv) == 2 and sys.argv[1] == "preds":
        preds()
    else:
        sys.exit(__doc__)
