#!/usr/bin/env python3
"""Train/val/test (0/1/2) variant of data/unified: p_lgbm retrained on new split-0 rows only.
usage: python3 src/pred/predict_val.py <trace>"""
import os, sys, time, shutil, csv
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predict as P
from scipy.stats import spearmanr

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
COLS = ["trace", "n_split0", "n_split1", "n_split2", "ids_identical", "phist_submit_dur_identical",
        "sp_new_val", "sp_new_test", "sp_orig_test", "rmsle_new_val", "rmsle_new_test", "rmsle_orig_test",
        "work_ratio_val", "work_ratio_test", "best_iter"]

def rm(p, d): return float(np.sqrt(np.mean((np.log1p(p) - np.log1p(d)) ** 2)))
def sp(p, d): return float(spearmanr(p, d)[0])

def main(trace):
    import lightgbm as lgb
    t0 = time.time()
    src = os.path.join(ROOT, "data", "unified", trace); dst = os.path.join(ROOT, "data", "val", trace)
    os.makedirs(dst, exist_ok=True)
    for f in ("nodes.csv", "meta.json"): shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
    raw = pd.read_csv(os.path.join(src, "jobs.csv"))
    orig = raw.copy()
    df = raw[[c for c in raw.columns if c not in P.NEWCOLS]]
    n = len(df)
    osplit = raw["split"].to_numpy()
    n0 = int((osplit == 0).sum())
    assert (osplit[:n0] == 0).all() and (osplit[n0:] == 1).all()
    h = n0 // 2
    split = np.full(n, 2, dtype=np.int64); split[:n0] = 1; split[:h] = 0
    # features: identical construction to predict.py (causal, computed on all rows)
    submit = df["submit"].to_numpy(float); dur = df["dur"].to_numpy(float)
    tot = df["ninst"].to_numpy(np.int64) * df["gpi"].to_numpy(np.int64)
    H, _ = P.history_features(submit, dur, df["orig_wait"].to_numpy(float), df["user"].to_numpy(np.int64),
                              df["grp"].to_numpy(np.int64), tot)
    X = P.build_features(df, H); y = np.log1p(dur).astype(np.float32)
    ntr = h; nfit = int(np.floor(0.85 * ntr))   # same 85/15 early-stopping rule as predict.py
    params = dict(objective="regression", learning_rate=0.1, num_leaves=63, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, max_bin=127,
                  num_threads=1, verbose=-1, seed=1)   # only num_threads differs (2 -> 1, brief)
    dtr = lgb.Dataset(X[:nfit], y[:nfit], free_raw_data=False)
    dva = lgb.Dataset(X[nfit:ntr], y[nfit:ntr], reference=dtr)
    mdl = lgb.train(params, dtr, num_boost_round=400, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(30, verbose=False)])
    pl = np.empty(n)
    for a in range(0, n, 500000):
        pl[a:a + 500000] = np.expm1(mdl.predict(X[a:a + 500000], num_iteration=mdl.best_iteration))
    pl = np.maximum(pl, 1.0)
    out = raw.copy(); out["split"] = split; out["p_lgbm"] = pl
    out.to_csv(os.path.join(dst, "jobs.csv"), index=False)
    # checks (re-read written file)
    new = pd.read_csv(os.path.join(dst, "jobs.csv"))
    ids = bool(len(new) == len(orig) and (new["jid"].to_numpy() == orig["jid"].to_numpy()).all())
    same = all(bool((new[c].to_numpy() == orig[c].to_numpy()).all()) for c in ("p_hist", "submit", "dur"))
    other = all(new[c].equals(orig[c]) for c in orig.columns if c not in ("split", "p_lgbm"))
    assert list(new.columns) == list(orig.columns) and other, "non-target columns changed"
    work = (new["ninst"] * new["gpi"] * new["dur"]).to_numpy(float)
    d = new["dur"].to_numpy(float); pn = new["p_lgbm"].to_numpy(float); po = orig["p_lgbm"].to_numpy(float)
    s = new["split"].to_numpy(); v = s == 1; t = s == 2
    wr = lambda m: float((new["ninst"] * new["gpi"] * pn)[m].sum() / work[m].sum())
    row = [trace, int((s == 0).sum()), int(v.sum()), int(t.sum()), ids, same,
           sp(pn[v], d[v]), sp(pn[t], d[t]), sp(po[t], d[t]), rm(pn[v], d[v]), rm(pn[t], d[t]), rm(po[t], d[t]),
           wr(v), wr(t), mdl.best_iteration]
    qp = os.path.join(ROOT, "results", "pred_quality_val.csv"); old = []
    if os.path.exists(qp):
        old = [r for r in csv.reader(open(qp))][1:]; old = [r for r in old if r and r[0] != trace]
    with open(qp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(COLS); w.writerows(old); w.writerow(row)
    open(os.path.join(dst, "DONE"), "w").close()
    print(trace, "done %.0fs" % (time.time() - t0)); print(dict(zip(COLS, row)))

if __name__ == "__main__":
    main(sys.argv[1])
