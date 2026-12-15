#!/usr/bin/env python3
"""Causal duration predictors (p_hist, p_lgbm) for a unified trace directory.
usage: python3 predict.py data/unified/<trace>
"""
import os, sys, heapq, time, csv
import numpy as np
import pandas as pd

ALPHA = 0.3          # EWM weight of the newest observation
FALLBACK = 600.0     # seconds, used only before any job has finished
NEWCOLS = ["split", "p_hist", "p_lgbm"]
QCOLS = ["trace", "predictor", "n_eval", "RMSLE", "Spearman", "within25", "within50",
         "within2x", "under", "over", "median_ratio"]


def history_features(submit, dur, wait, user, grp, total):
    """One pass over time-ordered finish/submit events. Rows must be sorted by submit.
    Returns feature matrix (n, 12+) and p_hist (seconds)."""
    n = len(submit)
    fin = submit + np.maximum(wait, 0.0) + dur
    order_fin = np.argsort(fin, kind="stable")
    fin_s = fin[order_fin]
    ld = np.log1p(dur)
    sub_l, user_l, grp_l, tot_l = submit.tolist(), user.tolist(), grp.tolist(), total.tolist()
    ld_l, dur_l, ford_l, fs_l = ld.tolist(), dur.tolist(), order_fin.tolist(), fin_s.tolist()
    NAN = float("nan")
    # state per key: [cnt, mean, last, ewm]; user/grp also keep last two raw durations
    su, sg, ss = {}, {}, {}
    du, dg = {}, {}
    lo, hi = [], []          # running median: lo = max-heap (neg), hi = min-heap
    X = np.full((n, 13), np.nan, dtype=np.float64)
    ph = np.empty(n, dtype=np.float64)
    ptr = 0
    for i in range(n):
        t = sub_l[i]
        while ptr < n and fs_l[ptr] <= t:
            j = ford_l[ptr]; ptr += 1
            x = ld_l[j]; d = dur_l[j]
            u = user_l[j]; g = grp_l[j]; k = (u, g, tot_l[j])
            for dct, key in ((su, u), (sg, g), (ss, k)):
                s = dct.get(key)
                if s is None:
                    dct[key] = [1, x, x, x]
                else:
                    c = s[0] + 1
                    s[1] += (x - s[1]) / c
                    s[2] = x
                    s[3] = ALPHA * x + (1 - ALPHA) * s[3]
                    s[0] = c
            for dct, key in ((du, u), (dg, g)):
                s = dct.get(key)
                if s is None:
                    dct[key] = [d, NAN]
                else:
                    s[1] = s[0]; s[0] = d
            # median update
            if not lo or d <= -lo[0]:
                heapq.heappush(lo, -d)
            else:
                heapq.heappush(hi, d)
            if len(lo) > len(hi) + 1:
                heapq.heappush(hi, -heapq.heappop(lo))
            elif len(hi) > len(lo):
                heapq.heappush(lo, -heapq.heappop(hi))
        gm = FALLBACK if not lo else (-lo[0] if len(lo) > len(hi) else 0.5 * (-lo[0] + hi[0]))
        u = user_l[i]; g = grp_l[i]; k = (u, g, tot_l[i])
        row = X[i]
        for off, dct, key in ((0, su, u), (4, sg, g), (8, ss, k)):
            s = dct.get(key)
            if s is not None:
                row[off] = s[0]; row[off + 1] = s[1]; row[off + 2] = s[2]; row[off + 3] = s[3]
            else:
                row[off] = 0.0
        row[12] = np.log1p(gm)
        s = du.get(u)
        if s is not None:
            ph[i] = s[0] if s[1] != s[1] else 0.5 * (s[0] + s[1])
        else:
            s = dg.get(g) if g != -1 else None
            ph[i] = (s[0] if s[1] != s[1] else 0.5 * (s[0] + s[1])) if s is not None else gm
    return X, ph


def build_features(df, H):
    sub = df["submit"].to_numpy(float)
    tot = (df["ninst"].to_numpy(np.int64) * df["gpi"].to_numpy(np.int64))
    hour = (sub // 3600) % 24
    dow = (sub // 86400) % 7
    base = np.column_stack([df["gpi"], df["ninst"], tot, df["treq"], hour, dow, df["user"], df["grp"]]).astype(np.float64)
    return np.hstack([base, H]).astype(np.float32)


def metrics(trace, name, p, d):
    r = p / d
    lp, ld = np.log1p(p), np.log1p(d)
    from scipy.stats import spearmanr
    return [trace, name, len(d), float(np.sqrt(np.mean((lp - ld) ** 2))), float(spearmanr(p, d)[0]),
            float(np.mean(np.abs(r - 1) <= 0.25)), float(np.mean(np.abs(r - 1) <= 0.5)),
            float(np.mean((r >= 0.5) & (r <= 2))), float(np.mean(r < 1)), float(np.mean(r > 1)),
            float(np.median(r))]


def run_predictors(df):
    """df sorted by submit with unified columns. Returns split, p_hist, p_lgbm arrays."""
    import lightgbm as lgb
    n = len(df)
    submit = df["submit"].to_numpy(float); dur = df["dur"].to_numpy(float)
    wait = df["orig_wait"].to_numpy(float)
    tot = df["ninst"].to_numpy(np.int64) * df["gpi"].to_numpy(np.int64)
    H, ph = history_features(submit, dur, wait, df["user"].to_numpy(np.int64), df["grp"].to_numpy(np.int64), tot)
    X = build_features(df, H)
    y = np.log1p(dur).astype(np.float32)
    ntr = int(np.floor(0.6 * n)); nfit = int(np.floor(0.85 * ntr))
    split = np.zeros(n, dtype=np.int64); split[ntr:] = 1
    params = dict(objective="regression", learning_rate=0.1, num_leaves=63, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, max_bin=127,
                  num_threads=2, verbose=-1, seed=1)
    dtr = lgb.Dataset(X[:nfit], y[:nfit], free_raw_data=False)
    dva = lgb.Dataset(X[nfit:ntr], y[nfit:ntr], reference=dtr)
    mdl = lgb.train(params, dtr, num_boost_round=400, valid_sets=[dva],
                    callbacks=[lgb.early_stopping(30, verbose=False)])
    pl = np.empty(n)
    for a in range(0, n, 500000):
        pl[a:a + 500000] = np.expm1(mdl.predict(X[a:a + 500000], num_iteration=mdl.best_iteration))
    return split, np.maximum(ph, 1.0), np.maximum(pl, 1.0), mdl.best_iteration


def main(tdir, qpath=None):
    tdir = tdir.rstrip("/")
    trace = os.path.basename(tdir)
    qpath = qpath or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "pred_quality.csv")
    qpath = os.path.normpath(qpath)
    t0 = time.time()
    jp = os.path.join(tdir, "jobs.csv")
    df = pd.read_csv(jp)
    orig_cols = [c for c in df.columns if c not in NEWCOLS]
    df = df[orig_cols]
    assert (df["submit"].diff().fillna(0) >= 0).all(), "jobs not sorted by submit"
    split, ph, pl, bi = run_predictors(df)
    out = df.copy(); out["split"] = split; out["p_hist"] = ph; out["p_lgbm"] = pl
    out.to_csv(jp + ".tmp", index=False); os.replace(jp + ".tmp", jp)
    ev = split == 1; d = df["dur"].to_numpy(float)[ev]
    rows = [metrics(trace, "p_hist", ph[ev], d), metrics(trace, "p_lgbm", pl[ev], d)]
    old = []
    if os.path.exists(qpath):
        with open(qpath) as f:
            old = [r for r in csv.reader(f)][1:]
        old = [r for r in old if r and r[0] != trace]
    os.makedirs(os.path.dirname(qpath), exist_ok=True)
    with open(qpath, "w", newline="") as f:
        w = csv.writer(f); w.writerow(QCOLS); w.writerows(old); w.writerows(rows)
    open(os.path.join(tdir, "PRED_DONE"), "w").close()
    print(trace, "done in %.0fs, best_iter=%d" % (time.time() - t0, bi))
    for r in rows: print(r)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
