#!/usr/bin/env python3
"""Censoring-aware duration predictor.

The baseline predictor (predict.py) describes a user by the jobs that have FINISHED before the new job
is submitted. Long jobs finish late, so that history is biased towards short jobs. Here the same
LightGBM model also sees what the scheduler knows at submission time about jobs that are still running
or waiting: how many of the user's jobs are running, how long the oldest and the average one has been
running, how many are waiting, and how the current batch of submissions looks. Start and finish times
are the recorded ones (submit + orig_wait, + dur), as for the baseline's history features.

Usage: python3 src/pred/predict_cens.py data/unified/<trace> out.csv
Writes jid, split, p_cens (seconds) for every row; split is the 60/40 split of predict.py.
"""
import heapq, sys, os, time
from collections import deque
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predict as P


def censor_features(submit, dur, wait, user, key):
    """Rows sorted by submit. Per row, state at its submission time (recorded schedule)."""
    n = len(submit)
    start = submit + np.maximum(wait, 0.0)
    fin = start + dur
    o_s = np.argsort(start, kind="stable").tolist()
    o_f = np.argsort(fin, kind="stable").tolist()
    st_l, fi_l, sub_l, u_l, k_l = start.tolist(), fin.tolist(), submit.tolist(), user.tolist(), key.tolist()
    done = [False] * n
    cnt_u, sum_u, heap_u, started_u, subm_u, last_u, recent_u = {}, {}, {}, {}, {}, {}, {}
    cnt_k, sum_k, heap_k = {}, {}, {}
    X = np.zeros((n, 9), dtype=np.float64)
    ps = pf = 0
    for i in range(n):
        t = sub_l[i]
        while ps < n and st_l[o_s[ps]] <= t:
            j = o_s[ps]; ps += 1
            u = u_l[j]; k = k_l[j]; s = st_l[j]
            cnt_u[u] = cnt_u.get(u, 0) + 1; sum_u[u] = sum_u.get(u, 0.0) + s
            heapq.heappush(heap_u.setdefault(u, []), (s, j))
            started_u[u] = started_u.get(u, 0) + 1
            cnt_k[k] = cnt_k.get(k, 0) + 1; sum_k[k] = sum_k.get(k, 0.0) + s
            heapq.heappush(heap_k.setdefault(k, []), (s, j))
        while pf < n and fi_l[o_f[pf]] <= t:
            j = o_f[pf]; pf += 1
            u = u_l[j]; k = k_l[j]; s = st_l[j]
            cnt_u[u] -= 1; sum_u[u] -= s; cnt_k[k] -= 1; sum_k[k] -= s
            done[j] = True
        u = u_l[i]; k = k_l[i]
        row = X[i]
        c = cnt_u.get(u, 0)
        h = heap_u.get(u)
        while h and done[h[0][1]]:
            heapq.heappop(h)
        row[0] = c
        row[1] = np.log1p(t - h[0][0]) if h else 0.0            # oldest running job of the user
        row[2] = np.log1p(max(t - sum_u[u] / c, 0.0)) if c > 0 else 0.0   # mean elapsed of its running jobs
        row[3] = subm_u.get(u, 0) - started_u.get(u, 0)           # its jobs waiting (submitted, not started)
        row[4] = np.log1p(t - last_u[u]) if u in last_u else -1.0  # time since its previous submission
        dq = recent_u.setdefault(u, deque())
        while dq and dq[0] < t - 3600.0:
            dq.popleft()
        row[5] = len(dq)                                          # its submissions in the last hour
        c2 = cnt_k.get(k, 0)
        h2 = heap_k.get(k)
        while h2 and done[h2[0][1]]:
            heapq.heappop(h2)
        row[6] = c2
        row[7] = np.log1p(t - h2[0][0]) if h2 else 0.0
        row[8] = np.log1p(max(t - sum_k[k] / c2, 0.0)) if c2 > 0 else 0.0
        subm_u[u] = subm_u.get(u, 0) + 1; last_u[u] = t; dq.append(t)
    return X


def main(tdir, out):
    import lightgbm as lgb
    t0 = time.time()
    df = pd.read_csv(os.path.join(tdir, "jobs.csv"))
    assert (np.diff(df["submit"].to_numpy(float)) >= 0).all(), "rows must be sorted by submit"
    n = len(df)
    submit = df["submit"].to_numpy(float); dur = df["dur"].to_numpy(float); wait = df["orig_wait"].to_numpy(float)
    user = df["user"].to_numpy(np.int64); grp = df["grp"].to_numpy(np.int64)
    tot = df["ninst"].to_numpy(np.int64) * df["gpi"].to_numpy(np.int64)
    H, _ = P.history_features(submit, dur, wait, user, grp, tot)
    key = (user * 1000003 + grp * 1009 + tot) % (2 ** 61)
    Cx = censor_features(submit, dur, wait, user, key)
    X = np.hstack([P.build_features(df, H), Cx.astype(np.float32)]).astype(np.float32)
    y = np.log1p(dur).astype(np.float32)
    ntr = int(np.floor(0.6 * n)); nfit = int(np.floor(0.85 * ntr))
    split = np.zeros(n, dtype=np.int64); split[ntr:] = 1
    params = dict(objective="regression", learning_rate=0.1, num_leaves=63, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, max_bin=127,
                  num_threads=1, verbose=-1, seed=1)
    dtr = lgb.Dataset(X[:nfit], y[:nfit], free_raw_data=False)
    dva = lgb.Dataset(X[nfit:ntr], y[nfit:ntr], reference=dtr)
    mdl = lgb.train(params, dtr, num_boost_round=400, valid_sets=[dva], callbacks=[lgb.early_stopping(30, verbose=False)])
    p = np.maximum(np.expm1(mdl.predict(X, num_iteration=mdl.best_iteration)), 1.0)
    pd.DataFrame(dict(jid=df["jid"].to_numpy(), split=split, p_cens=p)).to_csv(out, index=False)
    te = split == 1
    if "split" in df.columns:
        assert (df["split"].to_numpy() == split).all(), "split differs from the stored one"
    imp = mdl.feature_importance(importance_type="gain")
    names = ["gpi", "ninst", "tot", "treq", "hour", "dow", "user", "grp"] + ["h%d" % k for k in range(H.shape[1])] + \
            ["run_u", "oldest_u", "meanel_u", "wait_u", "dt_prev_u", "sub1h_u", "run_k", "oldest_k", "meanel_k"]
    top = sorted(zip(imp / imp.sum(), names), reverse=True)[:8]
    rmsle = lambda q: float(np.sqrt(np.mean((np.log1p(q[te]) - np.log1p(dur[te])) ** 2)))
    print("%s: n=%d best_iter=%d  RMSLE test: censor-aware %.3f, stored p_lgbm %.3f  top gain: %s  (%.0f s)" % (
        os.path.basename(tdir), n, mdl.best_iteration, rmsle(p), rmsle(df["p_lgbm"].to_numpy(float)),
        ", ".join("%s %.2f" % (nm, v) for v, nm in top), time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"), sys.argv[2])
