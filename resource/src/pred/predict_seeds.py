#!/usr/bin/env python3
"""LightGBM duration predictor trained with several training seeds.

usage: python3 predict_seeds.py <trace> [seed ...]        (default seeds 1 2 3 4 5)

Same features, split, parameters and early stopping as predict.py; only the LightGBM `seed`
changes (it seeds the row and feature sampling).  Nothing under data/unified is written.
Output:
  data/derived/predseed/<trace>/jobs.csv      unified jobs.csv plus one column p_lgbm_s<seed> per seed
  data/derived/predseed/<trace>/nodes.csv     symlink to the unified file (also meta.json)
  results/pred_quality_seeds.csv              one row per trace and seed (same columns as pred_quality.csv,
                                              plus best_iter, pairs, conc_all, max_rel_diff_vs_stored)
Seed 1 is the seed of predict.py; its column is compared with the stored p_lgbm.
"""
import os, sys, time, csv
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import predict as P                                             # noqa: E402

QCOLS = P.QCOLS + ["seed", "best_iter", "pairs", "conc_all", "max_rel_diff_vs_stored"]


def pair_conc(e, col, window=3600, nsamp=40000, seed=0):
    """Share of sampled pairs of jobs submitted within `window` seconds of each other (whole cluster)
    that the predictor orders correctly; prediction ties count one half.  Same sampling as the
    'whole cluster, 1 h' rows of results/pred_pair_concordance.csv (notebook cell 53)."""
    rng = np.random.default_rng(seed)
    g = e.sort_values(["all", "submit"])
    s = g["submit"].values; p = g[col].values; d = g["dur"].values
    idx = rng.integers(0, len(g), size=min(nsamp, len(g)))
    Pp, Dd = [], []
    for i in idx:
        hi = np.searchsorted(s, s[i] + window, side="right")
        if hi - i < 2:
            continue
        k = rng.integers(i + 1, hi)
        Pp.append((p[i], p[k])); Dd.append((d[i], d[k]))
    Pp = np.array(Pp); Dd = np.array(Dd)
    ok = Dd[:, 0] != Dd[:, 1]
    conc = ((Pp[:, 0] < Pp[:, 1]) == (Dd[:, 0] < Dd[:, 1])) | 0
    val = np.where(Pp[:, 0] == Pp[:, 1], 0.5, conc)
    return int(ok.sum()), float(val[ok].mean())


def main(trace, seeds):
    import lightgbm as lgb
    t0 = time.time()
    src = os.path.join(ROOT, "data", "unified", trace)
    dst = os.path.join(ROOT, "data", "derived", "predseed", trace)
    os.makedirs(dst, exist_ok=True)
    full = pd.read_csv(os.path.join(src, "jobs.csv"))
    df = full[[c for c in full.columns if c not in P.NEWCOLS]]
    assert (df["submit"].diff().fillna(0) >= 0).all(), "jobs not sorted by submit"
    n = len(df)
    submit = df["submit"].to_numpy(float); dur = df["dur"].to_numpy(float)
    wait = df["orig_wait"].to_numpy(float)
    tot = df["ninst"].to_numpy(np.int64) * df["gpi"].to_numpy(np.int64)
    H, ph = P.history_features(submit, dur, wait, df["user"].to_numpy(np.int64), df["grp"].to_numpy(np.int64), tot)
    X = P.build_features(df, H)
    y = np.log1p(dur).astype(np.float32)
    ntr = int(np.floor(0.6 * n)); nfit = int(np.floor(0.85 * ntr))
    split = np.zeros(n, dtype=np.int64); split[ntr:] = 1
    assert (split == full["split"].to_numpy()).all(), "split differs from the stored one"
    out = full.copy()
    ev = split == 1
    e = pd.DataFrame(dict(submit=submit[ev], dur=dur[ev])); e["all"] = 0
    qrows = []
    for seed in seeds:
        params = dict(objective="regression", learning_rate=0.1, num_leaves=63, min_data_in_leaf=50,
                      feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, max_bin=127,
                      num_threads=2, verbose=-1, seed=int(seed))
        dtr = lgb.Dataset(X[:nfit], y[:nfit], free_raw_data=False)
        dva = lgb.Dataset(X[nfit:ntr], y[nfit:ntr], reference=dtr)
        mdl = lgb.train(params, dtr, num_boost_round=400, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(30, verbose=False)])
        pl = np.empty(n)
        for a in range(0, n, 500000):
            pl[a:a + 500000] = np.expm1(mdl.predict(X[a:a + 500000], num_iteration=mdl.best_iteration))
        pl = np.maximum(pl, 1.0)
        col = f"p_lgbm_s{seed}"
        out[col] = pl
        stored = full["p_lgbm"].to_numpy(float)
        mrd = float(np.max(np.abs(pl - stored) / np.maximum(stored, 1.0)))
        e[col] = pl[ev]
        pairs, conc = pair_conc(e, col)
        q = P.metrics(trace, col, pl[ev], dur[ev]) + [int(seed), int(mdl.best_iteration), pairs, conc, mrd]
        qrows.append(q)
        print(trace, "seed", seed, "best_iter", mdl.best_iteration, "RMSLE %.4f Spearman %.4f conc %.4f" % (q[3], q[4], conc),
              "| max rel diff vs stored p_lgbm %.3g" % mrd, flush=True)
    tmp = os.path.join(dst, "jobs.csv.tmp")
    out.to_csv(tmp, index=False); os.replace(tmp, os.path.join(dst, "jobs.csv"))
    for f in ("nodes.csv", "meta.json"):
        a, b = os.path.join(src, f), os.path.join(dst, f)
        if os.path.exists(a) and not os.path.lexists(b):
            os.symlink(a, b)
    qpath = os.path.join(ROOT, "results", "pred_quality_seeds.csv")
    old = []
    if os.path.exists(qpath):
        with open(qpath) as f:
            old = [r for r in csv.reader(f)][1:]
        old = [r for r in old if r and not (r[0] == trace and int(r[QCOLS.index("seed")]) in set(map(int, seeds)))]
    with open(qpath, "w", newline="") as f:
        w = csv.writer(f); w.writerow(QCOLS); w.writerows(old); w.writerows(qrows)
    print(trace, "done in %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], [int(s) for s in sys.argv[2:]] or [1, 2, 3, 4, 5])
