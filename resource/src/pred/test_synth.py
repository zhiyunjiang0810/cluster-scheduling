"""Synthetic trace + causality test. Run: python3 src/pred/test_synth.py"""
import os, sys, tempfile, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predict

def synth(n, seed=0):
    r = np.random.default_rng(seed)
    submit = np.sort(r.uniform(0, 30 * 86400, n))
    user = r.integers(0, 300, n); grp = user % 17
    gpi = r.choice([25, 50, 100], n, p=[.1, .1, .8]); ninst = r.choice([1, 1, 1, 2, 4, 8], n)
    base = r.normal(6, 1.5, 300)
    dur = np.exp(base[user] + 0.3 * np.log(ninst) + r.normal(0, .7, n)) + 1
    wait = np.where(r.random(n) < .05, -1, r.exponential(300, n))
    return pd.DataFrame(dict(jid=np.arange(n), submit=submit, dur=dur, ninst=ninst, gpi=gpi, treq=-1,
        user=user, grp=grp, state=1, orig_wait=wait))

def causal_test(df):
    sub = df.submit.to_numpy(); dur = df.dur.to_numpy(); w = df.orig_wait.to_numpy()
    tot = (df.ninst * df.gpi).to_numpy()
    f = lambda d: predict.history_features(sub, d, w, df.user.to_numpy(), df.grp.to_numpy(), tot)
    X0, p0 = f(dur)
    T = sub[len(sub) // 2]
    fin = sub + np.maximum(w, 0) + dur
    d2 = dur.copy(); m = fin > T
    d2[m] = dur[m] * 3 + 100            # larger -> finish stays after T
    assert (sub + np.maximum(w, 0) + d2 > T)[m].all()
    X1, p1 = f(d2)
    before = sub < T
    assert np.allclose(X0[before], X1[before], equal_nan=True) and np.allclose(p0[before], p1[before])
    assert not np.allclose(p0[~before], p1[~before])
    print("causality test OK (%d jobs before T unchanged)" % before.sum())

if __name__ == "__main__":
    df = synth(20000); causal_test(df)
    d = tempfile.mkdtemp(); td = os.path.join(d, "synth"); os.makedirs(td)
    df.to_csv(os.path.join(td, "jobs.csv"), index=False)
    predict.main(td, os.path.join(d, "q.csv"))
    out = pd.read_csv(os.path.join(td, "jobs.csv"))
    assert list(out.columns) == list(df.columns) + ["split", "p_hist", "p_lgbm"]
    assert (out[["p_hist", "p_lgbm"]] >= 1).all().all() and out.split.sum() == 8000
    assert os.path.exists(os.path.join(td, "PRED_DONE")); print("format OK")
    big = synth(1800000, 1); t = time.time()
    import resource
    split, ph, pl, bi = predict.run_predictors(big)
    print("1.8M rows: %.0fs, maxrss %.1f GB" % (time.time() - t, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
