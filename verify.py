"""Recompute selected results from recorded simulation outputs."""
import csv, math, random, shutil, sys, tempfile, subprocess
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean
from decimal import Decimal

if not __debug__:
    raise RuntimeError("Run Python without -O to enable validation")
root = Path(__file__).resolve().parent
def rows(path):
    with (root/path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def resource():
    data = rows("resource/runs.csv")
    for rho, target in zip(("0.85","0.95"),[(3.16,.95,.86),(4.60,.85,.82)]):
        def select(key, pred):
            res = [r for r in data if r["load"]==rho and r["world"]=="nodes"
                   and r["predictor"]==pred and key in r["command"]]
            assert len(res)==len({r["trace"] for r in res})==8
            return {r["trace"]:float(r["seconds"]) for r in res}
        base=select("--order fifo --queue greedy","oracle")
        direct=select("--order spjf --queue strict --place first","p_lgbm")
        adapted=select("--order boost --metric work --beta 16 --queue easy --place pack","p_lgbm")
        factor,=[r for r in rows("resource/factorial.csv") if
                 [r[k] for k in ("rho","queue","size","place","repredict","beta")]
                 ==[rho,"strict","work","first","none","inf"]]
        def ratio(v):
            return geometric_mean(v[t]/base[t] for t in base)
        values=[ratio(direct), geometric_mean(float(factor["r_"+t]) for t in base), ratio(adapted)]
        print("Resource ratios",rho,*(f"{v:.2f}" for v in values))
        assert tuple(round(v,2) for v in values)==target

def state():
    cases=defaultdict(dict)
    for r in rows("state/switches.csv"):
        if r["trace"] in ("gaia","polaris") or r["prior"]!="F" or int(r["ppm"]):continue
        cases[r["trace"],r["load"],r["b"]][r["reset"],r["next"]]=Decimal(r["mean"])
    def difference(p,s):
        return p[s,"T"]-p[s,"F"]
    flips=sum(difference(p,"0")*difference(p,"1")<0 for p in cases.values())
    print("Retained versus reset", flips, "of",len(cases))
    assert (flips,len(cases))==(13,42)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"weekly"
        shutil.copytree(root/"state/weekly",p)
        for f in ("choose.py","score.py","factor.py"):
            subprocess.run([sys.executable,"-B",f],cwd=p,check=True,stdout=subprocess.DEVNULL)
        for name in ("locked.csv","scores.csv","factor_scores.csv"):
            old=rows("state/weekly/"+name)
            new=rows(p/name)
            assert len(old)==len(new)
            for a,b in zip(old,new):
                for k in a:
                    if a[k]!=b[k]:assert math.isclose(float(a[k]),float(b[k]),rel_tol=1e-10,abs_tol=1e-9),(name,k)
        print("Weekly decisions, scores and service-time checks agree over",len(rows(p/"locked.csv")),"weeks")

def weights():
    def key(r):return (r['trace'],int(r['block']),float(r['load']))
    signs={key(r):{r["beta_"+str(2**i)] for i in range(9)} for r in rows("weights/figure/signs.csv")}
    draws=defaultdict(set)
    pairs=rows('weights/data/pairs.csv')
    seed=int((root/'weights/data/random_seed.txt').read_text().strip())
    rng=random.Random(seed)
    stream={k:[2**(8*rng.getrandbits(53)/2**53) for i in range(131)] for k in sorted(signs)}
    for r in pairs:
        f,t=Decimal(r['F']),Decimal(r['T'])
        assert math.isclose(float(r['beta']),stream[key(r)][int(r['index'])],rel_tol=1e-14)
        draws[key(r)].add("C" if f<t else "T" if t<f else "=")
    unanimous={k for k,v in signs.items() if v in ({"C"},{"T"})}
    lost=sum(bool((draws[k]-{"="})-signs[k]) for k in unanimous)
    print("Grid winners losing at sampled weights",lost,"of",len(unanimous),"using",len(pairs),"pairs")
    assert (len(signs),len(draws),len(pairs),len(unanimous),lost)==(42,42,2003,18,9)
    subprocess.run([sys.executable,"-B",root/"weights/screen/check.py"],check=True)
if __name__=="__main__":
    resource()
    state()
    weights()
