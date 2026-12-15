"""Replay the three L3 policies and their shared reference after preparing the traces."""
import csv, json, os, shlex, subprocess, sys
from pathlib import Path
from statistics import geometric_mean
os.chdir(Path(__file__).resolve().parent)
with open("runs.csv",newline="") as f:
    records=list(csv.DictReader(f))
traces=sorted({r["trace"] for r in records if r["world"]=="nodes"})
if sys.argv[1:]:
    assert set(sys.argv[1:])<=set(traces)
    traces=sys.argv[1:]
def command(trace,rho,pred,option):
    r,=[r for r in records if r["trace"]==trace and r["world"]=="nodes" and
        r["load"]==rho and r["predictor"]==pred and option in r["command"]]
    return shlex.split(r["command"])
tasks=[]
for t in traces:
    for rho in ("0.85","0.95"):
        ref=command(t,rho,"oracle","--order fifo --queue greedy")
        direct=command(t,rho,"p_lgbm","--order spjf --queue strict --place first")
        work=direct.copy()
        # Preserve the archived infinite-weight key, including its floating-point scaling.
        k=work.index("--order")+1
        work[k:k+1]=["boost","--metric","work","--beta","inf"]
        full=command(t,rho,"p_lgbm","--order boost --metric work --beta 16 --queue easy --place pack")
        tasks.append((t,rho,[ref,direct,work,full]))
Path("results_w0").mkdir(exist_ok=True)
with open("results_w0/replay.jsonl","w") as f:
    for t,rho,cmds in tasks:
        for c in cmds[:2]:
            x=c.copy()
            x[x.index("--jobs")+1]=f"data/unified/{t}/jobs.csv"
            item=dict(trace=t,cmd=shlex.join(x))
            if c is cmds[0]:
                item['wait_mean']=float(next(r['seconds'] for r in records if shlex.split(r['command'])==c))
            print(json.dumps(item),file=f)
for phase in ("refs","preds"):
    subprocess.run([sys.executable,"src/exp/closed_prep.py",phase],check=True)
ratios={"0.85":[],"0.95":[]}
for t,rho,cmds in tasks:
    means=[json.loads(subprocess.check_output(c,text=True).splitlines()[-1])["wait_mean"] for c in cmds]
    print(t,rho,means,flush=True)
    ratios[rho].append([x/means[0] for x in means[1:]])
for rho,values in ratios.items():
    print(rho, [geometric_mean(v) for v in zip(*values)])
