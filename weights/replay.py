"""Run the stopped pairs from prepared test streams under Windows."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv,sys,subprocess,math
from collections import defaultdict
from engine.split import prepare
here=Path(__file__).resolve().parent
source=here.parent/'state/inputs/cutoff_inputs'
groups=defaultdict(list)
for r in csv.DictReader((here/'data/pairs.csv').open()):
    groups[r['trace'],r['block'],r['load']].append(r)
with TemporaryDirectory() as tmp:
    dst=Path(tmp)
    count=0
    for (t,b,load),rows in sorted(groups.items()):
        if sys.argv[1:] and t not in sys.argv[1:]:continue
        if not (dst/(t+'_1.bin')).exists():
            prepare(t,source/(t+'.bin'),source/(t+'.meta'),source/'lgb'/(t+'.bin'),dst)
        betas=','.join(r['beta'] for r in rows)
        output=subprocess.check_output([here/'Query.exe',t+'_'+b+'.bin',load,betas],cwd=dst,text=True)
        actual=list(csv.reader(output.splitlines()))
        assert len(rows)==len(actual),(t,b,load)
        for r,v in zip(rows,actual):
            for k,x in zip('index beta nF F F99 nT T T99'.split(),v,strict=True):
                assert math.isclose(float(r[k]),float(x),rel_tol=1e-8,abs_tol=1e-7),(t,b,load,k,x,r[k])
        count+=len(rows)
        print(t,b,load,len(rows),flush=True)
    assert count>0
    print('Pairs checked',count)
