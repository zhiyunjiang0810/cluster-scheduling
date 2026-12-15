"""Average over the finite grid only. This is a descriptive calculation."""
from pathlib import Path
import subprocess,os,csv
from math import comb
from itertools import combinations
from fractions import Fraction
from guides import pchip
os.chdir(Path(__file__).resolve().parent)
rows=list(csv.DictReader(open('signs.csv',encoding='utf8')))
assert len(rows)==len({(r['trace'],r['block'],r['load'])for r in rows})==42
byblock={b:[[r['beta_'+str(2**j)] for j in range(9)] for r in rows if int(r['block'])==b] for b in (2,3,4)}
assert all(len(cases)==14 for cases in byblock.values())
def detected(q,idx):
    return {'C','T'} <= {q[i] for i in idx}
def count(q,k):
    tree=q.count('T');constant=q.count('C');tie=q.count('=')
    assert tree+constant+tie==9
    # Inclusion-exclusion over subsets missing either strict winner.
    return comb(9,k)-comb(9-tree,k)-comb(9-constant,k)+comb(tie,k)
sums={}
for k in range(1,10):
    sets=list(combinations(range(9),k))
    for b,cases in byblock.items():
        n=sum(detected(q,idx) for q in cases for idx in sets)
        assert n==sum(count(q,k)for q in cases)
        sums[b,k]=n
assert sum(sums[b,9] for b in byblock)==22
with open('subset_results.csv','w',encoding='utf8',newline='') as file:
    w=csv.writer(file)
    w.writerow(['k','subsets','hits_b2','hits_b3','hits_b4','mean_b2','mean_b3','mean_b4','mean_total'])
    for k in range(1,10):
        n=comb(9,k)
        tot=[sums[b,k] for b in byblock]
        w.writerow([k,n]+tot+[x/n for x in tot]+[sum(tot)/n])
tex=[]
for b,name in ((2,'two'),(4,'four'),(3,'three')):
    vals=[sums[b,k]/comb(9,k) for k in range(1,10)]
    tex.append(r'\draw[line'+name+'] '+pchip(vals)+';')
    for j,v in enumerate(vals):
        if j:
            tex.append(r'\mark'+name+f'{{{j}}}{{{v:.9f}}}')
tex.append(r'\draw[fill=ink,draw=white,line width=.36bp] (0,0) circle[radius=2.03bp];')
Path('points.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
subprocess.run(['pdflatex','-interaction=batchmode','-halt-on-error','-no-shell-escape','Grid_subsets.tex'],check=True)
