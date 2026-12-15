"""Standalone audit of reported policy results from compact CSVs. Python 3.10+."""
import math, csv, collections, os, statistics, hashlib
from pathlib import Path
from decimal import Decimal as D
os.chdir(Path(__file__).resolve().parent)
def read(name):
 with open(name+'.csv',newline='',encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def case(r):return r['trace'],int(r['block']),r['load']
def pair(r):
 assert abs(float(r['beta'])/float(r['weight'])-1)<1.e-14
 return [[D(r[p]),D(r[p+'99'])]for p in 'FT']
def eligible(x):
 u,v=sorted(range(2),key=lambda i:x[i][0])
 a,p=x[u];b,q=x[v]
 return u if (a<b and a<=D('.95')*b and p<=D('1.10')*q) else None
def bad(x,i):
 return i is not None and x[i][0]>x[1-i][0] and x[i][0]>=x[1-i][0]*D('1.05')
def label(i):return '-'if i is None else 'FT'[i]
def letters(name,k):
 fixed=[16.,1.,256.]
 if name=='Never':return []
 if name=='Gate':return fixed[:1]
 if name=='Ends':return fixed
 n=int(name[4:])
 if name.startswith('Grid'):return fixed+[2**(8*j/(n-1))for j in range(1,n-1)if j!=(n-1)//2]
 return fixed+[draws[k][i]for i in range(1,n-2)]
def decide(r,k,name):
 weights=letters(name,k)
 if not weights:return None,0,None
 z=eligible(r[16])
 if z is None:return None,1,None
 for n,w in enumerate(weights[1:],2):
  if bad(r[w],z):return None,n,w
 return z,len(weights),None
def index(rows):
 d=collections.defaultdict(dict)
 for r in rows:
  k=case(r);w=float(r['weight'])
  assert w not in d[k]
  d[k][w]=pair(r)
 return d
draws=collections.defaultdict(dict)
for r in read('draws'):draws[case(r)][int(r['index'])]=float(r['beta'])
assert len(draws)==28 and all(len(d)==32 for d in draws.values())
input=index(read('cells'))
choice=read('choices');rows=read('decisions')
assert len(choice)==len(rows)==196
expected={}
for ch,r in zip(choice,rows):
 assert all(ch[z]==r[z] for z in ch)
 t,b,l=k=case(r)
 outcome=input[t,b+1,l][16]
 x,n,w=decide(input[k],k,r['policy'])
 assert r['recommend']==label(x) and int(r['queries'])==n
 assert (float(r['veto']) if r['veto'] else None)==w
 assert int(r['harm'])==bad(outcome,x) and int(r['issue'])==(x is not None)
 assert r['gate']==label(eligible(input[k][16]))
 for i,p in enumerate('FT'):
  y=i if x is None else x
  assert r[p+'policy']==label(y)
  assert int(r[p+'bad'])==(y!=i and bad(outcome,y))
  assert int(r[p+'switch'])==(y!=i)
  assert int(r[p+'miss'])==(x is None and bad(outcome,i))
  assert [D(r[p+'mean']),D(r[p+'tail'])]==outcome[y]
  assert [D(r['test'+p]),D(r['test'+p+'99'])]==outcome[i]
  assert [D(r[p]),D(r[p+'99'])]==input[k][16][i]
 expected[k,r['policy']]=r
def subgroup(k,s):
 t,b,l=k;u=t.split('_')[0]
 return s in ['all',t,u,l,u+'_'+l,'B'+str(b+1)]
for q in read('summary'):
 vals=[v for (k,m),v in expected.items()if m==q['policy'] and subgroup(k,q['group'])]
 assert len(vals)==int(q['N'])
 for z in ['harm','queries','Fswitch','Tswitch','Fbad','Tbad','Fmiss','Tmiss','issued']:
  assert sum(int(v['issue' if z=='issued'else z])for v in vals)==int(q[z])
 for p in 'FT':
  m=statistics.geometric_mean(float(v[p+'mean'])/float(v['test'+p])for v in vals)
  assert math.isclose(m,float(q[p+'meanRelative']),rel_tol=1e-13)
print('Checked 196 decisions and group totals from compact raw cells.')
for q in read('earth'):
 i=q['ppm'];k='helios_earth',3,'0.95'
 d={float(r['weight']):pair(r)for r in read('earth_probe')+read('earth_base') if r['ppm']==i and r.get('block','3')=='3'}
 u,=[pair(r) for r in read('earth_base')if r['ppm']==i and r['block']=='4']
 assert len(d)==67 and math.isclose(float(u[1][0]/u[0][0]),float(q['testTF']))
 assert math.isclose(float(d[draws[k][27]][1][0]/d[draws[k][27]][0][0]),float(q['oldWitnessTF']))
 for m in ['Grid35','Rand35']:
  v,n,w=decide(d,k,m)
  assert label(v)==q[m] and bad(u,v)==int(q[m+'Bad'])
  assert (float(q[m+'First']) if q[m+'First']else None)==w
  assert int(q[m+'Count'])==sum(bad(d[z],eligible(d[16]))for z in letters(m,k)[1:])
print('Checked 4 perturbations of the sole differing case with full re-selection.')

