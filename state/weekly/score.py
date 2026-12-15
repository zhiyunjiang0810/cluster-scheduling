"""Unblind scored weeks only after verifying locked choices. Python standard library."""
import csv,statistics as st,collections as co,math,json,sys
from choose import save,sha,root
for k,v in json.loads((root/'sealed.json').read_text()).items():assert sha(k)==v,k
def read(p):return list(csv.DictReader((root/p).open()))
locked=read('locked.csv')
d={(a['trace'],a['week'],a['reset'],a['policy']):a for a in read("sim/actual.csv")}
assert len(d)==184
H=co.defaultdict(co.Counter)
if (root/'sim/hist.csv').exists():
 for a in read('sim/hist.csv'):
  if a['reset']=='0':H[a['trace'],a['week'],a['policy'],a['group']][float(a['wait'])]+=int(a['count'])
def tail(h):
 n=sum(h.values())
 if not n:return None
 q=(n-1)*.99;p=int(q)
 def val(i):
  for x in sorted(h):
   if i<h[x]:return x
   i-=h[x]
  assert False
 a=val(p);return a+(q-p)*(val(min(n-1,p+1))-a)
def get(z,p,reset='0'):return d[z['trace'],z['week'],reset,p]
def source(z):return z['trace'].split('_')[0]
def f(z,p,x):return float(get(z,p)[x])
def guard(a,b,pa,pb):return a>0 and b<=.95*a and pb<=1.10*pa
w=[]
for z in locked:
 a,b=get(z,'F'),get(z,'T')
 for p in 'FT':
  for r in ['0','1']:
   u=get(z,p,r)
   assert all(u[k]==z[k]for k in ['cut','running','queued']) and u['n']==a['n']
 if int(a['n'])==0:
  print('excluded',z['trace'],z['week']);continue
 x,y=float(a['mean']),float(b['mean']);px,py=float(a['p99']),float(b['p99'])
 z.update(n=int(a['n']),F=x,T=y,F99=px,T99=py,oldF=a['old'],oldT=b['old'],costly=int(y>x and y>=1.05*x),benefit=int(y<x and y<=.95*x),safe=int(guard(x,y,px,py)),oracle='T' if y<x else 'F',gain=(x if z['reset']=='F' else y)-(x if z['keep']=='F' else y))
 z['source']=source(z)
 w.append(z)
 if z['reset']!=z['keep']:print(z['trace'],z['week'],z['running'],z['queued'],z['reset']+'->'+z['keep'],z['n'],*(round(q,3)for q in [x,y,px,py,z['gain']]))
save('weeks.csv',w)
def summarize(tag,rows,pick):
 def sel(z):return pick if pick in ('F','T') else z[pick]
 def tot(k):return sum(f(z,sel(z),k)for z in rows)
 n=sum(z['n']for z in rows)
 vals=[z[sel(z)]for z in rows]
 out=dict(group=tag,choice=pick,weeks=len(rows),jobs=n,switches=sum(sel(z)=='T'for z in rows),errors=sum(z['costly'] for z in rows if sel(z)=='T'),missed=sum(z['safe']for z in rows if sel(z)=='F'),missed_mean=sum(z['benefit']for z in rows if sel(z)=='F'),weekly=st.mean(vals),pooled=tot('sumwait')/n,week_p99=st.mean(f(z,sel(z),'p99')for z in rows),old=tot('old'),workweighted=tot('sumwaitwork')/tot('sumwork'))
 if H:
  h=co.Counter()
  for g in ['single','multi']:
   hh=co.Counter()
   for z in rows:
    r=H[z['trace'],z['week'],sel(z),g]
    assert sum(r.values())==int(get(z,sel(z))[g+'_n'])
    hh.update(r)
   out[g+'_p99']=tail(hh); h.update(hh)
  assert sum(h.values())==n
  out['all_p99']=tail(h)
 return out
out=[]
for tag in ['ALL']+sorted({z['source']for z in w})+['without_'+g for g in sorted({z['source'] for z in w})]+sorted({z['trace']for z in w if '_'in z['trace']}):
 rows=[z for z in w if tag in ('ALL',z['source'],z['trace']) or tag.startswith('without_') and z['source']!=tag[8:]]
 for p in ['reset','keep','F','T','oracle']:
  r=summarize(tag,rows,p)
  if tag=='ALL' or p in ('reset','keep') and (tag in ['acme','helios','gaia','polaris'] or 'without' in tag):print(' '.join(str(round(v,3) if isinstance(v,float) else v)for v in r.values()))
  out.append(r)
save('scores.csv',out)
print('weekly ties',sum(z['F']==z['T'] for z in w),'zero both',sum(z['F']==z['T']==0 for z in w))
