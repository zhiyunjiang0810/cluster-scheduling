"""Choose from simulated history alone. Do not read actual.csv."""
from pathlib import Path
from collections import defaultdict, Counter
from decimal import Decimal as D
import csv,hashlib,json
root=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256((root/p).read_bytes()).hexdigest()
def save(p,rows):
 with (root/p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 r=defaultdict(dict)
 for a in csv.DictReader((root/'sim/forecast.csv').open()):
  group=r[a['trace'],int(a['week'])]
  k=(int(a['lag']),int(a['reset']),a['policy'])
  assert k not in group and k[0] in range(1,5)
  group[k]=a
 out=[]
 for (tr,i),data in sorted(r.items()):
  assert len(data)==16 and len({(a['cut'],a['running'],a['queued'],a['occupied']) for a in data.values()})==1
  for l in range(1,5):assert len({(v['n'],v['missing'])for k,v in data.items() if k[0]==l})==1
  aa=data[1,0,'F']
  rec=dict(trace=tr,week=i,cut=aa['cut'],running=aa['running'],queued=aa['queued'],missing=sum(int(data[l,0,'F']['missing']) for l in range(1,5)))
  for q,k in [(1,'reset'),(0,'keep')]:
   if any(int(a['n'])==0 for a in data.values()):
    rec.update({k+'_'+x+'_'+p:'' for p in 'FT' for x in ['mean','p99']})
    rec[k]='F';continue
   for p in 'FT':
    for x in ['mean','p99']:
     rec[k+'_'+x+'_'+p]=sum(D(data[l,q,p][x]) for l in range(1,5))/4
   b=lambda x,p:rec[k+'_'+x+'_'+p]
   rec[k]='T' if b('mean','F')>0 and 100*b('mean','T')<=95*b('mean','F') and 100*b('p99','T')<=110*b('p99','F') else 'F'
  out.append(rec)
 assert len(out)==46
 save('locked.csv',out)
 dig={k:sha(k) for k in ['sim/Roll.cs','sim/forecast.csv','choose.py','locked.csv']}
 if (root/'sealed.json').exists():assert dig==json.loads((root/'sealed.json').read_text())
 else:(root/'sealed.json').write_text(json.dumps(dig,indent=2))
 print(dig,Counter((a['reset'],a['keep'])for a in out))
if __name__=='__main__':main()
