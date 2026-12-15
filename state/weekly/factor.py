from score import *
from decimal import Decimal as D
box={}
for a in read('sim/cross.csv')+[dict(branch='reset',**a) for k in ['forecast','actual'] for a in read('sim/'+k+'.csv') if a['reset']=='1']:
 key=(a['trace'],a['week'],int(a['lag']),a['branch'],a['policy'])
 assert key not in box
 box[key]=a
assert len(box)==2300
allchoices=[];ss=[]
for row,lags in [('past',[1,2,3,4]),('next',[0])]:
 for col in ['reset','est','run','queue','both']:
  picker=row+'_'+col
  for z in w:
   def stat(p,x):return sum(D(box[z['trace'],z['week'],l,col,p][x])for l in lags)/len(lags)
   a,b,pa,pb=[stat(p,x)for x in ['mean','p99']for p in 'FT']
   decision='T' if a>0 and b*100<=a*95 and pb*100<=pa*110 else 'F'
   if row=='past' and col in ('reset','est'):assert decision==z['reset' if col=='reset' else 'keep']
   if row=='next' and col=='both':assert (decision=='T')==bool(z['safe'])
   z[picker]=decision
   allchoices.append(dict(trace=z['trace'],week=z['week'],input=row,old=col,F=a,T=b,F99=pa,T99=pb,decision=decision,costly=int(decision=='T' and z['costly']),miss=int(decision=='F' and z['safe']),actualF=z['F'],actualT=z['T'],actualF99=z['F99'],actualT99=z['T99']))
   if z['trace']=='helios_venus' and z['week']=='6':print(picker,decision,*[round(x,2)for x in (a,b,pa,pb)])
  for tag in ['ALL','acme','helios','polaris','gaia','without_helios','without_acme','without_polaris','without_gaia','without_venus','without_venus6']:
   rows=[z for z in w if tag in ('ALL',z['source']) or tag.startswith('without_') and z['source']!=tag[8:] and not (z['trace']=='helios_venus' and (tag=='without_venus' or tag=='without_venus6' and z['week']=='6'))]
   r=summarize(tag,rows,picker)
   r['vs_est']=sum(z[picker]!=z[row+'_est']for z in rows) if col!='reset' else sum(z[picker]!=('T' if (lambda a,b,c,d:a>0 and b*100<=a*95 and d*100<=c*110)(*[sum(D(box[z['trace'],z['week'],l,'est',p][x]) for l in lags) for x in ['mean','p99']for p in 'FT']) else 'F')for z in rows)
   r['vs_keep']=sum(z[picker]!=z['keep'] for z in rows)
   ss.append(r)
   if tag=='ALL':print(picker,*[round(r[k],2)for k in ['switches','errors','missed','weekly','pooled','all_p99','vs_est','vs_keep']])
save('factor.csv',allchoices); save('factor_scores.csv',ss)
save('choices.csv',[{k:v for k,v in z.items() if k in ['trace','week','n','running','queued','F','T','F99','T99','costly','safe'] or k.startswith(('past_','next_'))} for z in w])
for z in w:
 if z['costly'] or z['next_est']!=z['next_both']:print(z['trace'],z['week'],z['costly'],z['safe'],*[z[r+'_'+q] for r in ('past','next') for q in ('reset','est','run','queue','both')])
print('Venus share',-sum(z['n']*z['gain'] for z in w if z['trace']=='helios_venus' and z['week']=='6')/377918)
