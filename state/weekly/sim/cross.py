"""Factorial diagnostic. Alter the service duration of old copies only."""
from run import build, SIM,BASE,TRACES
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,csv,subprocess as sp,tempfile,hashlib
main=(SIM/'Roll.cs').read_text()
assert hashlib.sha256((SIM/'Roll.cs').read_bytes()).hexdigest()=='795b7d05add873e8f83b26610f2eb4387eacaf207268124eeaeeb6b188621943'
def sub(needle,repl):
 global main
 assert main.count(needle)==1,needle
 main=main.replace(needle,repl)
sub('class Roll {','class Roll {\n static string mode;')
sub('if(args.Length!=3','mode=args[3];if(args.Length!=4')
sub('double d=actual?x.d:', 'bool oracle = mode=="both" || (x.st<0 ? mode=="queue" : mode=="run");\n   double d=oracle?x.d:')
sub('(!actual&&end!=x.pend)','((mode=="est"||mode=="queue")&&end!=x.pend)')
sub('foreach(bool reset in new[]{false,true})','foreach(bool reset in new[]{false})')
(SIM/'Cross.cs').write_text(main)
csc=os.environ.get("CSC",r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")
sp.run([csc,"/nologo","/o+","/target:exe","/out:Cross.exe","Cross.cs",BASE/'History.cs',BASE/'Trees.cs'],cwd=SIM,check=True)
def launch(arg):
 t,row,col=arg
 p=tmp/(t.stem+'_'+row+'_'+col+'.csv')
 sp.run([SIM/'Cross.exe',row,t,p,col],check=True,cwd=SIM,stderr=sp.PIPE)
 return [dict(branch=col,**a) for a in csv.DictReader(p.open())]
def key(z):return tuple(z[k] for k in ('trace','week','lag','reset','policy'))
with tempfile.TemporaryDirectory(dir=SIM) as d:
 tmp=Path(d)
 args=[(t,row,col) for t in TRACES for row in ('forecast','actual') for col in ('est','run','queue','both')]
 with ThreadPoolExecutor(6) as ex: results=sum(ex.map(launch,args),[])
assert len(results)==46*5*2*4
control={key(a):a for p in ['forecast','actual'] for a in csv.DictReader((SIM/(p+'.csv')).open())}
count=0
for z in results:
 a=control[key(z)]
 if z['branch']==('both' if z['lag']=='0' else 'est') or int(a['queued'])==0 and z['branch']==('run' if z['lag']=='0' else 'queue') or int(a['running'])==0 and z['branch']==('queue' if z['lag']=='0' else 'run'):
  assert all(z[k]==v for k,v in a.items()),(z,a)
  count+=1
with (SIM/'cross.csv').open('w',newline='') as f:
 out=csv.DictWriter(f,fieldnames=list(results[0]));out.writeheader();out.writerows(results)
print(len(results),'policy-scenario rows,',count,'unchanged checks.')
