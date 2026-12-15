from pathlib import Path
import csv,sys,os,time,subprocess,itertools,concurrent.futures as ft
P=Path(__file__).resolve().parent
I=Path(os.environ.get("INPUT",P.parent/"inputs"/"cutoff_inputs")).resolve()
D=P/'state';D.mkdir(exist_ok=True)
header="trace,load,b,prior,ppm,next,reset,cut,running,queued,gpus,prewait,n,mean,tail,old,check,time"
def job(x):
 t,r,b,p,k=x
 out=D/('_'.join(map(str,x))+'.csv')
 start=time.time()
 y=subprocess.check_output([str(P/'Switch.exe'), t+'.bin', str(float(r)*(1+int(k)*1.e-6)), str(b),p],cwd=I,text=True).splitlines()
 assert len(y)==4 and len({tuple(z.split(',')[2:8]) for z in y})==1
 out.write_text(header+'\n'+''.join(','.join(map(str,x))+','+z+'\n' for z in y))
 print(out.stem,round(time.time()-start,2),flush=True)
if __name__=='__main__':
 if not any(I.glob("*.bin")): raise SystemExit("Run state/prepare.py first. No test streams in "+str(I))
 if not (P/"Switch.exe").is_file(): raise SystemExit("Compile Switch.exe in state/switch first.")
 xs=list(itertools.product([i.stem for i in sorted(I.glob('*.bin'),key=lambda f:-f.stat().st_size)],['0.85','0.95'],[2,3,4],['F','T'],sys.argv[1:] or [0]))
 with ft.ThreadPoolExecutor(int(os.environ.get("WORKERS",8))) as ex:list(ex.map(job,xs))

