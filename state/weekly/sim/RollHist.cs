// Weekly, natural-clock L3 replay. Inputs have 100 integer units per GPU.
// Compiled with the original History.cs and Trees.cs. The scheduler kernel
// is copied verbatim from Switch.cs (see run.py for the source checks).
using System;
using System.IO;
using System.Collections.Generic;
using System.Linq;
using System.Globalization;
using System.Diagnostics;

class Roll {
 const double beta=16, W=604800;
 class Data {
  public string name;
  public int[] cap;
  public double F,gmean;
  public Trees trees;
  public History archive;
  public J[] test;
  public Data(string path) {
   name=Path.GetFileNameWithoutExtension(path);
   string dir=Path.GetDirectoryName(path);
   trees=new Trees(Path.Combine(dir,"lgb",name+".bin"));
   archive=new History();
   using(var b=new BinaryReader(File.OpenRead(path)))
   using(var a=new BinaryReader(File.OpenRead(path+".train")))
   using(var m=new BinaryReader(File.OpenRead(Path.Combine(dir,name+".meta")))) {
    F=b.ReadDouble(); cap=new int[b.ReadInt32()];
    for(int i=0;i<cap.Length;i++)cap[i]=b.ReadInt32();
    test=new J[b.ReadInt32()];
    if(a.ReadDouble()!=F||!(F>=1))throw new Exception("archive median");
    gmean=a.ReadDouble();
    if(!(gmean>0)||a.BaseStream.Length!=16+test.Length*8)throw new Exception("archive shape");
    int k=m.ReadInt32();double last=Double.NegativeInfinity;
    for(int i=0;i<k;i++){
     last=m.ReadDouble();
     archive.Complete(last,i,m.ReadInt32(),m.ReadInt32(),m.ReadInt32(),m.ReadDouble());
    }
    archive.BeginTest();
    for(int i=0;i<test.Length;i++){
     J x=test[i]=new J(b.ReadDouble(),b.ReadDouble(),b.ReadInt32(),b.ReadInt32());
     if(x.sub<(i==0?last:test[i-1].sub)||x.sub!=m.ReadDouble()||x.d!=m.ReadDouble())
         throw new Exception("input order");
     x.user=m.ReadInt32();x.grp=m.ReadInt32();x.treq=m.ReadDouble();
    }
    if(b.BaseStream.Length!=b.BaseStream.Position||m.BaseStream.Length!=m.BaseStream.Position)
        throw new Exception("input shape");
   }
  }
  public int Lower(double t) {
   int l=0,r=test.Length;
   while(l<r){int m=(l+r)>>1;if(test[m].sub<t)l=m+1;else r=m;}
   return l;
  }
 }
 struct Ev:IComparable<Ev>{
  public double t; public int i;
  public Ev(double T,int I){t=T;i=I;}
  public int CompareTo(Ev e){return t==e.t?i.CompareTo(e.i):t.CompareTo(e.t);}
 }
 class J{
  public double sub,d,key,st,pred,pend;
  public int n,g; public int[] at;
  public int user,grp;public double treq;public bool ended;
  public J(double a,double b,int c,int e){sub=a;d=b;n=c;g=e;at=new int[n];st=-1;}
  public J Fresh(double time,double duration) {
   return new J(time,duration,n,g){user=user,grp=grp,treq=treq};
  }
  public J Retain(double duration) {
   J b=Fresh(sub,duration);b.st=st;b.key=key;b.pred=pred;b.pend=pend;
   if(st>=0)Array.Copy(at,b.at,n);
   return b;
  }
 }
 J[] j;int N;int[] f,shadow,slots,gs,rejected,stamp;
 SortedSet<int>[] bins;int max;
 SortedSet<Ev> comp=new SortedSet<Ev>(),rep=new SortedSet<Ev>(),run=new SortedSet<Ev>();
 int[] queue;int lo=0,hi=0,epoch=0;
 int ver=0,cver=-1,ch=-1,sl;
 double limit=0;
 readonly bool size=false; // The original Pass() contains an unused skipping path.
 Data data;History hist;double[] features=new double[History.Width];
 int ai=0,done=0;char policy;
 Roll(Data input,J[] rows,History history,char rank) {
  data=input;j=rows;N=j.Length;hist=history.Fork();policy=rank;
  int[] cap=input.cap;
  f=new int[cap.Length];shadow=new int[f.Length];max=cap.Max();
  slots=new int[max+1];gs=j.Select(a=>a.g).Distinct().ToArray();stamp=new int[max+1];rejected=new int[max+1];
  bins=new SortedSet<int>[max+1]; for(int i=0;i<=max;i++)bins[i]=new SortedSet<int>();
  for(int i=0;i<f.Length;i++){bins[0].Add(i);Set(i,cap[i]);}
  queue=new int[N];
 }
 void Set(int v,int n){
  int old=f[v];bins[old].Remove(v);bins[n].Add(v);f[v]=n;
  foreach(int g in gs)slots[g]+=n/g-old/g;
 }
 int Pick(int g){
  for(int k=g;k<=max;k++)if(bins[k].Count>0)return bins[k].Min;
  throw new Exception("no fit");
 }
 void Locate(J a){
  for(int k=0;k<a.n;k++){int v=Pick(a.g);a.at[k]=v;Set(v,f[v]-a.g);}
 }
 void Start(int i,double t){
  J a=j[i];a.st=t;
  comp.Add(new Ev(t+a.d,i));
  a.pend=t+a.pred;Ev e=new Ev(a.pend,i);
  if(!size){run.Add(e);rep.Add(e);}ver++;
 }
 void Shadow(int h){
  if(ver==cver && ch==h)return;
  J a=j[h];sl=slots[a.g];limit=Double.PositiveInfinity;
  Array.Copy(f,shadow,f.Length);
  foreach(Ev e in run){
   if(e.t>limit)break;
   J b=j[e.i];
   foreach(int v in b.at){
    int old=shadow[v];shadow[v]+=b.g;sl+=shadow[v]/a.g-old/a.g;
   }
   if(sl>=a.n)limit=e.t;
  }
  if(double.IsInfinity(limit))throw new Exception("shadow infeasible");
  cver=ver;ch=h;
 }
 void Pass(double t){
  while(lo<hi){
   int h=queue[lo];J a=j[h];
   if(slots[a.g]<a.n)break;
   Locate(a);Start(h,t);lo++;
  }
  if(hi-lo<=1)return;
  if(size){
    int left=lo+1;
    for(int k=lo+1;k<hi;k++){
     int i=queue[k];J a=j[i];
     if(slots[a.g]<a.n)queue[left++]=i;
     else{ Locate(a);Start(i,t); }
    }
    hi=left;return;
  }
  int head=queue[lo];J b=j[head];Shadow(head);
  epoch++;
  int keep=lo+1;
  for(int k=lo+1;k<hi;k++){
   int i=queue[k];J a=j[i];
   if(slots[a.g]<a.n){queue[keep++]=i;continue;}
   if(t+a.pred<=limit){Locate(a);Start(i,t);epoch++;continue;}
   if(stamp[a.g]==epoch && rejected[a.g]<=a.n){queue[keep++]=i;continue;}
   int prev=sl,c=0;
   for(;c<a.n;c++){
    int v=Pick(a.g),old=shadow[v],next=old-a.g;
    int nsl=sl+next/b.g-old/b.g;
    if(nsl<b.n)break;
    sl=nsl;shadow[v]=next;a.at[c]=v;Set(v,f[v]-a.g);
   }
   if(c==a.n){Start(i,t);epoch++;continue;}
   sl=prev;
   for(int u=c-1;u>=0;u--){int v=a.at[u];shadow[v]+=a.g;Set(v,f[v]+a.g);}
   queue[keep++]=i;stamp[a.g]=epoch;rejected[a.g]=a.n;
  }
  hi=keep;
 }

 void Enqueue(int i){
   J a=j[i];
   if(!(a.d>0)||a.n<=0||a.g<=0||a.g>max)throw new Exception("job");
   double o=data.F;
   if(policy=='T') {
    hist.Features(a.sub,a.user,a.grp,a.n,a.g,a.treq,features,a.sub);
    o=data.trees.Predict(features);
    if(!(o>=1))throw new Exception("tree estimate");
   }
   // In KBOT only the ranking input varies. Both reserve with the archive median.
   a.key=a.sub+beta*(o*(a.n*a.g)/data.gmean);
   a.pred=data.F;
   // Upper bound preserves (key, submission, trace order), including existing keys.
   int l=lo,r=hi;double key=j[i].key;
   while(r>l){int m=(l+r)>>1;if(j[queue[m]].key<=key)l=m+1;else r=m;}
   Array.Copy(queue,l,queue,l+1,hi-l);queue[l]=i;hi++;
 }
 double NextInternal() {
  double inf=Double.PositiveInfinity;
  return Math.Min(comp.Count==0?inf:comp.Min.t,rep.Count==0?inf:rep.Min.t);
 }
 void BeforeArrivals(double t) {
   while(comp.Count>0 && comp.Min.t<=t){
    Ev e=comp.Min;comp.Remove(e);J a=j[e.i];
    hist.Complete(e.t,e.i,a.user,a.grp,a.n*a.g,a.d);a.ended=true;
    foreach(int v in a.at)Set(v,f[v]+a.g);
    if(!run.Remove(new Ev(a.pend,e.i)))throw new Exception("run marker missing");
    done++;ver++;
   }
   while(rep.Count>0 && rep.Min.t<=t){
    Ev e=rep.Min;rep.Remove(e);
    if(e.i<0)continue; // An expiry left by a completed prefix job, still a scan time.
    J a=j[e.i];
    if(a.ended||e.t!=a.pend)continue;
    run.Remove(e);
    while(a.st+a.pred<=t)a.pred*=2;
    a.pend=a.st+a.pred;Ev ne=new Ev(a.pend,e.i);
    run.Add(ne);rep.Add(ne);ver++;
   }
 }
 void Scan(double t) {
  while(ai<N && j[ai].sub<=t)Enqueue(ai++);
  Pass(t);
 }
 // Returns whether an internal event is due at the cut. Submissions exactly
 // at the cut belong to the next bucket. A calendar cut alone causes no scan.
 bool Advance(double cut) {
  while(done<N){
   double t=Math.Min(ai==N?Double.PositiveInfinity:j[ai].sub,NextInternal());
   if(double.IsInfinity(t))throw new Exception("deadlock");
   if(t>=cut)break;
   BeforeArrivals(t);Scan(t);
  }
  bool due=NextInternal()==cut;
  if(due)BeforeArrivals(cut);
  return due;
 }
 int[] OldIds(double cut){
  if(ai!=data.Lower(cut)||done!=hist.TestCount||done+comp.Count+hi-lo!=ai||run.Count!=comp.Count)
      throw new Exception("prefix conservation");
  var ids=comp.Select(e=>e.i).Concat(queue.Skip(lo).Take(hi-lo)).OrderBy(i=>i).ToArray();
  int[] free=(int[])data.cap.Clone();
  foreach(int i in ids){
   J a=j[i];
   if(i>=ai||a.ended||a.sub>=cut)throw new Exception("invalid old job");
   if(a.st<0)continue;
   if(!(a.pend>cut&&a.st+a.d>cut))throw new Exception("event left at cut");
   foreach(int v in a.at)free[v]-=a.g;
  }
  if(!free.SequenceEqual(f)||f.Min()<0)throw new Exception("prefix placement");
  return ids;
 }
 // Preserve the prefix's running placements, pending expiries (including stale
 // scan events), queue order and keys. Compact original IDs in increasing order
 // so completion ties in each branch still follow input order.
 Roll Fork(int[] old,bool reset,J[] suffix,char rank,bool actual,double cut) {
  int p=reset?0:old.Length;
  J[] rows=new J[p+suffix.Length];
  var id=new Dictionary<int,int>();
  for(int i=0;i<p;i++) {
   J x=j[old[i]];
   double d=actual?x.d:(x.st<0?data.F:x.pend-x.st);
   rows[i]=x.Retain(d);id.Add(old[i],i);
  }
  for(int i=0;i<suffix.Length;i++)rows[p+i]=suffix[i].Fresh(suffix[i].sub,suffix[i].d);
  Roll b=new Roll(data,rows,hist,rank);
  if(reset)return b;
  b.ai=p;
  for(int i=0;i<p;i++) {
   J x=rows[i];if(x.st<0)continue;
   foreach(int v in x.at)b.Set(v,b.f[v]-x.g);
   double end=x.st+x.d;
   if(!(end>cut)||(!actual&&end!=x.pend))throw new Exception("residual");
   b.comp.Add(new Ev(end,i));b.run.Add(new Ev(x.pend,i));
  }
  int stale=0;
  foreach(Ev e in rep){
    int k;
    b.rep.Add(new Ev(e.t,id.TryGetValue(e.i,out k)?k:--stale));
  }
  for(int k=lo;k<hi;k++)b.queue[b.hi++]=id[queue[k]];
  if(!b.f.SequenceEqual(f)||b.hi!=hi-lo||b.comp.Count!=comp.Count||
     b.run.Count!=run.Count||b.rep.Count!=rep.Count)throw new Exception("fork state");
  return b;
 }
 static double Tail(List<double> w){
  if(w.Count==0)return Double.NaN;
  w.Sort();double q=(w.Count-1)*.99;int z=(int)q;
  return w[z]+(q-z)*(w[Math.Min(z+1,w.Count-1)]-w[z]);
 }
 static string Num(double x){return double.IsNaN(x)?"":x.ToString("R");}
 static string Csv(params object[] parts){return string.Join(",",parts);}
 const string Header="trace,week,cut,lag,reset,policy,running,queued,occupied,missing,n,mean,p99,old,sumwait,sumwork,sumwaitwork,single_n,single_p99,multi_n,multi_p99";

 static StreamWriter histfile;
 static void Record(string prefix, string group, List<double> values) {
  values.Sort();
  for(int i=0;i<values.Count;){
   int k=i+1;
   while(k<values.Count&&values[k]==values[i])k++;
   histfile.WriteLine(Csv(prefix,group,Num(values[i]),k-i));
   i=k;
  }
 }
 string Drain(int old,double cut,bool due,string prefix){
  int completed=hist.TestCount;
  if(due)Scan(cut);
  Advance(Double.PositiveInfinity);
  if(done!=N||hi!=lo||hist.TestCount-completed!=N||!f.SequenceEqual(data.cap))
    throw new Exception("drain conservation");
  double future=0,work=0,product=0,oldwait=0;
  List<double> all=new List<double>(),single=new List<double>(),multi=new List<double>();
  for(int i=0;i<N;i++) {
   J x=j[i];if(!x.ended||x.st<x.sub)throw new Exception("negative wait");
   if(i<old){oldwait+=Math.Max(0,x.st-cut);continue;}
   double wait=x.st-x.sub,load=x.d*(x.n*x.g)/100.0;
   future+=wait;work+=load;product+=wait*load;
   all.Add(wait);(x.n*x.g<=100?single:multi).Add(wait);
  }

  Record(prefix,"single",single); Record(prefix,"multi",multi);
  return Csv(all.Count,Num(future/all.Count),Num(Tail(all)),Num(oldwait),Num(future),Num(work),Num(product),
             single.Count,Num(Tail(single)),multi.Count,Num(Tail(multi)));
 }
 void Weekly(StreamWriter file,bool actual) {
  double t0=j[0].sub;
  for(int week=4;t0+(week+1)*W<=j[N-1].sub;week++){
   double cut=t0+week*W;bool due=Advance(cut);
   int[] old=OldIds(cut);
   double occ=(data.cap.Sum()-f.Sum())/100.0;
   for(int lag=actual?0:1;lag<=(actual?0:4);lag++){
    int start=data.Lower(cut-lag*W),end=data.Lower(cut+(1-lag)*W),missing=0;
    if(!actual&&end>ai)throw new Exception("lookahead");
    J[] suffix=new J[end-start];
    for(int k=start;k<end;k++){
     J x=j[k];
     bool known=actual||x.ended;
     if(!known)missing++;
     suffix[k-start]=x.Fresh(x.sub+lag*W,known?x.d:data.F);
    }
    foreach(bool reset in new[]{false,true})foreach(char rank in "FT"){
     Roll b=Fork(old,reset,suffix,rank,actual,cut);
     string result=b.Drain(reset?0:old.Length,cut,due,Csv(data.name,week,reset?1:0,rank));
     file.WriteLine(Csv(data.name,week,Num(cut),lag,reset?1:0,rank,comp.Count,hi-lo,Num(occ),missing,result));
    }
   }
   file.Flush();
   Console.Error.WriteLine("{0} week {1} complete",data.name,week);
   // Continue the sole incumbent trajectory, independently of every branch.
   if(due)Scan(cut);
  }
 }
 public static void Main(string[] args) {
  CultureInfo.DefaultThreadCurrentCulture=CultureInfo.InvariantCulture;
  if(args.Length!=3||(args[0]!="forecast"&&args[0]!="actual"))
      throw new Exception("usage: Roll.exe forecast|actual trace.bin out.csv");
  Data data=new Data(args[1]);
  Roll prefix=new Roll(data,data.test,data.archive,'F');

  if(args[0]!="actual")throw new Exception("histogram mode requires actual");
  using(histfile=new StreamWriter(args[2]+".hist"))
  using(var file=new StreamWriter(args[2])) {
   histfile.WriteLine("trace,week,reset,policy,group,wait,count");
   file.WriteLine(Header);prefix.Weekly(file,args[0]=="actual");
  }
 }
}
