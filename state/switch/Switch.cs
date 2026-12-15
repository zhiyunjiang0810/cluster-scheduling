// Independent replay of the nodes/pack parts of the event model.
// Extend the queue to compute duration inputs from each policy history.
using System;
using System.IO;
using System.Collections.Generic;
using System.Linq;
using System.Globalization;
class Replay {
 static double beta; static double[] waits = new double[2];
 double archiveMedian, fixedRank;
 static History archive; static Trees trees; static int[] user,grp; static double[] cal,treq;
 static double[][] streams=new double[3][];
 static void Init(string path,bool fit){
   string name=Path.GetFileNameWithoutExtension(path);
   using (var b=new BinaryReader(File.OpenRead(path))){
    b.ReadDouble();int c=b.ReadInt32();for(int i=0;i<c;i++)b.ReadInt32();
    int n=b.ReadInt32();user=new int[n];grp=new int[n];cal=new double[n];treq=new double[n];
    archive=new History();
    using(var d=new BinaryReader(File.OpenRead(name+".meta"))){
     int k=d.ReadInt32();for(int i=0;i<k;i++)archive.Complete(d.ReadDouble(),i,d.ReadInt32(),d.ReadInt32(),d.ReadInt32(),d.ReadDouble());
     archive.BeginTest();
     for(int i=0;i<n;i++){
      cal[i]=d.ReadDouble();
      if(cal[i]!=b.ReadDouble()||d.ReadDouble()!=b.ReadDouble())throw new Exception("order mismatch");
      b.ReadInt32();b.ReadInt32();
      user[i]=d.ReadInt32();grp[i]=d.ReadInt32();treq[i]=d.ReadDouble();
     }
     if(d.BaseStream.Position!=d.BaseStream.Length)throw new Exception("meta");
    }
   }
   if(fit)trees=new Trees("lgb/"+name+".bin");
 }
 History hist;double[] features=new double[21];double[] use;char type;int source;double gmean;
 bool size,train; double[] U;
 struct Ev:IComparable<Ev>{
  public double t; public int i;
  public Ev(double T,int I){t=T;i=I;}
  public int CompareTo(Ev e){return t==e.t?i.CompareTo(e.i):t.CompareTo(e.t);}
 }
 class J{
  public double sub,d,key,st,pred,pend;
  public int n,g; public int[] at;
  public J(double a,double b,int c,int e){sub=a;d=b;n=c;g=e;at=new int[n];st=-1;}
 }
 J[] j;int N;int[] f,shadow,slots,gs,rejected,stamp;
 SortedSet<int>[] bins;int max;
 SortedSet<Ev> comp=new SortedSet<Ev>(),rep=new SortedSet<Ev>(),run=new SortedSet<Ev>();
 int[] queue;int lo=0,hi=0,epoch=0;
 int ver=0,cver=-1,ch=-1,sl;
 double limit=0;
 public void Load(string path,double rho,string cell){
  type=cell[0];size=cell[0]=='S'||type=='R'; train=cell.EndsWith("T");
  double F; int[] cap;
  using(var b=new BinaryReader(File.OpenRead(path))){
   F=b.ReadDouble();cap=new int[b.ReadInt32()];for(int i=0;i<cap.Length;i++)cap[i]=b.ReadInt32();
   N=b.ReadInt32();j=new J[N];
   for(int i=0;i<N;i++)j[i]=new J(b.ReadDouble(),b.ReadDouble(),b.ReadInt32(),b.ReadInt32());
  }
  f=new int[cap.Length];shadow=new int[f.Length];max=cap.Max();
  slots=new int[max+1];gs=j.Select(a=>a.g).Distinct().ToArray();stamp=new int[max+1];rejected=new int[max+1];
  bins=new SortedSet<int>[max+1]; for(int i=0;i<=max;i++)bins[i]=new SortedSet<int>();
  for(int i=0;i<f.Length;i++){bins[0].Add(i);Set(i,cap[i]);}
  double work=0,totalg=0;
  foreach(J a in j){
   if(slots[a.g]<a.n||a.d<=0)throw new Exception("bad job");
   work+=a.d*(a.n*a.g);totalg+=a.n*a.g;
  }
  double t0=j[0].sub,span=j[N-1].sub-t0,gbar=totalg/N;
  double mult=rho>0?rho/(work/(cap.Sum()*span)):1;
  if (train) {
   using(var b=new BinaryReader(File.OpenRead(path+".train"))){
    if (F!=b.ReadDouble())throw new Exception("median");
    gbar=b.ReadDouble();U=new double[N];
    for(int i=0;i<N;i++)U[i]=b.ReadDouble();
    if(b.BaseStream.Position!=b.BaseStream.Length)throw new Exception("shape");
   }
  }
  gmean=gbar;
  archiveMedian=F;
  fixedRank=F;
  if (cell[1]=='I'||cell[1]=='B'){
    source=type=='R'?0:type=='S'?1:2;
    if(cell[2]=='O'){
      hist=archive.Fork(); use=streams[source]=new double[N];
    }else use=streams[cell[2]-'0'];
  }
  warm=t0+(rho>0?.1:0)*(span/mult);queue=new int[N];
  int pos=0;
  foreach(J a in j){
   a.sub=t0+(a.sub-t0)/mult;
   double o=cell[0]=='F'?F:(cell[0]=='H'?3600:a.d);
   a.pred=cell[1]=='F'?F:(cell[1]=='H'?3600:a.d);
   if(cell[0]=='U')o=U[pos];
   if(type=='C')o=fixedRank;
   if(cell[1]=='U')a.pred=U[pos];
   pos++;
   a.key=size?a.pred*(a.n*a.g):a.sub+beta*(o*(a.n*a.g)/gbar);
  }
 }
 double warm;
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
  if(use!=null){
    J a=j[i];
    if(hist!=null){
     double p=hist.Features(a.sub,user[i],grp[i],a.n,a.g,treq[i],boost?features:null,cal[i]);
     use[i]=boost?trees.Predict(features):p;
    }
    a.pred=use[i];
    if(!(a.pred>=1))throw new Exception("prediction");
    a.key=type=='R'?a.sub:size?a.pred*(a.n*a.g):a.sub+beta*(a.pred*(a.n*a.g)/gmean);
    // Keep the model's own completion history. Replace one prediction use only.
    if(type=='K')a.pred=archiveMedian;
    if((i<cut ? prior : next)=='F')a.key=a.sub+beta*(archiveMedian*(a.n*a.g)/gmean);
    if(type=='C')a.key=a.sub+beta*(fixedRank*(a.n*a.g)/gmean);
  }
  // Sorted arrivals make upper_bound(key) consistent with (key,submit,id).
  int l=lo,r=hi;double key=j[i].key;
  while(r>l){int m=(l+r)>>1;if(j[queue[m]].key<=key)l=m+1;else r=m;}
  Array.Copy(queue,l,queue,l+1,hi-l);queue[l]=i;hi++;
 }
 int cut,oldrun,oldq,dropped; double occ,prewait; char prior,next; bool reset; bool boost;public void Sim(string path,string r,string cell){
  boost=cell[1]=='B';int ai=0,done=0;double inf=Double.PositiveInfinity;
  while(done<N){
   double t=Math.Min(ai==N?inf:j[ai].sub,Math.Min(comp.Count==0?inf:comp.Min.t,rep.Count==0?inf:rep.Min.t));
   if(double.IsInfinity(t))throw new Exception("deadlock");
   while(comp.Count>0 && comp.Min.t<=t){
    Ev e=comp.Min;comp.Remove(e);J a=j[e.i];
    if(hist!=null)hist.Complete(e.t,e.i,user[e.i],grp[e.i],a.n*a.g,a.d);
    foreach(int v in a.at)Set(v,f[v]+a.g);
    run.Remove(new Ev(a.pend,e.i));done++;ver++;
   }
   while(rep.Count>0 && rep.Min.t<=t){
    Ev e=rep.Min;rep.Remove(e);J a=j[e.i];
    if(a.st+a.d<=t||e.t!=a.pend)continue;
    run.Remove(e);
    while(a.st+a.pred<=t)a.pred*=2;
    a.pend=a.st+a.pred;Ev ne=new Ev(a.pend,e.i);
    run.Add(ne);rep.Add(ne);ver++;
   }
   if(ai==cut && t==j[cut].sub){
     oldrun=comp.Count; oldq=hi-lo;
     if(done+oldrun+oldq!=cut || hist.TestCount!=done)throw new Exception("cut");
     foreach(Ev e in comp)occ+=j[e.i].g*j[e.i].n;
     for(int i=0;i<cut;i++)prewait+=(j[i].st<0?t:j[i].st)-j[i].sub;
     if(reset){
       foreach(Ev e in comp)foreach(int v in j[e.i].at)Set(v,f[v]+j[e.i].g);
       dropped=oldrun+oldq;done+=dropped;comp.Clear();run.Clear();rep.Clear();lo=hi=0;ver++;
     }
   }
   while(ai<N && j[ai].sub<=t)Enqueue(ai++);
   Pass(t);
  }

  double s=0,old=0,total=0;int nn=0; List<double> w=new List<double>();
  for(int i=0;i<N;i++){
    J a=j[i];
    if(a.st<a.sub){if(reset && i<cut && a.st<0)continue;throw new Exception("negative");}
    double v=a.st-a.sub;
    if(i<cut){ old+=Math.Max(0,a.st-j[cut].sub);}
    else{ w.Add(v);s+=v;}
    if(a.sub>=warm){total+=v;nn++;}
  }
  w.Sort();double q=(w.Count-1)*.99;int z=(int)q;
  double p=w[z]+(q-z)*(w[Math.Min(z+1,w.Count-1)]-w[z]);
  if(hist.TestCount+dropped!=N||N-cut!=w.Count)throw new Exception("feed");
  Console.WriteLine("{0},{1},{2},{3},{4},{5:R},{6:R},{7},{8:R},{9:R},{10:R},{11:R},{12:R}",next,reset?1:0,cut,oldrun,oldq,occ,prewait,w.Count,s/w.Count,p,old, reset?-1:total/nn,j[cut].sub);
 }
 public static void Main(string[] args){
  CultureInfo.DefaultThreadCurrentCulture=CultureInfo.InvariantCulture;
  string path=args[0];Init(path,true);beta=16;
  foreach(char next in "FT")foreach(bool reset in new bool[]{false,true}){
    Replay a=new Replay();a.Load(path,double.Parse(args[1]),"KBOT");
    a.cut=a.N*(int.Parse(args[2])-1)/4;
    while(a.j[a.cut].sub==a.j[a.cut-1].sub)a.cut++;
    a.prior=args[3][0];a.next=next;a.reset=reset;a.Sim(path,args[1],"KBOT");
  }
 }
}
