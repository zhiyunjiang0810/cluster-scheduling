using System;
using System.Collections.Generic;

// Online counterpart of src/pred/predict.py and src/exp/closed_prep.py.
// Durations are supplied ONLY at completion. All completion ties follow input
// row order, before all same-time submissions. A policy owns its own History.
public sealed class History {
    public const int Width = 21;
    struct Key : IEquatable<Key> {
        readonly int u, g, k;
        public Key(int user, int group, int total) {u=user; g=group; k=total;}
        public bool Equals(Key b) {return u==b.u && g==b.g && k==b.k;}
        public override bool Equals(object b) {return b is Key && Equals((Key)b);}
        public override int GetHashCode() {unchecked {return (u*1000003+g)*1009+k;}}
    }
    struct Stats {
        public int count;
        double mean, last, ewm, prevRaw, lastRaw;
        public void Add(double x, double d) {
            if (++count==1) {mean=ewm=x;}
            else {mean+=(x-mean)/count; ewm=0.3*x+0.7*ewm;}
            last=x;
            prevRaw=lastRaw; lastRaw=d;
        }
        public double LastTwo {get {return count==1 ? lastRaw : (lastRaw+prevRaw)*0.5;}}
        public void Write(double[] a, int i) {
            a[i]=(float)count;
            if (count==0) {a[i+1]=a[i+2]=a[i+3]=double.NaN; return;}
            a[i+1]=(float)mean; a[i+2]=(float)last; a[i+3]=(float)ewm;
        }
    }
    Dictionary<int,Stats> users = new Dictionary<int,Stats>();
    Dictionary<int,Stats> groups = new Dictionary<int,Stats>();
    Dictionary<Key,Stats> sizes = new Dictionary<Key,Stats>();
    static void Update<T>(Dictionary<T,Stats> dict, T key, double x, double d) {
        Stats s; dict.TryGetValue(key,out s); s.Add(x,d); dict[key]=s;
    }

    // Two min-heaps. Negate the lower half to expose its maximum.
    sealed class Heap {
        double[] data=new double[16];
        public int N {get; private set;}
        public double Top {get {return data[0];}}
        public Heap Copy() {
            Heap h=new Heap(); h.data=(double[])data.Clone(); h.N=N; return h;
        }
        public void Push(double v) {
            if (N==data.Length) Array.Resize(ref data,2*N);
            int j=N++;
            while (j>0) {
                int p=(j-1)/2;
                if (data[p]<=v) break;
                data[j]=data[p]; j=p;
            }
            data[j]=v;
        }
        public double Pop() {
            double r=data[0], v=data[--N];
            int j=0;
            while (2*j+1<N) {
                int c=2*j+1;
                if (c+1<N && data[c+1]<data[c]) ++c;
                if (data[c]>=v) break;
                data[j]=data[c]; j=c;
            }
            data[j]=v; return r;
        }
    }
    Heap lo=new Heap(), hi=new Heap();
    public double Median {get {
        if (lo.N==0) return 600.0;
        return lo.N>hi.N ? -lo.Top : (hi.Top-lo.Top)*0.5;
    }}
    public int Count {get {return lo.N+hi.N;}}
    public int ArchiveCount {get; private set;}
    public int TestCount {get {return Count-ArchiveCount;}}
    double time=double.NegativeInfinity;
    int lastId=-1;
    bool submitted=false, inTest=false;
    // The entire training archive is complete before testing. Rebase the
    // clock once, preserving exactly that archive, then fork for each run.
    // For the original overlapping timeline do not call BeginTest.
    public void BeginTest() {
        if (inTest) throw new InvalidOperationException("Test clock already started");
        inTest=true; ArchiveCount=Count;
        time=double.NegativeInfinity; lastId=-1; submitted=false;
    }
    public History Fork() {
        History h=(History)MemberwiseClone();
        h.lo=lo.Copy(); h.hi=hi.Copy();
        h.users=new Dictionary<int,Stats>(users);
        h.groups=new Dictionary<int,Stats>(groups);
        h.sizes=new Dictionary<Key,Stats>(sizes);
        return h;
    }
    public void Complete(double t, int i, int user, int grp, int total, double dur) {
        if (!(t>=time) || double.IsInfinity(t) || (t==time && (submitted || i<=lastId)))
            throw new InvalidOperationException("Completion outside stable order or after a same-time submission");
        if (!(dur>0) || double.IsInfinity(dur) || total<=0)
            throw new ArgumentException("Invalid duration or GPU request");
        time=t; lastId=i; submitted=false;
        double x=Math.Log(1.0+dur);
        Update(users,user,x,dur);
        Update(groups,grp,x,dur);
        Update(sizes,new Key(user,grp,total),x,dur);
        if (lo.N==0 || dur<=-lo.Top) lo.Push(-dur);
        else hi.Push(dur);
        if (lo.N>hi.N+1) hi.Push(-lo.Pop());
        else if (hi.N>lo.N) lo.Push(-hi.Pop());
    }
    // t controls history visibility. Calendar features always use the raw
    // recorded submit time, even when arrivals are rescaled. x can be null for
    // last-two. LightGBM saw float32 features, including genuine missing data.
    public double Features(double t, int user, int grp, int ninst, int gpi, double treq,
                           double[] x, double recordedSubmit) {
        if (!(t>=time) || double.IsInfinity(t))
            throw new InvalidOperationException("History would include a future event");
        time=t; submitted=true;
        Stats u,g,s;
        users.TryGetValue(user,out u);
        groups.TryGetValue(grp,out g);
        if (x!=null) {
            int total=checked(ninst*gpi);
            sizes.TryGetValue(new Key(user,grp,total),out s);
            x[0]=(float)gpi; x[1]=(float)ninst; x[2]=(float)total; x[3]=(float)treq;
            x[4]=(float)(Math.Floor(recordedSubmit/3600.0)%24);
            x[5]=(float)(Math.Floor(recordedSubmit/86400.0)%7);
            x[6]=(float)user; x[7]=(float)grp;
            u.Write(x,8); g.Write(x,12); s.Write(x,16);
            x[20]=(float)Math.Log(1.0+Median);
        }
        return Math.Max(1.0,u.count>0 ? u.LastTwo : grp!=-1 && g.count>0 ? g.LastTwo : Median);
    }
    public double Features(double t, int user, int grp, int ninst, int gpi, double treq, double[] x) {
        return Features(t,user,grp,ninst,gpi,treq,x,t);
    }
}
