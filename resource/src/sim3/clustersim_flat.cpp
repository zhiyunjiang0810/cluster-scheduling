// clustersim -- event-driven, non-preemptive GPU-cluster scheduling simulator.
// Build: g++ -O2 -std=c++17 -o clustersim clustersim.cpp
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <climits>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

using namespace std;
static const double INF = numeric_limits<double>::infinity();

[[noreturn]] static void die(const string& m) {
    fprintf(stderr, "clustersim: %s\n", m.c_str());
    exit(2);
}

// ---------------------------------------------------------------- CSV
struct Csv {
    vector<string> header;
    vector<vector<double>> cols;  // only numeric columns requested
};

static Csv read_csv(const string& path, const vector<string>& want, bool all_required) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) die("cannot open " + path);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    string buf(sz, '\0');
    if (sz > 0 && fread(&buf[0], 1, sz, f) != (size_t)sz) die("read error " + path);
    fclose(f);
    Csv c;
    size_t pos = 0;
    auto eol = [&](size_t p) { size_t e = buf.find('\n', p); return e == string::npos ? buf.size() : e; };
    size_t e = eol(0);
    {
        string h = buf.substr(0, e);
        if (!h.empty() && h.back() == '\r') h.pop_back();
        size_t s = 0;
        while (true) {
            size_t k = h.find(',', s);
            string name = h.substr(s, k == string::npos ? string::npos : k - s);
            // trim
            while (!name.empty() && (name.back() == ' ' || name.back() == '"')) name.pop_back();
            size_t b = 0;
            while (b < name.size() && (name[b] == ' ' || name[b] == '"')) b++;
            c.header.push_back(name.substr(b));
            if (k == string::npos) break;
            s = k + 1;
        }
    }
    vector<int> idx(want.size(), -1);
    for (size_t w = 0; w < want.size(); w++)
        for (size_t i = 0; i < c.header.size(); i++)
            if (c.header[i] == want[w]) idx[w] = (int)i;
    for (size_t w = 0; w < want.size(); w++)
        if (idx[w] < 0 && all_required) die("column '" + want[w] + "' not found in " + path);
    int ncol = (int)c.header.size();
    vector<vector<int>> colmap(ncol);  // a column may be requested more than once
    for (size_t w = 0; w < want.size(); w++)
        if (idx[w] >= 0) colmap[idx[w]].push_back((int)w);
    c.cols.assign(want.size(), {});
    pos = e + 1;
    while (pos < buf.size()) {
        size_t le = eol(pos);
        if (le == pos || (le == pos + 1 && buf[pos] == '\r')) { pos = le + 1; continue; }
        const char* p = buf.c_str() + pos;
        const char* end = buf.c_str() + le;
        int ci = 0;
        while (p <= end && ci < ncol) {
            const char* q = p;
            while (q < end && *q != ',') q++;
            if (!colmap[ci].empty()) {
                char* ep;
                double v = strtod(p, &ep);
                if (ep == p) v = NAN;
                for (int w : colmap[ci]) c.cols[w].push_back(v);
            }
            ci++;
            p = q + 1;
        }
        for (; ci < ncol; ci++)
            for (int w : colmap[ci]) c.cols[w].push_back(NAN);
        pos = le + 1;
    }
    for (size_t w = 0; w < want.size(); w++)
        if (idx[w] < 0) c.cols[w].clear();
    return c;
}

// ---------------------------------------------------------------- options
struct Opt {
    string jobs, nodes, world = "nodes", pred = "oracle", noise_mode = "sym", order = "fifo",
           metric = "dur", queue = "strict", place = "first", typepref = "any", repredict = "none",
           vsrpt = "paper", easy = "node", perjob, placement, shadow, tag;
    double noise = 0, beta = 1, load = 1, rho = -1, warm = 0.1, pscale = 1;
    long long seed = 0;
    int window = 256;
    int split = -1;
    // v3: in-queue learning from siblings (--live) and order-of-magnitude classes (--kclass)
    string live = "off";
    int live_k = 8;
    double live_cap = 64, live_prior = 1, live_eps = 0.05, kclass = 0, live_floor = 0;
    // v3: --order ufs = fair share across users (least attained service per user), no predictions
    string fs_col = "user";
    double fs_half = 0, fs_run = 0, fs_period = 0;
    // v3: --fs_w w in (0,1]: weight of the user's usage in the ufs key; 1 - w goes to the job's own predicted
    // work (key = w * log(usage) + (1 - w) * log(predicted work)). 1 = pure fair share, no predictions.
    double fs_w = 1;
};

static Opt parse_args(int argc, char** argv) {
    Opt o;
    auto need = [&](int& i) -> string {
        if (i + 1 >= argc) die(string("missing value for ") + argv[i]);
        return argv[++i];
    };
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--jobs") o.jobs = need(i);
        else if (a == "--nodes") o.nodes = need(i);
        else if (a == "--world") o.world = need(i);
        else if (a == "--pred") o.pred = need(i);
        else if (a == "--noise") o.noise = atof(need(i).c_str());
        else if (a == "--noise_mode") o.noise_mode = need(i);
        else if (a == "--seed") o.seed = atoll(need(i).c_str());
        else if (a == "--order") o.order = need(i);
        else if (a == "--metric") o.metric = need(i);
        else if (a == "--beta") {
            string v = need(i);
            if (v == "inf" || v == "Inf" || v == "INF") o.beta = INF;
            else o.beta = atof(v.c_str());
        } else if (a == "--queue") o.queue = need(i);
        else if (a == "--window") o.window = atoi(need(i).c_str());
        else if (a == "--place") o.place = need(i);
        else if (a == "--typepref") o.typepref = need(i);
        else if (a == "--repredict") o.repredict = need(i);
        else if (a == "--split") o.split = atoi(need(i).c_str());
        else if (a == "--load") o.load = atof(need(i).c_str());
        else if (a == "--rho") o.rho = atof(need(i).c_str());
        else if (a == "--warm_frac") o.warm = atof(need(i).c_str());
        else if (a == "--perjob") o.perjob = need(i);
        else if (a == "--placement") o.placement = need(i);
        else if (a == "--shadow") o.shadow = need(i);
        else if (a == "--tag") o.tag = need(i);
        else if (a == "--vsrpt") o.vsrpt = need(i);
        else if (a == "--easy") o.easy = need(i);
        else if (a == "--pscale") o.pscale = atof(need(i).c_str());
        else if (a == "--live") o.live = need(i);
        else if (a == "--live_k") o.live_k = atoi(need(i).c_str());
        else if (a == "--live_cap") o.live_cap = atof(need(i).c_str());
        else if (a == "--live_prior") o.live_prior = atof(need(i).c_str());
        else if (a == "--live_eps") o.live_eps = atof(need(i).c_str());
        else if (a == "--live_floor") o.live_floor = atof(need(i).c_str());
        else if (a == "--kclass") o.kclass = atof(need(i).c_str());
        else if (a == "--fs_col") o.fs_col = need(i);
        else if (a == "--fs_half") o.fs_half = atof(need(i).c_str());
        else if (a == "--fs_run") o.fs_run = atof(need(i).c_str());
        else if (a == "--fs_period") o.fs_period = atof(need(i).c_str());
        else if (a == "--fs_w") o.fs_w = atof(need(i).c_str());
        else die("unknown argument " + a);
    }
    auto chk = [](const string& v, initializer_list<const char*> ok, const char* nm) {
        for (auto s : ok)
            if (v == s) return;
        die(string("bad value for --") + nm + ": " + v);
    };
    if (o.jobs.empty() || o.nodes.empty()) die("--jobs and --nodes are required");
    chk(o.world, {"serial", "pooled", "nodes", "typed"}, "world");
    chk(o.noise_mode, {"sym", "under", "over"}, "noise_mode");
    chk(o.order, {"fifo", "spjf", "swf", "boost", "vsrpt", "ufs"}, "order");
    chk(o.metric, {"dur", "work"}, "metric");
    chk(o.queue, {"strict", "greedy", "easy"}, "queue");
    chk(o.place, {"pack", "spread", "first", "align"}, "place");
    chk(o.vsrpt, {"paper", "wc"}, "vsrpt");
    chk(o.easy, {"agg", "node"}, "easy");
    if (!(o.pscale > 0) || !isfinite(o.pscale)) die("--pscale must be > 0");
    chk(o.typepref, {"low", "any"}, "typepref");
    chk(o.repredict, {"none", "double"}, "repredict");
    if (o.window < 0) die("--window must be >= 0");
    if (!(o.load > 0)) die("--load must be > 0");
    if (o.beta < 0) die("--beta must be >= 0");
    // --live <column>: the job-file column that names a job's family (user, batch, ...); "off" disables it
    if (o.live != "off") {
        if (o.order == "vsrpt") die("--live is not defined for --order vsrpt");
        if (o.repredict != "double") die("--live needs --repredict double (overrun events carry the censored observations)");
        if (o.live_k < 1 || !(o.live_cap >= 1) || !(o.live_prior >= 0) || !(o.live_eps >= 0)) die("bad --live_* value");
    }
    if (!(o.kclass == 0 || o.kclass > 1)) die("--kclass must be 0 (off) or > 1");
    if (o.order == "ufs" && o.live != "off") die("--order ufs cannot be combined with --live");
    if (!(o.fs_half >= 0) || !(o.fs_run >= 0) || !(o.fs_period >= 0)) die("--fs_half, --fs_run and --fs_period must be >= 0");
    if (!(o.fs_w > 0 && o.fs_w <= 1)) die("--fs_w must be in (0, 1]");
    if (o.fs_w < 1 && o.order != "ufs") die("--fs_w < 1 needs --order ufs");
    return o;
}

// ---------------------------------------------------------------- RNG (deterministic, compiler-independent)
struct SplitMix {
    uint64_t s;
    explicit SplitMix(uint64_t x) : s(x) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double unif() { return ((next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }  // (0,1)
    double normal() {  // Box-Muller, one value per call (second discarded for simplicity)
        double u1 = unif(), u2 = unif();
        return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
    }
};

// ---------------------------------------------------------------- simulator
struct QKey {
    int cls;  // vsrpt wc: 0 = virtually finished, 1 = not yet; 0 for every other order
    double key, submit;
    int jid;
    bool operator<(const QKey& o) const {
        if (cls != o.cls) return cls < o.cls;
        if (key != o.key) return key < o.key;
        if (submit != o.submit) return submit < o.submit;
        return jid < o.jid;
    }
};

struct SegTree {  // max over positions, find first position with value >= g
    int n = 0, sz = 1;
    vector<int> t;
    void init(int n_) {
        n = n_;
        sz = 1;
        while (sz < max(n, 1)) sz <<= 1;
        t.assign(2 * sz, -1);
    }
    void set(int i, int v) {
        i += sz;
        t[i] = v;
        for (i >>= 1; i; i >>= 1) t[i] = max(t[2 * i], t[2 * i + 1]);
    }
    int first_ge(int g) const {
        if (t[1] < g) return -1;
        int i = 1;
        while (i < sz) i = (t[2 * i] >= g) ? 2 * i : 2 * i + 1;
        return i - sz;
    }
};

// Treap over nodes keyed by (R, free, nid), augmented with the max free capacity in each subtree.
// Node index == nid; every nid is in at most one treap (one root per GPU type).
struct RTreap {
    vector<int> L, Rc, pri, mx, kf;
    vector<double> kR;
    uint64_t seed = 88172645463325252ULL;
    void init(int n) {
        L.assign(n, -1); Rc.assign(n, -1); pri.resize(n); mx.assign(n, 0); kf.assign(n, 0); kR.assign(n, 0);
        for (int i = 0; i < n; i++) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; pri[i] = (int)(seed >> 33); }
    }
    bool less_k(double r1, int f1, int n1, double r2, int f2, int n2) const {
        if (r1 != r2) return r1 < r2;
        if (f1 != f2) return f1 < f2;
        return n1 < n2;
    }
    bool lt(int a, int b) const { return less_k(kR[a], kf[a], a, kR[b], kf[b], b); }
    void pull(int t) {
        int m = kf[t];
        if (L[t] >= 0) m = max(m, mx[L[t]]);
        if (Rc[t] >= 0) m = max(m, mx[Rc[t]]);
        mx[t] = m;
    }
    // split into (< node x's key) and (>= key)
    void split(int t, double r, int f, int nid, int& a, int& b) {
        if (t < 0) { a = b = -1; return; }
        if (less_k(kR[t], kf[t], t, r, f, nid)) { split(Rc[t], r, f, nid, Rc[t], b); a = t; }
        else { split(L[t], r, f, nid, a, L[t]); b = t; }
        pull(t);
    }
    int merge(int a, int b) {
        if (a < 0) return b;
        if (b < 0) return a;
        if (pri[a] > pri[b]) { Rc[a] = merge(Rc[a], b); pull(a); return a; }
        L[b] = merge(a, L[b]); pull(b); return b;
    }
    void insert(int& root, int x, double r, int f) {
        kR[x] = r; kf[x] = f; L[x] = Rc[x] = -1; mx[x] = f;
        int a, b;
        split(root, r, f, x, a, b);
        root = merge(merge(a, x), b);
    }
    void erase(int& root, int x) { root = erase_rec(root, x); }
    int erase_rec(int t, int x) {
        if (t < 0) die("internal: treap erase");
        if (t == x) return merge(L[t], Rc[t]);
        if (lt(x, t)) L[t] = erase_rec(L[t], x);
        else Rc[t] = erase_rec(Rc[t], x);
        pull(t);
        return t;
    }
    // first node with key >= (r,f,nid) and free >= g
    int first_ge(int t, double r, int f, int nid, int g) const {
        if (t < 0 || mx[t] < g) return -1;
        if (less_k(kR[t], kf[t], t, r, f, nid)) return first_ge(Rc[t], r, f, nid, g);
        int x = first_ge(L[t], r, f, nid, g);
        if (x >= 0) return x;
        if (kf[t] >= g) return t;
        return first_ge(Rc[t], r, f, nid, g);
    }
    // last node with key < (r,f,nid) and free >= g
    int last_lt(int t, double r, int f, int nid, int g) const {
        if (t < 0 || mx[t] < g) return -1;
        if (!less_k(kR[t], kf[t], t, r, f, nid)) return last_lt(L[t], r, f, nid, g);
        int x = last_lt(Rc[t], r, f, nid, g);
        if (x >= 0) return x;
        if (kf[t] >= g) return t;
        return last_lt(L[t], r, f, nid, g);
    }
};

int main(int argc, char** argv) {
    auto wall0 = chrono::steady_clock::now();
    Opt o = parse_args(argc, argv);

    // ---------------- read nodes
    Csv nc = read_csv(o.nodes, {"nid", "type", "cap", "tier"}, true);
    int NN = (int)nc.cols[0].size();
    if (NN == 0) die("no nodes");
    vector<int> ncap(NN), ntype_raw(NN), ntier_raw(NN);
    {
        // nodes are addressed by row order; nid column is checked to be 0..N-1
        for (int i = 0; i < NN; i++) {
            if ((int)nc.cols[0][i] != i) die("nodes.csv: nid must be 0..N-1 in file order");
            ntype_raw[i] = (int)nc.cols[1][i];
            ncap[i] = (int)llround(nc.cols[2][i]);
            ntier_raw[i] = (int)nc.cols[3][i];
            if (ncap[i] <= 0) die("nodes.csv: cap must be > 0");
        }
    }
    long long Ctot = 0;
    for (int c : ncap) Ctot += c;
    const double C = (double)Ctot;

    // ---------------- read jobs
    string predcol = o.pred == "oracle" ? "dur" : o.pred;
    vector<string> want = {"jid", "submit", "dur", "ninst", "gpi", "treq", predcol};
    if (o.split >= 0) want.push_back("split");
    int ucol = -1;
    if (o.live != "off") { ucol = (int)want.size(); want.push_back(o.live); }
    int fcol = -1;
    if (o.order == "ufs") { fcol = (int)want.size(); want.push_back(o.fs_col); }
    Csv jc = read_csv(o.jobs, want, true);
    size_t NR = jc.cols[0].size();
    auto wall_read = chrono::steady_clock::now();

    // selection
    vector<int> sel;
    sel.reserve(NR);
    for (size_t r = 0; r < NR; r++) {
        if (o.split >= 0 && (int)llround(jc.cols[7][r]) != o.split) continue;
        sel.push_back((int)r);
    }
    // stable sort by submit (file should already be sorted)
    stable_sort(sel.begin(), sel.end(), [&](int a, int b) { return jc.cols[1][a] < jc.cols[1][b]; });
    int nsel = (int)sel.size();

    // noise: one draw per selected job, in selection order
    vector<double> zs(nsel, 0.0);
    if (o.noise > 0) {
        SplitMix rng((uint64_t)o.seed * 0x2545F4914F6CDD1DULL + 12345);
        for (int i = 0; i < nsel; i++) zs[i] = rng.normal();
    }

    // ---------------- GPU types (typed-world view, used for feasibility in every world)
    map<int, int> tmap;  // raw type -> dense
    for (int i = 0; i < NN; i++) tmap.emplace(ntype_raw[i], 0);
    {
        int k = 0;
        for (auto& kv : tmap) kv.second = k++;
    }
    int NT_raw = (int)tmap.size();
    vector<int> tier_of_type(NT_raw, 0);
    for (int i = 0; i < NN; i++) tier_of_type[tmap[ntype_raw[i]]] = ntier_raw[i];
    // typed feasibility: a job with gpi g, ninst k, treq r is feasible iff the empty eligible nodes
    // offer >= k slots of size g.
    auto feas_slots = [&](int g, int treq) -> long long {
        long long s = 0;
        for (int i = 0; i < NN; i++) {
            if (treq >= 0 && ntype_raw[i] != treq) continue;
            s += ncap[i] / g;
        }
        return s;
    };
    map<pair<int, int>, long long> feas_cache;

    // ---------------- build world jobs
    struct J {
        int jid;
        double submit, dur, phat;  // world-scaled dur and phat
        double dur_orig, phat_orig;
        long long demand_orig;  // original ninst*gpi (centi-GPUs)
        int ninst, gpi, treq;  // world view
        long long demand;      // world demand
        double key;
        int user = 0;          // v3: family id for --live
        int fuser = 0;         // v3: user id for --order ufs
    };
    vector<J> jobs;
    jobs.reserve(nsel);
    int n_infeasible = 0, n_badpred = 0;
    double sumwork = 0;
    double firstsub = INF, lastsub = -INF;
    for (int i = 0; i < nsel; i++) {
        int r = sel[i];
        double dur = jc.cols[2][r];
        int ninst = (int)llround(jc.cols[3][r]);
        int gpi = (int)llround(jc.cols[4][r]);
        int treq = (int)llround(jc.cols[5][r]);
        double ph = jc.cols[6][r];
        if (!(dur > 0) || ninst < 1 || gpi < 1) { n_infeasible++; continue; }
        auto fk = make_pair(gpi, treq);
        auto it = feas_cache.find(fk);
        long long slots = it == feas_cache.end() ? (feas_cache[fk] = feas_slots(gpi, treq)) : it->second;
        if (slots < ninst) { n_infeasible++; continue; }
        if (!(ph > 0) || !isfinite(ph)) { n_badpred++; ph = max(1e-6, isfinite(ph) ? ph : 1e-6); if (!(ph > 0)) ph = 1e-6; }
        if (o.noise > 0) {
            double z = zs[i];
            if (o.noise_mode == "under") z = -fabs(z);
            else if (o.noise_mode == "over") z = fabs(z);
            ph *= exp(o.noise * z);
        }
        ph *= o.pscale;  // section 7: rank-preserving bias, applied after noise
        J j;
        j.jid = (int)llround(jc.cols[0][r]);
        if (ucol >= 0) j.user = (int)llround(jc.cols[ucol][r]);
        if (fcol >= 0) j.fuser = (int)llround(jc.cols[fcol][r]);
        j.submit = jc.cols[1][r];
        j.dur_orig = dur;
        j.phat_orig = ph;
        j.demand_orig = (long long)ninst * gpi;
        double tot = (double)ninst * gpi;
        if (o.world == "serial") {
            j.ninst = 1; j.gpi = (int)Ctot; j.treq = -1; j.demand = Ctot;
            j.dur = tot * dur / C; j.phat = tot * ph / C;
        } else if (o.world == "pooled") {
            j.ninst = 1; j.gpi = ninst * gpi; j.treq = -1; j.demand = (long long)ninst * gpi;
            j.dur = dur; j.phat = ph;
        } else {
            j.ninst = ninst; j.gpi = gpi; j.treq = (o.world == "typed") ? treq : -1;
            j.demand = (long long)ninst * gpi; j.dur = dur; j.phat = ph;
        }
        sumwork += tot * dur;
        firstsub = min(firstsub, j.submit);
        lastsub = max(lastsub, j.submit);
        jobs.push_back(j);
    }
    int n = (int)jobs.size();
    if (n == 0) die("no jobs selected");
    double span_nat = lastsub - firstsub;
    double rho_nat = span_nat > 0 ? sumwork / (C * span_nat) : INF;
    double X = o.load;
    if (o.rho > 0) {
        if (!(span_nat > 0)) die("--rho needs a positive arrival span");
        X = o.rho / rho_nat;
    }
    double rho_applied = rho_nat * X;
    double t0 = firstsub;
    for (auto& j : jobs) j.submit = t0 + (j.submit - t0) / X;
    double span = (lastsub - t0) / X;

    // ---------------- world nodes
    int WN;
    vector<int> wcap, wtype;  // dense type per world node
    vector<int> wtier_of_type;
    int NT;
    if (o.world == "serial" || o.world == "pooled") {
        WN = 1; wcap = {(int)Ctot}; wtype = {0}; NT = 1; wtier_of_type = {0};
    } else if (o.world == "nodes") {
        WN = NN; wcap = ncap; wtype.assign(NN, 0); NT = 1; wtier_of_type = {0};
    } else {
        WN = NN; wcap = ncap; wtype.resize(NN);
        for (int i = 0; i < NN; i++) wtype[i] = tmap[ntype_raw[i]];
        NT = NT_raw; wtier_of_type = tier_of_type;
    }
    // job treq -> dense type list; groups by tier for typepref
    // eligibility: treq>=0 -> {dense(treq)}; -1 -> all types.
    vector<int> jtype(n, -1);  // -1 = any
    for (int i = 0; i < n; i++) {
        if (jobs[i].treq >= 0) {
            auto it = tmap.find(jobs[i].treq);
            jtype[i] = it->second;  // feasibility guaranteed it exists
        }
    }
    vector<int> all_types(NT);
    for (int t = 0; t < NT; t++) all_types[t] = t;
    // tier groups for typepref low
    vector<vector<int>> tier_groups;
    {
        map<int, vector<int>> g;
        for (int t = 0; t < NT; t++) g[wtier_of_type[t]].push_back(t);
        for (auto& kv : g) tier_groups.push_back(kv.second);
    }
    bool use_tiers = (o.world == "typed" && o.typepref == "low");

    // distinct gpi values
    vector<int> gvals;
    for (auto& j : jobs) gvals.push_back(j.gpi);
    sort(gvals.begin(), gvals.end());
    gvals.erase(unique(gvals.begin(), gvals.end()), gvals.end());
    int G = (int)gvals.size();
    vector<int> jg(n);
    for (int i = 0; i < n; i++) jg[i] = (int)(lower_bound(gvals.begin(), gvals.end(), jobs[i].gpi) - gvals.begin());

    // ---------------- cluster state
    vector<int> wfree = wcap;
    vector<long long> cnt((size_t)NT * G, 0);  // slots per (type, gpi)
    vector<long long> tfree(NT, 0);
    vector<set<pair<int, int>>> nset(NT);  // (free, nid)
    bool need_seg = (o.place == "first" || o.place == "align");
    vector<SegTree> seg(NT);
    vector<vector<int>> tnodes(NT);  // nids of each type, ascending
    vector<int> npos(WN);            // position in tnodes
    for (int i = 0; i < WN; i++) {
        int t = wtype[i];
        npos[i] = (int)tnodes[t].size();
        tnodes[t].push_back(i);
    }
    for (int t = 0; t < NT; t++) seg[t].init((int)tnodes[t].size());
    for (int i = 0; i < WN; i++) {
        int t = wtype[i];
        tfree[t] += wfree[i];
        nset[t].insert({wfree[i], i});
        long long* c = &cnt[(size_t)t * G];
        for (int g = 0; g < G; g++) c[g] += wfree[i] / gvals[g];
        if (need_seg) seg[t].set(npos[i], wfree[i]);
    }
    long long used = 0;
    // ---- align placement state: per-node multiset of predicted ends of placed units.
    // A node whose largest predicted end R_v is > now lives in hi[type] (treap keyed by (R_v, free, nid));
    // otherwise (empty, or every unit overdue) in lo[type] ordered by (free, nid), where R_v = now.
    bool align = (o.place == "align" && WN > 1);  // pooled/serial: one node, align == first
    double tnow = t0;
    vector<multiset<double>> npend(align ? WN : 0);
    vector<int> nwhere(align ? WN : 0, 0);  // 0 = lo, 1 = hi
    vector<set<pair<int, int>>> lo(NT);
    vector<int> hiroot(NT, -1);
    RTreap trp;
    priority_queue<pair<double, int>, vector<pair<double, int>>, greater<>> hiexp;  // (R_v, nid) lazy moves hi->lo
    vector<int> lo_free(align ? WN : 0, 0);
    auto reindex = [&](int nid) {
        int t = wtype[nid];
        if (nwhere[nid] == 1) trp.erase(hiroot[t], nid);
        else lo[t].erase({lo_free[nid], nid});
        double R = npend[nid].empty() ? -INF : *npend[nid].rbegin();
        if (R > tnow) {
            nwhere[nid] = 1;
            trp.insert(hiroot[t], nid, R, wfree[nid]);
            hiexp.push({R, nid});
        } else {
            nwhere[nid] = 0;
            lo_free[nid] = wfree[nid];
            lo[t].insert({wfree[nid], nid});
        }
    };
    if (align) {
        trp.init(WN);
        for (int i = 0; i < WN; i++) { lo_free[i] = wfree[i]; lo[wtype[i]].insert({wfree[i], i}); }
    }
    auto align_expire = [&]() {
        while (!hiexp.empty() && hiexp.top().first <= tnow) {
            auto [R, nid] = hiexp.top();
            hiexp.pop();
            if (nwhere[nid] == 1 && trp.kR[nid] == R) reindex(nid);
        }
    };
    auto set_free = [&](int nid, int nf) {
        int of = wfree[nid];
        int t = wtype[nid];
        nset[t].erase({of, nid});
        nset[t].insert({nf, nid});
        long long* c = &cnt[(size_t)t * G];
        for (int g = 0; g < G; g++) {
            int gv = gvals[g];
            if (gv > of && gv > nf) break;  // gvals sorted ascending: no slot change beyond
            c[g] += nf / gv - of / gv;
        }
        tfree[t] += nf - of;
        wfree[nid] = nf;
        if (need_seg) seg[t].set(npos[nid], nf);
        if (align) reindex(nid);
    };
    auto fits = [&](int i) -> bool {
        long long s = 0;
        int g = jg[i];
        if (jtype[i] >= 0) return cnt[(size_t)jtype[i] * G + g] >= jobs[i].ninst;
        for (int t = 0; t < NT; t++) {
            s += cnt[(size_t)t * G + g];
            if (s >= jobs[i].ninst) return true;
        }
        return false;
    };

    // placement storage
    vector<int> uoff(n + 1, 0);
    for (int i = 0; i < n; i++) uoff[i + 1] = uoff[i] + jobs[i].ninst;
    vector<int> unode(uoff[n], -1);

    // pick a node in type group for one unit of size g
    double cur_e = 0;  // predicted end of the job being placed (align)
    auto pick_in_types = [&](const vector<int>& types, int g) -> int {
        int best = -1, bf = 0;
        if (align) {
            // minimise (ext, slack, free, nid); ext = max(0, e - R_v), slack = max(0, R_v - e), R_v >= now
            double e = cur_e, bx = INF, bs = INF;
            for (int t : types) {
                int root = hiroot[t], y = -1;
                double ext = INF, slk = INF;
                int x = trp.first_ge(root, e, INT_MIN, INT_MIN, g);  // smallest R_v >= e with room
                if (x >= 0) {
                    double R = trp.kR[x];
                    y = trp.first_ge(root, R, g, -1, g);
                    ext = 0; slk = R - e;
                } else {
                    x = trp.last_lt(root, e, INT_MIN, INT_MIN, g);  // largest R_v < e with room
                    if (x >= 0) {
                        double R = trp.kR[x];
                        y = trp.first_ge(root, R, g, -1, g);
                        ext = e - R; slk = 0;
                    }
                }
                auto consider = [&](int yy, double ex, double sl) {
                    if (yy < 0) return;
                    int fy = wfree[yy];
                    if (best < 0 || ex < bx || (ex == bx && (sl < bs || (sl == bs && (fy < bf || (fy == bf && yy < best)))))) {
                        best = yy; bx = ex; bs = sl; bf = fy;
                    }
                };
                consider(y, ext, slk);
                // nodes whose R_v is "now" (empty, or all units overdue); always compared so that the
                // degenerate case e <= now is exact as well
                auto it = lo[t].lower_bound({g, -1});
                if (it != lo[t].end()) consider(it->second, max(0.0, e - tnow), max(0.0, tnow - e));
            }
            return best;
        }
        for (int t : types) {
            if (o.place == "pack") {
                auto it = nset[t].lower_bound({g, -1});
                if (it == nset[t].end()) continue;
                if (best < 0 || it->first < bf || (it->first == bf && it->second < best)) { best = it->second; bf = it->first; }
            } else if (o.place == "spread") {
                if (nset[t].empty()) continue;
                int mf = nset[t].rbegin()->first;
                if (mf < g) continue;
                auto it = nset[t].lower_bound({mf, -1});
                if (best < 0 || mf > bf || (mf == bf && it->second < best)) { best = it->second; bf = mf; }
            } else {
                int p = seg[t].first_ge(g);
                if (p < 0) continue;
                int nid = tnodes[t][p];
                if (best < 0 || nid < best) best = nid;
            }
        }
        return best;
    };
    vector<int> tmp_types;
    // node for the next unit of job i under the placement rule (no state change); cur_e must be set
    auto pick_unit = [&](int i) -> int {
        int g = jobs[i].gpi, nid = -1;
        if (jtype[i] >= 0) {
            tmp_types.assign(1, jtype[i]);
            nid = pick_in_types(tmp_types, g);
        } else if (use_tiers) {
            for (auto& grp : tier_groups) {
                nid = pick_in_types(grp, g);
                if (nid >= 0) break;
            }
        } else {
            nid = pick_in_types(all_types, g);
        }
        return nid;
    };
    auto place_job = [&](int i, double e) {
        int g = jobs[i].gpi;
        cur_e = e;
        if (align) align_expire();
        for (int u = 0; u < jobs[i].ninst; u++) {
            int nid = pick_unit(i);
            if (nid < 0) die("internal: placement failed after fit check");
            unode[uoff[i] + u] = nid;
            if (align) npend[nid].insert(e);  // units of this job placed earlier count as running
            set_free(nid, wfree[nid] - g);
        }
        used += jobs[i].demand;
    };
    auto release_job = [&](int i, double e) {
        int g = jobs[i].gpi;
        for (int u = 0; u < jobs[i].ninst; u++) {
            int nid = unode[uoff[i] + u];
            if (align) npend[nid].erase(npend[nid].find(e));
            set_free(nid, wfree[nid] + g);
        }
        used -= jobs[i].demand;
    };

    // ---------------- order keys
    // boost uses ORIGINAL job quantities in every world; serial uses the work form for both metrics
    double gbar = 0;
    for (auto& j : jobs) gbar += (double)j.demand_orig;
    gbar /= n;
    bool boost_work = (o.metric == "work" || o.world == "serial");
    // v3: the size that enters a key may be rounded to a power of --kclass (order-of-magnitude classes;
    // jobs of one class are then ordered by submit), and may carry the family multiplier of --live
    const double lkc = o.kclass > 1 ? log(o.kclass) : 0;
    auto qz = [&](double m) { return lkc > 0 ? exp(lkc * round(log(m) / lkc)) : m; };
    auto keyfn = [&](int i, double mult) -> double {
        const J& j = jobs[i];
        if (o.order == "fifo") return j.submit;
        if (o.order == "ufs") return 0.0;  // set from the user's usage when the job arrives
        if (o.order == "spjf") return qz(j.phat * mult);
        if (o.order == "swf") return qz(j.phat * mult * (double)j.demand);
        if (o.order == "boost") {
            double m = qz((boost_work ? j.phat_orig * (double)j.demand_orig / gbar : j.phat_orig) * mult);
            return isinf(o.beta) ? m : j.submit + o.beta * m;
        }
        return INF;  // vsrpt: set at virtual completion
    };
    for (int i = 0; i < n; i++) jobs[i].key = keyfn(i, 1.0);

    // ---------------- dynamic state
    vector<double> st(n, -1), en(n, -1), pend(n, 0), phat_eff(n), shadow0(n, -1), shadow_t(n, -1);
    vector<long long> seqno(n, -1);
    long long seq_ctr = 0;
    bool vwc = (o.order == "vsrpt" && o.vsrpt == "wc");
    vector<char> inq(n, 0), vdone(n, 0);
    vector<double> qkey(n, 0);  // vsrpt wc: current key of a job in the queue
    for (int i = 0; i < n; i++) phat_eff[i] = jobs[i].phat;
    set<QKey> queue;              // eligible waiting jobs, policy order
    set<int> waiting;             // all arrived, not started (index order == arrival order)
    set<pair<double, int>> running;  // (predicted end key, idx)
    priority_queue<pair<double, int>, vector<pair<double, int>>, greater<>> comp;
    priority_queue<pair<double, int>, vector<pair<double, int>>, greater<>> repq;
    bool dbl = (o.repredict == "double");
    // vsrpt virtual machine
    bool vs = (o.order == "vsrpt");
    struct VK {
        double rem, submit;
        int idx;
        bool operator>(const VK& b) const {
            if (rem != b.rem) return rem > b.rem;
            if (submit != b.submit) return submit > b.submit;
            return idx > b.idx;
        }
    };
    priority_queue<VK, vector<VK>, greater<VK>> vheap;
    double vlast = t0;
    double vtop_rem = 0;  // remaining of current top (kept separately since heap elements are const)
    bool vtop_valid = false;
    // we manage top remaining explicitly: when top changes we load it
    auto vload = [&]() {
        if (!vtop_valid && !vheap.empty()) { vtop_rem = vheap.top().rem; vtop_valid = true; }
    };
    auto vnext = [&]() -> double {
        vload();
        if (vheap.empty()) return INF;
        return vlast + vtop_rem / C;
    };

    long long n_bypass = 0, n_ooo_fifo = 0, n_passes = 0, n_bf_reject = 0;
    // v3 --live: per family (user) the log ratios true/predicted of its last live_k finished jobs and, for
    // members that are running past their prediction, the censored ratio elapsed/predicted. The family
    // multiplier is exp(mean of these with live_prior pseudo-observations at ratio 1), clipped to
    // [1/live_cap, live_cap]; censored ratios count only when they exceed the finished-only mean.
    // Waiting members are re-keyed and their predicted duration rescaled whenever it moves by > live_eps.
    bool live = (o.live != "off");
    struct Fam { deque<double> done; map<int, double> over; double logm = 0; set<int> q; };
    unordered_map<int, Fam> fam;
    long long n_live_upd = 0, n_live_rekey = 0;
    const double LCAP = live ? log(o.live_cap) : 0;
    auto live_recompute = [&](int u) {
        Fam& F = fam[u];
        double sd = 0;
        for (double x : F.done) sd += x;
        double base = sd / ((double)F.done.size() + o.live_prior);
        double s = sd, cnt = (double)F.done.size();
        for (auto& kvp : F.over)
            if (kvp.second > base) { s += kvp.second; cnt += 1; }
        double lm = cnt + o.live_prior > 0 ? s / (cnt + o.live_prior) : 0;
        lm = max(o.live_floor > 0 ? log(o.live_floor) : -LCAP, min(LCAP, lm));  // --live_floor 1: raise only
        if (fabs(lm - F.logm) <= o.live_eps) return;
        F.logm = lm;
        n_live_upd++;
        double mult = exp(lm);
        for (int j : F.q) {
            queue.erase({0, jobs[j].key, jobs[j].submit, j});
            phat_eff[j] = jobs[j].phat * mult;
            jobs[j].key = keyfn(j, mult);
            queue.insert({0, jobs[j].key, jobs[j].submit, j});
            n_live_rekey++;
        }
    };
    // v3 --order ufs: fair share across users. A user's usage is the GPU time its jobs have received
    // (centi-GPU-seconds, running jobs included up to now), halved every --fs_half seconds (0: never).
    // Waiting jobs are ordered by their user's usage plus --fs_run seconds of the capacity the user
    // holds right now; ties by submit time, so one user's jobs stay in FIFO order. No predictions.
    // With decay the key is log(usage) + ln2/half * time, which is constant for a user with no running
    // job, so only users that are running and waiting need new keys. Those keys are refreshed before
    // every pass (--fs_period 0) or every --fs_period seconds, as schedulers that recompute priorities
    // on a timer do; between refreshes a user's waiting jobs keep the key of the last refresh.
    // --fs_w w < 1 mixes in the job's own prediction: job key = w * (user key) + (1 - w) * log(predicted
    // work in original quantities), i.e. waiting jobs are ordered by usage^w * (predicted work)^(1-w).
    // The user key is then the log form with or without decay. Users with no usage yet keep key -inf
    // (first, among themselves by submit time), exactly as in pure fair share.
    bool ufs = (o.order == "ufs");
    const bool fs_mix = ufs && o.fs_w < 1;
    struct UF { double U = 0, tau = 0, key = -INF; long long run = 0; set<int> q; };
    unordered_map<int, UF> uf;
    set<int> uhot;
    const double fs_lam = o.fs_half > 0 ? log(2.0) / o.fs_half : 0;
    const bool fs_log = fs_lam > 0 || fs_mix;
    long long n_fs_rekey = 0;
    vector<double> fs_lm;
    if (fs_mix) {
        fs_lm.resize(n);
        for (int j = 0; j < n; j++) fs_lm[j] = log(max(1e-300, jobs[j].phat_orig * (double)jobs[j].demand_orig));
    }
    auto uf_jkey = [&](int j, double k) -> double { return fs_mix ? o.fs_w * k + (1 - o.fs_w) * fs_lm[j] : k; };
    auto uf_get = [&](int u) -> UF& {
        auto itf = uf.find(u);
        if (itf == uf.end()) { UF f; f.tau = t0; f.key = fs_log ? -INF : 0.0; itf = uf.emplace(u, f).first; }
        return itf->second;
    };
    auto uf_advance = [&](UF& F, double t) {
        double dt = t - F.tau;
        if (dt > 0) {
            if (fs_lam > 0) F.U = F.U * exp(-fs_lam * dt) + (double)F.run * (-expm1(-fs_lam * dt)) / fs_lam;
            else F.U += (double)F.run * dt;
            F.tau = t;
        }
    };
    auto uf_rekey = [&](int u, double t) {
        UF& F = uf_get(u);
        uf_advance(F, t);
        double v = F.U + o.fs_run * (double)F.run;
        double k = fs_log ? (v > 0 ? log(v) + fs_lam * (t - t0) : -INF) : v;
        // equal up to rounding (an idle user's key is constant in exact arithmetic): leave the queue alone
        if (k == F.key || fabs(k - F.key) <= 1e-12 * max(1.0, fabs(k))) return;
        F.key = k;
        for (int j : F.q) {
            queue.erase({0, jobs[j].key, jobs[j].submit, j});
            jobs[j].key = uf_jkey(j, k);
            queue.insert({0, jobs[j].key, jobs[j].submit, j});
            n_fs_rekey++;
        }
    };
    auto uf_hot = [&](int u) {
        UF& F = uf_get(u);
        if (F.run > 0 && !F.q.empty()) uhot.insert(u); else uhot.erase(u);
    };
    double fs_next = t0;  // next timed refresh of the keys (--fs_period > 0)
    long long run_version = 0, sh_cache_ver = -1;
    int sh_cache_head = -1;
    double sh_cache_T = 0, sh_cache_E = 0;
    long long sh_cache_slots = 0;
    bool easy_node = (o.easy == "node");
    vector<long long> rej_stamp((size_t)G * (NT + 1), -1);
    vector<int> rej_min((size_t)G * (NT + 1), 0);
    long long rej_epoch = 0;

    // scratch overlay for EASY
    vector<int> scr_free(WN), scr_ver(WN, 0);
    int cur_ver = 0;

    // placement for a start at time t; split from start_job so that EASY-node can try and undo it
    auto start_placed = [&](int i, double t, bool bypass) {
        st[i] = t;
        seqno[i] = seq_ctr++;
        inq[i] = 0;
        en[i] = t + jobs[i].dur;
        comp.push({en[i], i});
        pend[i] = t + phat_eff[i];
        running.insert({pend[i], i});
        if (dbl) repq.push({pend[i], i});
        if (bypass) n_bypass++;
        if (*waiting.begin() != i) n_ooo_fifo++;
        waiting.erase(i);
        if (live) fam[jobs[i].user].q.erase(i);
        if (ufs) {
            int u = jobs[i].fuser;
            UF& F = uf_get(u);
            uf_advance(F, t);
            F.run += jobs[i].demand;
            F.q.erase(i);
            if (o.fs_run > 0) uf_rekey(u, t);  // the charge for held capacity counts at once
            uf_hot(u);
        }
        run_version++;
    };
    auto start_job = [&](int i, double t, bool bypass) {
        place_job(i, t + phat_eff[i]);
        start_placed(i, t, bypass);
    };

    // shadow computation for head h at time t. Returns T_h and E.
    auto shadow = [&](int h, double t, double& T, double& E, long long& slotsT) {
        // cache is valid if nothing in the running set changed and no running job is overdue
        // (overdue jobs are treated as ending "now", which moves with t)
        if (sh_cache_head == h && sh_cache_ver == run_version && (running.empty() || running.begin()->first >= t)) { T = sh_cache_T; E = sh_cache_E; slotsT = sh_cache_slots; return; }
        cur_ver++;
        int g = jobs[h].gpi;
        int gi = jg[h];
        long long slots = 0, fr = 0;
        auto is_elig = [&](int t_) { return jtype[h] < 0 || jtype[h] == t_; };
        for (int t_ = 0; t_ < NT; t_++)
            if (is_elig(t_)) { slots += cnt[(size_t)t_ * G + gi]; fr += tfree[t_]; }
        T = INF;
        auto it = running.begin();
        while (it != running.end()) {
            double pe = max(it->first, t);
            if (T < INF && pe > T) break;
            int i = it->second;
            for (int u = 0; u < jobs[i].ninst; u++) {
                int nid = unode[uoff[i] + u];
                if (!is_elig(wtype[nid])) continue;
                if (scr_ver[nid] != cur_ver) { scr_ver[nid] = cur_ver; scr_free[nid] = wfree[nid]; }
                int of = scr_free[nid], nf = of + jobs[i].gpi;
                scr_free[nid] = nf;
                slots += nf / g - of / g;
                fr += jobs[i].gpi;
            }
            if (T == INF && slots >= jobs[h].ninst) T = pe;
            ++it;
        }
        if (T == INF) die("internal: head never fits in shadow replay");
        E = (double)fr - (double)jobs[h].demand;
        slotsT = slots;
        sh_cache_head = h; sh_cache_ver = run_version; sh_cache_T = T; sh_cache_E = E; sh_cache_slots = slots;
    };

    bool isgreedy = o.queue == "greedy", iseasy = o.queue == "easy";
    // ---- clustersim_flat: flat mirror of `queue` (same jobs, same order) for scans without a bound
    struct FS { int jid, sig, ninst; double phat; };
    const bool flat = (isgreedy || iseasy) && o.window >= 1000000000 && !live && !ufs;
    vector<QKey> fk;                   // keys, for binary search
    vector<FS> fs;                     // what a scan reads; fs[p] belongs to fk[p]
    size_t foff = 0;                   // first live position (the head of the queue)
    vector<long long> fslots((size_t)G * (NT + 1), 0);   // units of each (gpi, type) signature that fit now
    auto f_slots = [&]() {
        for (int g = 0; g < G; g++) {
            long long s = 0;
            for (int t = 0; t < NT; t++) { long long c = cnt[(size_t)t * G + g]; fslots[(size_t)g * (NT + 1) + (t + 1)] = c; s += c; }
            fslots[(size_t)g * (NT + 1)] = s;
        }
    };
    auto f_pos = [&](const QKey& k) -> size_t { return (size_t)(lower_bound(fk.begin() + foff, fk.end(), k) - fk.begin()); };
    auto f_ins = [&](const QKey& k) {
        if (!flat) return;
        size_t p = f_pos(k);
        int j = k.jid;
        fk.insert(fk.begin() + p, k);
        fs.insert(fs.begin() + p, FS{j, (int)((size_t)jg[j] * (NT + 1) + (jtype[j] + 1)), jobs[j].ninst, phat_eff[j]});
    };
    auto f_del_at = [&](size_t p) { fk.erase(fk.begin() + p); fs.erase(fs.begin() + p); };
    auto f_del = [&](const QKey& k) {
        if (!flat) return;
        size_t p = f_pos(k);
        if (p >= fk.size() || fk[p].jid != k.jid) die("internal: flat queue out of step (erase)");
        if (p != foff) { f_del_at(p); return; }
        foff++;
        if (foff > 4096 && foff * 2 > fk.size()) { fk.erase(fk.begin(), fk.begin() + foff); fs.erase(fs.begin(), fs.begin() + foff); foff = 0; }
    };
    auto pass = [&](double t) {
        n_passes++;
        while (!queue.empty()) {
            int h = queue.begin()->jid;
            if (!fits(h)) break;
            f_del(*queue.begin());
            queue.erase(queue.begin());
            start_job(h, t, false);
        }
        if (queue.empty() || o.queue == "strict" || o.window == 0) return;
        auto it = queue.begin();
        int h = it->jid;
        double T = 0, E = 0;
        long long slotsT = 0;
        if (iseasy) {
            shadow(h, t, T, E, slotsT);
            if (shadow0[h] < 0) { shadow0[h] = T; shadow_t[h] = t; }
        }
        const int gh = jobs[h].gpi;
        const long long need_h = jobs[h].ninst;
        auto elig_h = [&](int nid) { return jtype[h] < 0 || jtype[h] == wtype[nid]; };
        vector<pair<int, int>> touched;  // (nid, old freeT) for undo
        rej_epoch++;
        if (flat) {
            if (fk.size() - foff != queue.size() || fs[foff].jid != h) die("internal: flat queue out of step (scan)");
            f_slots();
            size_t idx = foff + 1;
            while (idx < fs.size()) {
                const FS fe = fs[idx];
                int j = fe.jid;
                if ((long long)fe.ninst <= fslots[fe.sig]) {
                    bool ok = false;
                    if (isgreedy) ok = true;
                    else if (t + fe.phat <= T) ok = true;
                    else if (!easy_node) {
                        if ((double)jobs[j].demand <= E) { ok = true; E -= (double)jobs[j].demand; }
                    } else {
                        // node-aware: place c with the normal rule, take its units out of the predicted free
                        // capacity at T on the head's eligible nodes, keep it only if the head still fits at T
                        double e = t + fe.phat;
                        // deterministic rules: a job with the same (gpi, type) and at least as many units as one
                        // rejected since the last start in this pass places its first units identically -> reject
                        size_t sig = (size_t)fe.sig;
                        if (!align && rej_stamp[sig] == rej_epoch && fe.ninst >= rej_min[sig]) { n_bf_reject++; ++idx; continue; }
                        // place unit by unit, taking each unit out of freeT on the head's eligible nodes;
                        // slot losses only accumulate, so abort as soon as the head no longer fits at T
                        cur_e = e;
                        if (align) align_expire();
                        touched.clear();
                        long long s2 = slotsT;
                        int gj = jobs[j].gpi, placed = 0;
                        bool fail = false;
                        for (int u = 0; u < jobs[j].ninst; u++) {
                            int nid = pick_unit(j);
                            if (nid < 0) die("internal: placement failed after fit check");
                            if (elig_h(nid)) {
                                if (scr_ver[nid] != cur_ver) { scr_ver[nid] = cur_ver; scr_free[nid] = wfree[nid]; }
                                int oldF = scr_free[nid], nf = oldF - gj;
                                long long d = nf / gh - oldF / gh;
                                if (s2 + d < need_h) { fail = true; break; }
                                touched.push_back({nid, oldF});
                                scr_free[nid] = nf;
                                s2 += d;
                            }
                            unode[uoff[j] + u] = nid;
                            if (align) npend[nid].insert(e);
                            set_free(nid, wfree[nid] - gj);
                            placed++;
                        }
                        if (!fail) {
                            used += jobs[j].demand;
                            slotsT = s2;
                            queue.erase(fk[idx]);
                            f_del_at(idx);
                            start_placed(j, t, true);
                            rej_epoch++;
                            f_slots();
                            continue;
                        }
                        for (int k = (int)touched.size() - 1; k >= 0; k--) scr_free[touched[k].first] = touched[k].second;
                        for (int u = placed - 1; u >= 0; u--) {
                            int nid = unode[uoff[j] + u];
                            if (align) npend[nid].erase(npend[nid].find(e));
                            set_free(nid, wfree[nid] + gj);
                        }
                        if (!align && (rej_stamp[sig] != rej_epoch || jobs[j].ninst < rej_min[sig])) {
                            rej_stamp[sig] = rej_epoch; rej_min[sig] = jobs[j].ninst;
                        }
                        n_bf_reject++;
                    }
                    if (ok) {
                        queue.erase(fk[idx]);
                        f_del_at(idx);
                        start_job(j, t, true);
                        rej_epoch++;
                        f_slots();
                        if (iseasy && easy_node) {
                            // j ends by T, so its units are free again at T: pin freeT of its nodes to the value
                            // before j was placed (otherwise later candidates would read the reduced live free)
                            int gj = jobs[j].gpi;
                            for (int u = 0; u < jobs[j].ninst; u++) {
                                int nid = unode[uoff[j] + u];
                                if (!elig_h(nid) || scr_ver[nid] == cur_ver) continue;
                                int k = 0;
                                for (int u2 = 0; u2 < jobs[j].ninst; u2++) k += (unode[uoff[j] + u2] == nid);
                                scr_ver[nid] = cur_ver;
                                scr_free[nid] = wfree[nid] + k * gj;
                            }
                        }
                        continue;
                    }
                }
                ++idx;
            }
            return;
        }
        QKey lastkept = *it;  // v3: last queue entry examined and left waiting (the head to begin with)
        ++it;
        int scanned = 0;
        while (it != queue.end() && scanned < o.window) {
            scanned++;
            int j = it->jid;
            if (fits(j)) {
                bool ok = false;
                if (isgreedy) ok = true;
                else if (t + phat_eff[j] <= T) ok = true;
                else if (!easy_node) {
                    if ((double)jobs[j].demand <= E) { ok = true; E -= (double)jobs[j].demand; }
                } else {
                    // node-aware: place c with the normal rule, take its units out of the predicted free
                    // capacity at T on the head's eligible nodes, keep it only if the head still fits at T
                    double e = t + phat_eff[j];
                    // deterministic rules: a job with the same (gpi, type) and at least as many units as one
                    // rejected since the last start in this pass places its first units identically -> reject
                    size_t sig = (size_t)jg[j] * (NT + 1) + (jtype[j] + 1);
                    if (!align && rej_stamp[sig] == rej_epoch && jobs[j].ninst >= rej_min[sig]) { n_bf_reject++; lastkept = *it; ++it; continue; }
                    // place unit by unit, taking each unit out of freeT on the head's eligible nodes;
                    // slot losses only accumulate, so abort as soon as the head no longer fits at T
                    cur_e = e;
                    if (align) align_expire();
                    touched.clear();
                    long long s2 = slotsT;
                    int gj = jobs[j].gpi, placed = 0;
                    bool fail = false;
                    for (int u = 0; u < jobs[j].ninst; u++) {
                        int nid = pick_unit(j);
                        if (nid < 0) die("internal: placement failed after fit check");
                        if (elig_h(nid)) {
                            if (scr_ver[nid] != cur_ver) { scr_ver[nid] = cur_ver; scr_free[nid] = wfree[nid]; }
                            int oldF = scr_free[nid], nf = oldF - gj;
                            long long d = nf / gh - oldF / gh;
                            if (s2 + d < need_h) { fail = true; break; }
                            touched.push_back({nid, oldF});
                            scr_free[nid] = nf;
                            s2 += d;
                        }
                        unode[uoff[j] + u] = nid;
                        if (align) npend[nid].insert(e);
                        set_free(nid, wfree[nid] - gj);
                        placed++;
                    }
                    if (!fail) {
                        used += jobs[j].demand;
                        slotsT = s2;
                        it = queue.erase(it);
                        start_placed(j, t, true);
                        if (ufs) it = queue.upper_bound(lastkept);  // the start may have moved queue entries
                        rej_epoch++;
                        continue;
                    }
                    for (int k = (int)touched.size() - 1; k >= 0; k--) scr_free[touched[k].first] = touched[k].second;
                    for (int u = placed - 1; u >= 0; u--) {
                        int nid = unode[uoff[j] + u];
                        if (align) npend[nid].erase(npend[nid].find(e));
                        set_free(nid, wfree[nid] + gj);
                    }
                    if (!align && (rej_stamp[sig] != rej_epoch || jobs[j].ninst < rej_min[sig])) {
                        rej_stamp[sig] = rej_epoch; rej_min[sig] = jobs[j].ninst;
                    }
                    n_bf_reject++;
                }
                if (ok) {
                    it = queue.erase(it);
                    start_job(j, t, true);
                    if (ufs) it = queue.upper_bound(lastkept);  // the start may have moved queue entries
                    rej_epoch++;
                    if (iseasy && easy_node) {
                        // j ends by T, so its units are free again at T: pin freeT of its nodes to the value
                        // before j was placed (otherwise later candidates would read the reduced live free)
                        int gj = jobs[j].gpi;
                        for (int u = 0; u < jobs[j].ninst; u++) {
                            int nid = unode[uoff[j] + u];
                            if (!elig_h(nid) || scr_ver[nid] == cur_ver) continue;
                            int k = 0;
                            for (int u2 = 0; u2 < jobs[j].ninst; u2++) k += (unode[uoff[j] + u2] == nid);
                            scr_ver[nid] = cur_ver;
                            scr_free[nid] = wfree[nid] + k * gj;
                        }
                    }
                    continue;
                }
            }
            lastkept = *it;
            ++it;
        }
    };

    // ---------------- main loop
    // job index == arrival order (jobs sorted by submit, stable)
    int ai = 0;
    double tprev = t0;
    double idle_int = 0, qtime = 0, qlen_int = 0;
    double tend_all = t0;
    int ndone = 0;
    while (ndone < n) {
        double ta = ai < n ? jobs[ai].submit : INF;
        double tc = comp.empty() ? INF : comp.top().first;
        double tr = repq.empty() ? INF : repq.top().first;
        double tv = vs ? vnext() : INF;
        double t = min(min(ta, tc), min(tr, tv));
        if (t == INF) die("internal: deadlock (no events but jobs unfinished)");
        tnow = t;
        double dt = t - tprev;
        if (dt > 0) {
            size_t w = waiting.size();
            if (w > 0) { idle_int += (C - (double)used) * dt; qtime += dt; qlen_int += (double)w * dt; }
            tprev = t;
        }
        // completions
        while (!comp.empty() && comp.top().first <= t) {
            int i = comp.top().second;
            comp.pop();
            release_job(i, pend[i]);
            running.erase({pend[i], i});
            ndone++;
            run_version++;
            tend_all = max(tend_all, en[i]);
            if (live) {
                int u = jobs[i].user;
                Fam& F = fam[u];
                F.over.erase(i);
                F.done.push_back(log(jobs[i].dur / jobs[i].phat));
                if ((int)F.done.size() > o.live_k) F.done.pop_front();
                live_recompute(u);
            }
            if (ufs) {
                int u = jobs[i].fuser;
                UF& F = uf_get(u);
                uf_advance(F, t);
                F.run -= jobs[i].demand;
                // a user that stops running leaves the refresh set: settle its key now
                if (o.fs_run > 0 || F.run == 0 || o.fs_period <= 0) uf_rekey(u, t);
                uf_hot(u);
            }
        }
        // virtual completions (advance virtual machine to t)
        if (vs) {
            while (true) {
                vload();
                if (vheap.empty()) break;
                double tcv = vlast + vtop_rem / C;
                if (tcv > t) break;
                int i = vheap.top().idx;
                vheap.pop();
                vtop_valid = false;
                vlast = tcv;
                jobs[i].key = tcv;
                vdone[i] = 1;
                if (vwc) {
                    if (inq[i]) {  // move from the "not yet virtually finished" class to the finished class
                        f_del({1, qkey[i], jobs[i].submit, i});
                        queue.erase({1, qkey[i], jobs[i].submit, i});
                        qkey[i] = tcv;
                        queue.insert({0, tcv, jobs[i].submit, i});
                        f_ins({0, tcv, jobs[i].submit, i});
                    }
                } else {
                    queue.insert({0, tcv, jobs[i].submit, i});
                    f_ins({0, tcv, jobs[i].submit, i});
                    inq[i] = 1;
                }
            }
            vload();
            if (!vheap.empty()) {
                vtop_rem -= (t - vlast) * C;
                if (vtop_rem < 0) vtop_rem = 0;
            }
            vlast = t;
        }
        // re-prediction events
        while (!repq.empty() && repq.top().first <= t) {
            auto [te, i] = repq.top();
            repq.pop();
            if (en[i] <= t || st[i] < 0) continue;  // finished (or stale)
            if (te != pend[i]) continue;             // stale
            running.erase({pend[i], i});
            double oldp = pend[i];
            while (st[i] + phat_eff[i] <= t) phat_eff[i] *= 2;
            pend[i] = st[i] + phat_eff[i];
            if (align)
                for (int u = 0; u < jobs[i].ninst; u++) {
                    int nid = unode[uoff[i] + u];
                    npend[nid].erase(npend[nid].find(oldp));
                    npend[nid].insert(pend[i]);
                    reindex(nid);
                }
            running.insert({pend[i], i});
            repq.push({pend[i], i});
            run_version++;
            if (live) {
                int u = jobs[i].user;
                fam[u].over[i] = log((t - st[i]) / jobs[i].phat);
                live_recompute(u);
            }
        }
        // arrivals
        while (ai < n && jobs[ai].submit <= t) {
            int i = ai++;
            waiting.insert(i);
            if (vs) {
                // the current top's remaining is held in vtop_rem; push it back so the heap is consistent
                vload();
                if (!vheap.empty()) {
                    VK top = vheap.top();
                    vheap.pop();
                    top.rem = vtop_rem;
                    vheap.push(top);
                    vtop_valid = false;
                    int k = top.idx;
                    if (vwc && inq[k] && qkey[k] != vtop_rem) {  // refresh the running virtual job's key
                        f_del({1, qkey[k], jobs[k].submit, k});
                        queue.erase({1, qkey[k], jobs[k].submit, k});
                        qkey[k] = vtop_rem;
                        queue.insert({1, qkey[k], jobs[k].submit, k});
                        f_ins({1, qkey[k], jobs[k].submit, k});
                    }
                }
                double vw = (double)jobs[i].demand * jobs[i].phat;
                vheap.push({vw, jobs[i].submit, i});
                if (vwc) {  // work-conserving variant: in the real queue at once, by remaining virtual work
                    qkey[i] = vw;
                    inq[i] = 1;
                    queue.insert({1, vw, jobs[i].submit, i});
                    f_ins({1, vw, jobs[i].submit, i});
                }
            } else {
                if (live) {
                    Fam& F = fam[jobs[i].user];
                    double mult = exp(F.logm);
                    phat_eff[i] = jobs[i].phat * mult;
                    jobs[i].key = keyfn(i, mult);
                    F.q.insert(i);
                }
                if (ufs) {
                    int u = jobs[i].fuser;
                    UF& F = uf_get(u);
                    if (o.fs_period <= 0 || F.q.empty()) uf_rekey(u, t);  // else: the user key of its waiting siblings
                    jobs[i].key = uf_jkey(i, F.key);
                    F.q.insert(i);
                    uf_hot(u);
                }
                queue.insert({0, jobs[i].key, jobs[i].submit, i});
                f_ins({0, jobs[i].key, jobs[i].submit, i});
                inq[i] = 1;
            }
        }
        if (ufs && !uhot.empty() && (o.fs_period <= 0 || t >= fs_next)) {
            vector<int> hv(uhot.begin(), uhot.end());
            for (int u : hv) uf_rekey(u, t);
            if (o.fs_period > 0) fs_next = t + o.fs_period;
        }
        pass(t);
    }
    auto wall_sim_end = chrono::steady_clock::now();

    // ---------------- metrics
    double warm_t = t0 + o.warm * span;
    vector<double> jct, sd, waits;
    double sum_wait = 0, max_stretch = 0, ww_num = 0, ww_den = 0;
    // classes: w1/w2/w3 by original demand, d1/d2/d3 by original true duration
    const char* cname[6] = {"w1", "w2", "w3", "d1", "d2", "d3"};
    vector<double> cwait[6], csd[6];
    for (int i = 0; i < n; i++) {
        if (jobs[i].submit < warm_t) continue;
        double c = en[i] - jobs[i].submit;
        double w = st[i] - jobs[i].submit;
        jct.push_back(c);
        sum_wait += w;
        waits.push_back(w);
        double b = max(1.0, c / max(jobs[i].dur, 60.0));
        sd.push_back(b);
        max_stretch = max(max_stretch, c / jobs[i].dur);
        double wk = (double)jobs[i].demand_orig * jobs[i].dur_orig;
        ww_num += wk * w; ww_den += wk;
        long long dm = jobs[i].demand_orig;
        int wc = dm <= 100 ? 0 : (dm < 800 ? 1 : 2);
        double du = jobs[i].dur_orig;
        int dc = du < 600 ? 3 : (du < 14400 ? 4 : 5);
        cwait[wc].push_back(w); csd[wc].push_back(b);
        cwait[dc].push_back(w); csd[dc].push_back(b);
    }
    int nm = (int)jct.size();
    auto pct = [](vector<double> v, double q) -> double {  // numpy linear interpolation
        if (v.empty()) return NAN;
        sort(v.begin(), v.end());
        double pos = q * (v.size() - 1);
        size_t lo = (size_t)floor(pos), hi = min(lo + 1, v.size() - 1);
        return v[lo] + (v[hi] - v[lo]) * (pos - lo);
    };
    auto mean = [](const vector<double>& v) {
        double s = 0;
        for (double x : v) s += x;
        return v.empty() ? NAN : s / v.size();
    };
    double makespan = tend_all - t0;
    double totw = 0;
    for (auto& j : jobs) totw += (double)j.demand * j.dur;
    double util = makespan > 0 ? totw / (C * makespan) : NAN;
    double delta = qtime > 0 ? idle_int / (C * qtime) : 0;
    double qlen = makespan > 0 ? qlen_int / makespan : 0;
    auto wall_end = chrono::steady_clock::now();
    double wall = chrono::duration<double>(wall_end - wall0).count();
    double wall_sim = chrono::duration<double>(wall_sim_end - wall_read).count();

    // ---------------- outputs
    if (!o.perjob.empty()) {
        FILE* f = fopen(o.perjob.c_str(), "w");
        if (!f) die("cannot write " + o.perjob);
        fprintf(f, "jid,submit,start,end,dur_w,demand,key,seq\n");
        for (int i = 0; i < n; i++)
            fprintf(f, "%d,%.17g,%.17g,%.17g,%.17g,%lld,%.17g,%lld\n", jobs[i].jid, jobs[i].submit, st[i], en[i], jobs[i].dur,
                    jobs[i].demand, jobs[i].key, seqno[i]);
        fclose(f);
    }
    if (!o.placement.empty()) {
        FILE* f = fopen(o.placement.c_str(), "w");
        if (!f) die("cannot write " + o.placement);
        fprintf(f, "jid,nid,amount\n");
        for (int i = 0; i < n; i++)
            for (int u = 0; u < jobs[i].ninst; u++) fprintf(f, "%d,%d,%d\n", jobs[i].jid, unode[uoff[i] + u], jobs[i].gpi);
        fclose(f);
    }
    if (!o.shadow.empty()) {
        FILE* f = fopen(o.shadow.c_str(), "w");
        if (!f) die("cannot write " + o.shadow);
        fprintf(f, "jid,t_computed,shadow0\n");
        for (int i = 0; i < n; i++)
            if (shadow0[i] >= 0) fprintf(f, "%d,%.17g,%.17g\n", jobs[i].jid, shadow_t[i], shadow0[i]);
        fclose(f);
    }
    auto num = [](double x) -> string {
        if (isnan(x)) return "null";
        if (isinf(x)) return x > 0 ? "\"inf\"" : "\"-inf\"";
        char b[64];
        snprintf(b, sizeof b, "%.10g", x);
        return b;
    };
    auto str = [](const string& s) {
        string r = "\"";
        for (char c : s) {
            if (c == '"' || c == '\\') r += '\\';
            r += c;
        }
        return r + "\"";
    };
    string js = "{";
    auto kv = [&](const string& k, const string& v) {
        if (js.size() > 1) js += ",";
        js += str(k) + ":" + v;
    };
    kv("tag", str(o.tag));
    kv("jobs", str(o.jobs));
    kv("nodes", str(o.nodes));
    kv("world", str(o.world));
    kv("pred", str(o.pred));
    kv("noise", num(o.noise));
    kv("noise_mode", str(o.noise_mode));
    kv("seed", to_string(o.seed));
    kv("order", str(o.order));
    kv("metric", str(o.metric));
    kv("beta", num(o.beta));
    kv("queue", str(o.queue));
    kv("window", to_string(o.window));
    kv("place", str(o.place));
    kv("typepref", str(o.typepref));
    kv("repredict", str(o.repredict));
    kv("vsrpt", str(o.vsrpt));
    kv("easy", str(o.easy));
    kv("pscale", num(o.pscale));
    kv("live", str(o.live));
    kv("live_k", to_string(o.live_k));
    kv("live_cap", num(o.live_cap));
    kv("live_prior", num(o.live_prior));
    kv("live_floor", num(o.live_floor));
    kv("kclass", num(o.kclass));
    kv("fs_half", num(o.fs_half));
    kv("fs_run", num(o.fs_run));
    kv("fs_period", num(o.fs_period));
    kv("fs_w", num(o.fs_w));
    kv("n_fs_rekeys", to_string(n_fs_rekey));
    kv("n_live_updates", to_string(n_live_upd));
    kv("n_live_rekeys", to_string(n_live_rekey));
    kv("split", o.split >= 0 ? to_string(o.split) : "null");
    kv("load_arg", num(o.load));
    kv("rho_arg", o.rho > 0 ? num(o.rho) : "null");
    kv("load_factor", num(X));
    kv("rho_natural", num(rho_nat));
    kv("rho_applied", num(rho_applied));
    kv("warm_frac", num(o.warm));
    kv("capacity", to_string(Ctot));
    kv("n_nodes", to_string(NN));
    kv("n_rows", to_string(NR));
    kv("n_selected", to_string(nsel));
    kv("n_infeasible", to_string(n_infeasible));
    kv("n_badpred", to_string(n_badpred));
    kv("n_sim", to_string(n));
    kv("n", to_string(nm));
    kv("jct_mean", num(mean(jct)));
    kv("jct_p50", num(pct(jct, 0.5)));
    kv("jct_p95", num(pct(jct, 0.95)));
    kv("jct_p99", num(pct(jct, 0.99)));
    kv("wait_mean", num(nm ? sum_wait / nm : NAN));
    kv("wait_p50", num(pct(waits, 0.5)));
    kv("wait_p95", num(pct(waits, 0.95)));
    kv("wait_p99", num(pct(waits, 0.99)));
    kv("wait_max", num(waits.empty() ? NAN : *max_element(waits.begin(), waits.end())));
    kv("wwait_mean", num(ww_den > 0 ? ww_num / ww_den : NAN));
    for (int c = 0; c < 6; c++) {
        string p = cname[c];
        kv(p + "_n", to_string(cwait[c].size()));
        kv(p + "_wait_mean", num(mean(cwait[c])));
        kv(p + "_wait_p99", num(pct(cwait[c], 0.99)));
        kv(p + "_bsld_mean", num(mean(csd[c])));
    }
    kv("bsld_mean", num(mean(sd)));
    kv("bsld_p99", num(pct(sd, 0.99)));
    kv("max_stretch", num(max_stretch));
    kv("makespan", num(makespan));
    kv("util", num(util));
    kv("delta", num(delta));
    kv("qlen_mean", num(qlen));
    kv("n_out_of_order", to_string(n_bypass));
    kv("n_out_of_order_fifo", to_string(n_ooo_fifo));
    kv("n_passes", to_string(n_passes));
    kv("n_backfill_rejected_node", to_string(n_bf_reject));
    kv("wall_s", num(wall));
    kv("wall_sim_s", num(wall_sim));
    js += "}";
    printf("%s\n", js.c_str());
    return 0;
}
