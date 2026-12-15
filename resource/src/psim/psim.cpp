// psim: pooled GPU world with round-based preemption at a resume cost (world "L2p").  See README.md.
// Same input handling, load scaling, noise and metrics as src/sim2/clustersim --world pooled.
#include <bits/stdc++.h>
using namespace std;
typedef double D;
typedef long long LL;
static const D INF = numeric_limits<D>::infinity();

[[noreturn]] static void die(const string& m) { fprintf(stderr, "psim: %s\n", m.c_str()); exit(2); }

// ---------------------------------------------------------------- CSV (numeric columns, by header name)
static string slurp(const string& f) {
    FILE* fp = fopen(f.c_str(), "rb"); if (!fp) die("cannot open " + f);
    string s; char buf[1 << 16]; size_t k;
    while ((k = fread(buf, 1, sizeof buf, fp)) > 0) s.append(buf, k);
    fclose(fp); return s;
}
static string trim(string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == ' ' || s.back() == '"')) s.pop_back();
    size_t a = 0; while (a < s.size() && (s[a] == ' ' || s[a] == '"' || s[a] == '\xEF' || s[a] == '\xBB' || s[a] == '\xBF')) a++;
    return s.substr(a);
}
static void read_csv(const string& file, const vector<string>& want, vector<vector<D>>& out, vector<bool>& found, size_t& nrows) {
    string s = slurp(file);
    size_t p = 0, N = s.size();
    size_t e = s.find('\n'); if (e == string::npos) e = N;
    vector<string> hdr; { size_t a = 0; string line = s.substr(0, e);
        while (true) { size_t c = line.find(',', a); hdr.push_back(trim(line.substr(a, c == string::npos ? string::npos : c - a))); if (c == string::npos) break; a = c + 1; } }
    vector<int> pos(hdr.size(), -1); out.assign(want.size(), {}); found.assign(want.size(), false);
    for (size_t w = 0; w < want.size(); w++) for (size_t h = 0; h < hdr.size(); h++) if (hdr[h] == want[w]) { pos[h] = (int)w; found[w] = true; break; }
    p = e + 1; nrows = 0;
    while (p < N) {
        size_t le = s.find('\n', p); if (le == string::npos) le = N;
        if (le > p && !(le == p + 1 && s[p] == '\r')) {
            size_t a = p; int h = 0;
            vector<D> tmp(want.size(), NAN);
            while (a <= le) {
                size_t c = a; while (c < le && s[c] != ',') c++;
                if (h < (int)pos.size() && pos[h] >= 0) { char* endp; tmp[pos[h]] = strtod(s.c_str() + a, &endp); if (endp == s.c_str() + a) tmp[pos[h]] = NAN; }
                h++; a = c + 1;
            }
            for (size_t w = 0; w < want.size(); w++) out[w].push_back(tmp[w]);
            nrows++;
        }
        p = le + 1;
    }
}

static string jn(D x) { if (std::isnan(x)) return "null"; if (std::isinf(x)) return x > 0 ? "1e999" : "-1e999"; char b[64]; snprintf(b, sizeof b, "%.10g", x); return b; }
static string js(const string& s) { string r = "\""; for (char c : s) { if (c == '"' || c == '\\') r += '\\'; r += c; } return r + "\""; }

struct SplitMix {
    uint64_t s;
    explicit SplitMix(uint64_t x) : s(x) {}
    uint64_t next() { uint64_t z = (s += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
    D unif() { return ((next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
    D normal() { D u1 = unif(), u2 = unif(); return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2); }
};

// ---------------------------------------------------------------- options
struct Opt {
    string jobs, nodes, pred = "oracle", noise_mode = "sym", order = "fifo", metric = "dur", queue = "greedy", perjob, tag, repredict = "floor", within = "pred";
    D noise = 0, pscale = 1, load = 1, rho = -1, warm = 0.1, delta = 0, quantum = 600, lambda = 0.5, level0 = 600, levelbase = 2, beta = 0.5, discount = 1, maxlevel = 1e18;
    long long seed = 0, window = 256; int split = -1, preempt = 1;
};
enum Order { FIFO, SIZE, SPRPT, SRPT, LAS, RR, PRR, PLAS, MLP, SPRPTD, MINR, LASB, PMLF, PMLP };
static const D KEY_H = 4294967296.0;   // horizon (seconds) used to pack a time into the fractional part of a level key

struct Job {
    int jid; D submit, dur, phat; LL dem;
    D psize;            // static predicted size in the size metric
    D rem, att;         // remaining and attained run time (seconds) at the start of the current segment / when stopped
    D seg = 0, ovh = 0; // current segment: start time and resume overhead
    D wkey = 0;         // key while waiting
    D rrkey = 0;        // round robin: time the job last stopped (its submit time before the first start)
    D lstart = 0;       // time of the last (re)start
    D first = -1, end = -1;
    int npre = 0, stamp = 0;
    D qlev = 0, qenter = 0;   // pmlf: index of the queue the job is in, and the time it joined that queue
    bool running = false, started = false, s1 = false;
};
typedef tuple<D, D, int> K3;   // (key, submit, index)

int main(int argc, char** argv) {
    auto T0 = chrono::steady_clock::now();
    Opt o;
    for (int i = 1; i < argc; i++) {
        string k = argv[i]; auto nx = [&]() -> string { if (i + 1 >= argc) die("missing value for " + k); return argv[++i]; };
        if (k == "--jobs") o.jobs = nx(); else if (k == "--nodes") o.nodes = nx(); else if (k == "--pred") o.pred = nx();
        else if (k == "--noise") o.noise = atof(nx().c_str()); else if (k == "--noise_mode") o.noise_mode = nx();
        else if (k == "--seed") o.seed = atoll(nx().c_str()); else if (k == "--pscale") o.pscale = atof(nx().c_str());
        else if (k == "--order") o.order = nx(); else if (k == "--metric") o.metric = nx(); else if (k == "--queue") o.queue = nx();
        else if (k == "--preempt") o.preempt = atoi(nx().c_str()); else if (k == "--delta") o.delta = atof(nx().c_str());
        else if (k == "--quantum") o.quantum = atof(nx().c_str()); else if (k == "--lambda") o.lambda = atof(nx().c_str());
        else if (k == "--split") o.split = atoi(nx().c_str()); else if (k == "--load") o.load = atof(nx().c_str());
        else if (k == "--rho") o.rho = atof(nx().c_str()); else if (k == "--warm_frac") o.warm = atof(nx().c_str());
        else if (k == "--perjob") o.perjob = nx(); else if (k == "--tag") o.tag = nx();
        else if (k == "--window") o.window = atoll(nx().c_str());
        else if (k == "--level0") o.level0 = atof(nx().c_str()); else if (k == "--levelbase") o.levelbase = atof(nx().c_str());
        else if (k == "--beta") o.beta = atof(nx().c_str()); else if (k == "--repredict") o.repredict = nx();
        else if (k == "--within") o.within = nx(); else if (k == "--discount") o.discount = atof(nx().c_str());
        else if (k == "--maxlevel") o.maxlevel = atof(nx().c_str());
        else die("unknown option " + k);
    }
    if (o.jobs.empty() || o.nodes.empty()) die("need --jobs and --nodes");
    static const map<string, Order> OM = {{"fifo", FIFO}, {"size", SIZE}, {"sprpt", SPRPT}, {"srpt", SRPT}, {"las", LAS}, {"rr", RR}, {"prr", PRR},
                                           {"plas", PLAS}, {"mlp", MLP}, {"sprptd", SPRPTD}, {"minr", MINR}, {"lasb", LASB}, {"pmlf", PMLF}, {"pmlp", PMLP}};
    if (!OM.count(o.order)) die("unknown --order " + o.order);
    const Order ord = OM.at(o.order);
    if (o.metric != "dur" && o.metric != "work") die("--metric must be dur or work");
    if (o.queue != "greedy" && o.queue != "strict") die("--queue must be greedy or strict");
    if (o.noise_mode != "sym" && o.noise_mode != "under" && o.noise_mode != "over") die("bad --noise_mode");
    if (o.preempt && !(o.quantum > 0)) die("--quantum must be > 0 with --preempt 1");
    if (o.delta < 0 || o.lambda < 0 || o.lambda > 1) die("bad --delta or --lambda");
    if (o.window < 0) die("--window must be >= 0");
    if (!(o.level0 > 0) || !(o.levelbase > 1)) die("--level0 must be > 0 and --levelbase > 1");
    if (o.within != "pred" && o.within != "fifo" && o.within != "start" && o.within != "size" && o.within != "dbl") die("--within must be pred, fifo, start, size or dbl");
    if (!(o.discount >= 1)) die("--discount must be at least 1");
    if (!(o.maxlevel >= 0)) die("--maxlevel must be at least 0");
    if (o.beta < 0 || o.beta > 1 || (o.repredict != "floor" && o.repredict != "double")) die("--beta must be in [0,1] and --repredict floor or double");
    if (o.preempt && o.delta >= o.quantum) die("--delta must be smaller than --quantum (a resumed job would make no progress within a round)");
    if (!o.preempt && ord != FIFO && ord != SIZE) die("this order needs --preempt 1");
    const bool work = o.metric == "work", strict = o.queue == "strict";
    const bool two_pass = ord == PRR || ord == PLAS;   // a share of the GPUs by predicted size, the rest by RR (PRR) or LAS (PLAS)

    // ---------------- nodes (capacity; types only for the feasibility rule shared with clustersim)
    vector<vector<D>> nc; vector<bool> nf; size_t nn;
    read_csv(o.nodes, {"nid", "type", "cap", "tier"}, nc, nf, nn);
    if (!nf[2]) die("nodes.csv has no cap column");
    if (nn == 0) die("no nodes");
    vector<LL> ncap(nn); vector<int> ntype(nn, 0); LL Ctot = 0;
    for (size_t i = 0; i < nn; i++) { ncap[i] = llround(nc[2][i]); if (ncap[i] <= 0) die("cap must be > 0"); Ctot += ncap[i]; if (nf[1]) ntype[i] = (int)nc[1][i]; }
    const D C = (D)Ctot;

    // ---------------- jobs
    const bool oracle = o.pred == "oracle";
    vector<string> want = {"jid", "submit", "dur", "ninst", "gpi", "treq"};
    if (!oracle) want.push_back(o.pred);
    const int pcol = oracle ? 2 : 6;
    if (o.split >= 0) want.push_back("split");
    const int scol = (int)want.size() - 1;
    vector<vector<D>> jc; vector<bool> jf; size_t NR;
    read_csv(o.jobs, want, jc, jf, NR);
    for (size_t w = 0; w < want.size(); w++) if (!jf[w]) die("jobs.csv lacks column " + want[w]);
    vector<int> sel; sel.reserve(NR);
    for (size_t r = 0; r < NR; r++) { if (o.split >= 0 && (int)llround(jc[scol][r]) != o.split) continue; sel.push_back((int)r); }
    stable_sort(sel.begin(), sel.end(), [&](int a, int b) { return jc[1][a] < jc[1][b]; });
    int nsel = (int)sel.size();
    vector<D> zs(nsel, 0.0);
    if (o.noise > 0) { SplitMix rng((uint64_t)o.seed * 0x2545F4914F6CDD1DULL + 12345); for (int i = 0; i < nsel; i++) zs[i] = rng.normal(); }
    map<pair<int, int>, LL> feas_cache;
    auto feas_slots = [&](int g, int treq) -> LL { LL s = 0; for (size_t i = 0; i < nn; i++) { if (treq >= 0 && ntype[i] != treq) continue; s += ncap[i] / g; } return s; };
    vector<Job> J; J.reserve(nsel);
    int n_infeasible = 0, n_badpred = 0; D sumwork = 0, firstsub = INF, lastsub = -INF;
    for (int i = 0; i < nsel; i++) {
        int r = sel[i]; D dur = jc[2][r]; int ninst = (int)llround(jc[3][r]), gpi = (int)llround(jc[4][r]), treq = (int)llround(jc[5][r]); D ph = jc[pcol][r];
        if (!(dur > 0) || ninst < 1 || gpi < 1) { n_infeasible++; continue; }
        auto fk = make_pair(gpi, treq); auto it = feas_cache.find(fk);
        LL slots = it == feas_cache.end() ? (feas_cache[fk] = feas_slots(gpi, treq)) : it->second;
        if (slots < ninst) { n_infeasible++; continue; }
        if (!(ph > 0) || !isfinite(ph)) { n_badpred++; ph = 1e-6; }
        if (o.noise > 0) { D z = zs[i]; if (o.noise_mode == "under") z = -fabs(z); else if (o.noise_mode == "over") z = fabs(z); ph *= exp(o.noise * z); }
        ph *= o.pscale;
        Job j; j.jid = (int)llround(jc[0][r]); j.submit = jc[1][r]; j.dur = dur; j.phat = ph; j.dem = (LL)ninst * gpi;
        j.rem = dur; j.att = 0;
        sumwork += (D)j.dem * dur; firstsub = min(firstsub, j.submit); lastsub = max(lastsub, j.submit);
        J.push_back(j);
    }
    const int n = (int)J.size();
    if (n == 0) die("no jobs selected");
    D span_nat = lastsub - firstsub, rho_nat = span_nat > 0 ? sumwork / (C * span_nat) : INF, X = o.load;
    if (o.rho > 0) { if (!(span_nat > 0)) die("--rho needs a positive arrival span"); X = o.rho / rho_nat; }
    const D t0 = firstsub;
    for (auto& j : J) { j.submit = t0 + (j.submit - t0) / X; j.rrkey = j.submit; j.psize = j.phat * (work ? (D)j.dem : 1.0); }
    const D span = (lastsub - t0) / X;

    // ---------------- state
    const D mult_unit = 1.0; (void)mult_unit;
    auto mult = [&](const Job& j) { return work ? (D)j.dem : 1.0; };
    auto prog = [&](const Job& j, D t) { return max(0.0, t - j.seg - j.ovh); };          // run time gained in the current segment
    // level of an amount x in the size metric: 0 below level0, then one level per factor levelbase
    auto level_of = [&](D x) -> D { return x < o.level0 ? 0.0 : min(o.maxlevel, 1.0 + floor(log(x / o.level0) / log(o.levelbase))); };   // at most maxlevel + 1 levels
    // pmlf: the queue of a job is the level of max(predicted size, service received).  A job joins the end of queue k
    // at the instant its received service reaches the lower bound of level k; `att` is the service received now,
    // j.att the service received when the current segment began.
    auto pmlf_queue = [&](const Job& j, D att, D& qenter) -> D {
        D k = level_of(max(j.phat / o.discount, att) * mult(j)); qenter = j.qenter;
        if (k > j.qlev) { D th = o.level0 * pow(o.levelbase, k - 1.0); qenter = j.seg + j.ovh + max(0.0, th / mult(j) - j.att); }
        return k;
    };
    if (ord == PMLF) for (auto& j : J) { j.qlev = level_of(j.phat / o.discount * mult(j)); j.qenter = j.submit; }
    // rank of a job from the run time it has received (att) and its true remaining run time (rem); smaller first
    auto dyn_key = [&](const Job& j, D att, D rem) -> D {
        switch (ord) {
            case FIFO: return j.submit;
            case SIZE: return j.psize;
            case SPRPT: return max(0.0, j.phat - att) * mult(j);
            case SRPT: return rem * mult(j);
            case LAS: case PLAS: return att * mult(j);
            case SPRPTD: case MINR: {                    // a job that outlives its prediction gets the prediction doubled
                D pr = j.phat; while (pr <= att) pr *= 2;
                return (ord == MINR ? min(att, pr - att) : pr - att) * mult(j);
            }
            case LASB: {                                 // (1 - beta) x service received + beta x predicted size; beta = 0 is LAS
                D pr = j.phat;                           // a job that outlives its prediction: predicted size = service received (floor) or doubled
                if (o.repredict == "double") { while (pr <= att) pr *= 2; } else pr = max(pr, att);
                return ((1.0 - o.beta) * att + o.beta * pr) * mult(j);
            }
            case MLP: {                                  // levels of received service (LAS between levels), predicted remaining size within a level
                D lev = level_of(att * mult(j));
                if (o.within == "start")                 // no prediction: jobs that have started first, by first start; then the others by submit time
                    return lev + (j.started ? 0.5 * (j.first - t0) / KEY_H : 0.5 + 0.5 * (j.submit - t0) / KEY_H);
                D within = o.within == "fifo" ? j.submit - t0 : max(0.0, j.phat - att) * mult(j);   // fifo: no prediction is used
                if (o.within == "size") within = j.phat * mult(j);                                  // predicted size, whatever the job has received
                if (o.within == "dbl") { D pr = j.phat; while (pr <= att) pr *= 2; within = (pr - att) * mult(j); }   // remaining after doubling an outlived prediction
                return lev + within / (1.0 + within);
            }
            case PMLF: { D qe; D k = pmlf_queue(j, att, qe); return k + 0.5 * (qe - t0) / KEY_H; }   // lowest queue first, first in first out within a queue
            case PMLP: {                                 // level of max(predicted size / discount, service received); predicted remaining size inside a level
                D lev = level_of(max(j.phat / o.discount, att) * mult(j)), within = max(0.0, j.phat - att) * mult(j);
                return lev + within / (1.0 + within);
            }
            default: return j.rrkey;                     // RR, PRR (second pass)
        }
    };
    auto wkey_of = [&](const Job& j) -> D { return dyn_key(j, j.att, j.rem); };   // key of a job that is not running
    set<K3> W, W1;                       // waiting jobs by key; PRR: also by predicted size (first pass)
    map<LL, set<K3>> Wc, W1c;            // the same, per demand value
    vector<int> R;                       // running jobs
    vector<int> rpos(n, -1);
    typedef tuple<D, int, int> CE;       // (finish time, job, stamp)
    priority_queue<CE, vector<CE>, greater<CE>> comp;
    LL used = 0, used1 = 0;              // capacity in use; PRR: capacity held by first-pass jobs
    const D budget1 = o.lambda * C;
    long long n_pre = 0, n_ticks = 0, n_resume = 0; D ovh_gpu = 0;

    auto w_insert = [&](int i) {
        Job& j = J[i]; j.wkey = wkey_of(j);
        K3 k(j.wkey, j.submit, i); W.insert(k); Wc[j.dem].insert(k);
        if (two_pass) { K3 k1(j.psize, j.submit, i); W1.insert(k1); W1c[j.dem].insert(k1); }
    };
    auto w_erase = [&](int i) {
        Job& j = J[i]; K3 k(j.wkey, j.submit, i); W.erase(k);
        auto it = Wc.find(j.dem); it->second.erase(k); if (it->second.empty()) Wc.erase(it);
        if (two_pass) { K3 k1(j.psize, j.submit, i); W1.erase(k1); auto i1 = W1c.find(j.dem); i1->second.erase(k1); if (i1->second.empty()) W1c.erase(i1); }
    };
    auto start = [&](int i, D t, bool first_pass) {
        Job& j = J[i]; w_erase(i);
        j.seg = t; j.ovh = j.started ? o.delta : 0.0; if (j.started) { n_resume++; ovh_gpu += o.delta * (D)j.dem; }
        if (!j.started) j.first = t;
        j.started = true; j.running = true; j.lstart = t; j.s1 = first_pass; j.stamp++;
        comp.push(CE(t + j.ovh + j.rem, i, j.stamp));
        used += j.dem; if (first_pass) used1 += j.dem;
        rpos[i] = (int)R.size(); R.push_back(i);
    };
    auto r_remove = [&](int i) { int p = rpos[i]; int last = R.back(); R[p] = last; rpos[last] = p; R.pop_back(); rpos[i] = -1; };
    auto stop = [&](int i, D t) {                                                           // preempt a running job at time t
        Job& j = J[i]; D g = prog(j, t);
        if (t < j.seg + j.ovh) ovh_gpu -= (j.seg + j.ovh - t) * (D)j.dem;                  // unpaid part of the resume overhead
        if (ord == PMLF) { D qe; D k = pmlf_queue(j, j.att + g, qe); j.qlev = k; j.qenter = qe; }
        j.rem -= g; j.att += g; j.running = false; j.stamp++; j.npre++; n_pre++; j.rrkey = t;
        used -= j.dem; if (j.s1) used1 -= j.dem; j.s1 = false;
        r_remove(i); w_insert(i);
    };
    // first waiting job, in key order, whose demand is at most `room` (greedy) / the head if it fits (strict)
    auto pick = [&](set<K3>& all, map<LL, set<K3>>& cls, D room) -> int {
        if (all.empty()) return -1;
        if (strict) { int i = get<2>(*all.begin()); return (D)J[i].dem <= room ? i : -1; }
        const K3* best = nullptr;
        for (auto it = cls.begin(); it != cls.end() && (D)it->first <= room; ++it) { const K3& h = *it->second.begin(); if (!best || h < *best) best = &h; }
        return best ? get<2>(*best) : -1;
    };
    // between rounds: free capacity goes to waiting jobs in key order; nothing is stopped.
    // Jobs start from the head while they fit; after the first job that does not fit, at most `window`
    // further waiting jobs are examined (the scan bound of clustersim).
    const bool unbounded = o.window >= 1000000000LL;
    auto scan_fill = [&](set<K3>& all, D t, bool first_pass) {
        bool blk = false; long long sc = 0;
        auto it = all.begin();
        while (it != all.end()) {
            if (blk) { if (sc >= o.window) break; sc++; }
            D room = first_pass ? min(C - (D)used, budget1 - (D)used1) : C - (D)used;
            if (room < (D)Wc.begin()->first) break;                                  // no waiting job can fit
            int i = get<2>(*it);
            if ((D)J[i].dem <= room) { auto nx = next(it); start(i, t, first_pass); it = nx; }
            else { if (strict) break; blk = true; ++it; }
        }
    };
    auto fill = [&](D t) {
        if (unbounded) {
            if (two_pass) {
                while (true) { D room = min(C - (D)used, budget1 - (D)used1); int i = pick(W1, W1c, room); if (i < 0) break; start(i, t, true); }
            }
            while (true) { int i = pick(W, Wc, C - (D)used); if (i < 0) break; start(i, t, false); }
        } else {
            if (two_pass) scan_fill(W1, t, true);
            scan_fill(W, t, false);
        }
    };
    // a round: rank every job, running or waiting, and give the capacity in rank order
    struct Cand { int cls; D key, submit; int i; bool operator<(const Cand& b) const { return tie(cls, key, submit, i) < tie(b.cls, b.key, b.submit, b.i); } };
    vector<char> keep(n, 0);
    auto round_ = [&](D t) {
        n_ticks++;
        vector<int> sel1, sel2;                                 // waiting jobs to start (first pass, second pass)
        for (int i : R) keep[i] = 0;
        D free = C; LL minw = Wc.empty() ? (LL)4e18 : Wc.begin()->first;
        vector<char> took1;                                     // PRR: jobs taken by the first pass
        if (two_pass) {
            took1.assign(n, 0);
            vector<Cand> rc; rc.reserve(R.size());
            for (int i : R) rc.push_back({1, J[i].psize, J[i].submit, i});
            sort(rc.begin(), rc.end());
            D b = budget1; size_t a = 0; auto it = W1.begin(); bool stopped = false, blk = false; long long sc = 0;
            while (!stopped && (a < rc.size() || it != W1.end())) {
                bool takeR = it == W1.end() || (a < rc.size() && K3(rc[a].key, rc[a].submit, rc[a].i) < *it);
                int i = takeR ? rc[a].i : get<2>(*it);
                if (takeR) a++; else ++it;
                if (!takeR && blk) { if (sc >= o.window) { it = W1.end(); continue; } sc++; }      // scan bound on waiting jobs
                if ((D)J[i].dem <= b && (D)J[i].dem <= free) { b -= (D)J[i].dem; free -= (D)J[i].dem; took1[i] = 1; if (J[i].running) keep[i] = 1; else sel1.push_back(i); }
                else if (strict) stopped = true;
                else blk = true;
            }
        }
        {
            vector<Cand> rc; rc.reserve(R.size());
            for (int i : R) {
                if (two_pass && took1[i]) continue;
                const Job& j = J[i]; D g = prog(j, t); Cand c{1, 0, j.submit, i};
                if (ord == RR || ord == PRR) { c.cls = 2; c.key = -j.lstart; }   // RR: running jobs after all waiting ones, latest start first
                else c.key = dyn_key(j, j.att + g, j.rem - g);
                rc.push_back(c);
            }
            sort(rc.begin(), rc.end());
            size_t a = 0; auto it = W.begin(); bool stopped = false, blk = false; long long sc = 0;
            while (!stopped && (a < rc.size() || it != W.end())) {
                if (a >= rc.size() && free < (D)minw) break;                    // no waiting job can fit any more
                bool takeR;
                if (it == W.end()) takeR = true; else if (a >= rc.size()) takeR = false;
                else takeR = rc[a] < Cand{1, get<0>(*it), get<1>(*it), get<2>(*it)};
                int i = takeR ? rc[a].i : get<2>(*it);
                if (takeR) a++; else ++it;
                if (two_pass && took1[i]) continue;
                if (!takeR && blk) { if (sc >= o.window) { it = W.end(); continue; } sc++; }       // scan bound on waiting jobs
                if ((D)J[i].dem <= free) { free -= (D)J[i].dem; if (J[i].running) keep[i] = 1; else sel2.push_back(i); }
                else if (strict) stopped = true;
                else blk = true;
            }
        }
        vector<int> out; for (int i : R) if (!keep[i]) out.push_back(i);
        for (int i : out) stop(i, t);
        if (two_pass) { used1 = 0; for (int i : R) { J[i].s1 = took1[i]; if (took1[i]) used1 += J[i].dem; } }
        for (int i : sel1) start(i, t, true);
        for (int i : sel2) start(i, t, false);
    };

    // ---------------- main loop
    int ai = 0, ndone = 0; D tlast = t0, tend_all = t0;
    while (ndone < n) {
        D ta = ai < n ? J[ai].submit : INF;
        while (!comp.empty() && get<2>(comp.top()) != J[get<1>(comp.top())].stamp) comp.pop();
        D tc = comp.empty() ? INF : get<0>(comp.top());
        D tq = INF;
        if (o.preempt && !W.empty()) { D k = floor((tlast - t0) / o.quantum) + 1; tq = t0 + k * o.quantum; while (tq <= tlast) { k += 1; tq = t0 + k * o.quantum; } }
        D t = min(ta, min(tc, tq));
        if (t == INF) die("internal: no event but jobs unfinished");
        while (!comp.empty()) {                                                             // completions
            CE e = comp.top(); int i = get<1>(e);
            if (get<2>(e) != J[i].stamp) { comp.pop(); continue; }
            if (get<0>(e) > t) break;
            comp.pop(); Job& j = J[i]; j.end = get<0>(e); j.att += j.rem; j.rem = 0; j.running = false; j.stamp++;
            used -= j.dem; if (j.s1) used1 -= j.dem; j.s1 = false; r_remove(i); ndone++; tend_all = max(tend_all, j.end);
        }
        while (ai < n && J[ai].submit <= t) { w_insert(ai); ai++; }                        // arrivals
        if (t == tq) round_(t); else fill(t);
        tlast = t;
    }

    if ((ord == PMLF || (ord == MLP && o.within == "start")) && tend_all - t0 >= KEY_H) die("run longer than the horizon of the level keys");

    // ---------------- metrics (same definitions as clustersim; wait = completion time - submit - run time)
    D warm_t = t0 + o.warm * span; vector<D> jct, waits, sd; D sw = 0, sj = 0, totw = 0; vector<D> cw[3]; long long pre_m = 0;
    for (int i = 0; i < n; i++) {
        totw += (D)J[i].dem * J[i].dur;
        if (J[i].submit < warm_t) continue;
        D c = J[i].end - J[i].submit, w = c - J[i].dur; if (w < 0 && w > -1e-6) w = 0;
        jct.push_back(c); waits.push_back(w); sj += c; sw += w; sd.push_back(max(1.0, c / max(J[i].dur, 60.0))); pre_m += J[i].npre;
        cw[J[i].dur < 600 ? 0 : (J[i].dur < 14400 ? 1 : 2)].push_back(w);
    }
    int m = (int)jct.size();
    auto pct = [](vector<D> v, D q) -> D { if (v.empty()) return NAN; sort(v.begin(), v.end()); D pos = q * (v.size() - 1); size_t lo = (size_t)floor(pos), hi = min(lo + 1, v.size() - 1); return v[lo] + (v[hi] - v[lo]) * (pos - lo); };
    auto mean = [](const vector<D>& v) { D s = 0; for (D x : v) s += x; return v.empty() ? NAN : s / v.size(); };
    D makespan = tend_all - t0;
    if (!o.perjob.empty()) {
        FILE* f = fopen(o.perjob.c_str(), "w"); if (!f) die("cannot write perjob");
        fprintf(f, "jid,submit,first,end,dur,dem,npre\n");
        for (int i = 0; i < n; i++) fprintf(f, "%d,%.17g,%.17g,%.17g,%.17g,%lld,%d\n", J[i].jid, J[i].submit, J[i].first, J[i].end, J[i].dur, J[i].dem, J[i].npre);
        fclose(f);
    }
    D wall = chrono::duration<D>(chrono::steady_clock::now() - T0).count();
    string s = "{\"world\":\"pooledp\",\"order\":" + js(o.order) + ",\"metric\":" + js(o.metric) + ",\"queue\":" + js(o.queue) + ",\"preempt\":" + to_string(o.preempt) + ",\"window\":" + to_string(o.window) +
        ",\"delta\":" + jn(o.delta) + ",\"quantum\":" + jn(o.quantum) + ",\"lambda\":" + jn(o.lambda) + ",\"within\":" + js(o.within) + ",\"discount\":" + jn(o.discount) + ",\"maxlevel\":" + (o.maxlevel >= 1e17 ? string("null") : jn(o.maxlevel)) + ",\"beta\":" + jn(o.beta) + ",\"repredict\":" + js(o.repredict) + ",\"level0\":" + jn(o.level0) + ",\"levelbase\":" + jn(o.levelbase) + ",\"pred\":" + js(o.pred) + ",\"noise\":" + jn(o.noise) +
        ",\"noise_mode\":" + js(o.noise_mode) + ",\"seed\":" + to_string(o.seed) + ",\"pscale\":" + jn(o.pscale) + ",\"split\":" + to_string(o.split) +
        ",\"rho_arg\":" + (o.rho > 0 ? jn(o.rho) : "null") + ",\"load_factor\":" + jn(X) + ",\"rho_natural\":" + jn(rho_nat) + ",\"rho_applied\":" + jn(rho_nat * X) +
        ",\"warm_frac\":" + jn(o.warm) + ",\"tag\":" + js(o.tag) + ",\"capacity\":" + to_string(Ctot) + ",\"n_selected\":" + to_string(nsel) + ",\"n_infeasible\":" + to_string(n_infeasible) +
        ",\"n_badpred\":" + to_string(n_badpred) + ",\"n_sim\":" + to_string(n) + ",\"n\":" + to_string(m) +
        ",\"jct_mean\":" + jn(m ? sj / m : NAN) + ",\"jct_p50\":" + jn(pct(jct, .5)) + ",\"jct_p95\":" + jn(pct(jct, .95)) + ",\"jct_p99\":" + jn(pct(jct, .99)) +
        ",\"wait_mean\":" + jn(m ? sw / m : NAN) + ",\"wait_p50\":" + jn(pct(waits, .5)) + ",\"wait_p95\":" + jn(pct(waits, .95)) + ",\"wait_p99\":" + jn(pct(waits, .99)) +
        ",\"wait_max\":" + jn(waits.empty() ? NAN : *max_element(waits.begin(), waits.end())) +
        ",\"d1_n\":" + to_string(cw[0].size()) + ",\"d1_wait_mean\":" + jn(mean(cw[0])) + ",\"d2_n\":" + to_string(cw[1].size()) + ",\"d2_wait_mean\":" + jn(mean(cw[1])) +
        ",\"d3_n\":" + to_string(cw[2].size()) + ",\"d3_wait_mean\":" + jn(mean(cw[2])) +
        ",\"bsld_mean\":" + jn(mean(sd)) + ",\"bsld_p99\":" + jn(pct(sd, .99)) + ",\"makespan\":" + jn(makespan) + ",\"util\":" + jn(makespan > 0 ? totw / (C * makespan) : NAN) +
        ",\"n_preempt\":" + to_string(n_pre) + ",\"n_resume\":" + to_string(n_resume) + ",\"preempt_per_job\":" + jn(m ? (D)pre_m / m : NAN) +
        ",\"overhead_share\":" + jn(totw > 0 ? ovh_gpu / totw : NAN) + ",\"n_rounds\":" + to_string(n_ticks) + ",\"wall_s\":" + jn(wall) + "}";
    puts(s.c_str());
    return 0;
}
