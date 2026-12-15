// fluid1: L0 world simulator, one preemptive machine of speed C = sum(cap).  See README.md.
#include <bits/stdc++.h>
using namespace std;
typedef double D;
static const D INF = numeric_limits<D>::infinity();
// a completion within EPS (relative) of an arrival counts as happening first: avoids a job that is 1e-16 from done being preempted by rounding
static inline D slack(D t) { return 1e-12 * (1 + fabs(t)); }

struct Args {
    string jobs, nodes, policy, pred = "oracle", noise_mode = "sym", perjob, tag;
    D lambda = 0.5, noise = 0, load = -1, rho = -1, warm = 0.1;
    long long seed = 0; D pscale = 1; bool has_split = false; D split = 1; bool has_noise = false;
};

[[noreturn]] static void die(const string& m) { fprintf(stderr, "fluid1: %s\n", m.c_str()); exit(2); }

// ---- CSV ----
struct Csv { vector<string> hdr; vector<vector<D>> col; vector<int> ci; size_t nrows = 0; };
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
// read only the wanted columns (by name); missing wanted columns -> reported via found flag
static void read_csv(const string& file, const vector<string>& want, vector<vector<D>>& out, vector<bool>& found, size_t& nrows) {
    string s = slurp(file);
    size_t p = 0, N = s.size();
    // header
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

// ---- metrics helpers ----
static D pct(vector<D>& v, D q) {  // sorted ascending; linear interpolation (numpy default)
    if (v.empty()) return NAN; D x = q * (v.size() - 1); size_t lo = (size_t)floor(x); size_t hi = min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (x - lo);
}
static string jn(D x) { if (std::isnan(x)) return "null"; if (std::isinf(x)) return x > 0 ? "1e999" : "-1e999"; char b[64]; snprintf(b, sizeof b, "%.12g", x); return b; }
static string js(const string& s) { string r = "\""; for (char c : s) { if (c == '"' || c == '\\') r += '\\'; r += c; } return r + "\""; }

// ---- policies; all take sorted arrays: sub (arrival), p (size/C), q (pred size/C); fill en ----
typedef vector<D> V;
typedef pair<D, int> PDI;

static void run_fifo(const V& sub, const V& p, V& en) {
    D t = -INF; for (size_t i = 0; i < sub.size(); i++) { t = max(t, sub[i]) + p[i]; en[i] = t; }
}
static void run_spjf(const V& sub, const V& p, const V& q, V& en) {
    int n = sub.size(); priority_queue<PDI, vector<PDI>, greater<PDI>> h; D t = 0; int i = 0, done = 0;
    while (done < n) {
        if (h.empty()) t = max(t, sub[i]);
        while (i < n && sub[i] <= t + slack(t)) { h.push({q[i], i}); i++; }
        int j = h.top().second; h.pop(); t += p[j]; en[j] = t; done++;
    }
}
// preemptive priority; mode 0 psjf (key = q), 1 sprpt (key = max(0,q-att)), 2 srpt (key = rem)
struct PK { D k; int i; bool operator>(const PK& o) const { return k != o.k ? k > o.k : i > o.i; } };
// mode 3: sprpt with doubling.  key = q' - att, where q' starts at q and doubles
// each time the attained service reaches it, as the cluster rule re-predicts an overrunning job (modes 0-2 unchanged).
static void run_prio(int mode, const V& sub, const V& p, const V& q0, V& en) {
    int n = sub.size(); priority_queue<PK, vector<PK>, greater<PK>> h; V rem = p, att(n, 0.0), q = q0;
    auto key = [&](int j) { return mode == 0 ? q[j] : mode == 1 ? max(0.0, q[j] - att[j]) : mode == 3 ? q[j] - att[j] : rem[j]; };
    D t = 0; int i = 0, done = 0, run = -1;
    while (done < n) {
        if (run < 0 && h.empty()) { t = max(t, sub[i]); }
        while (i < n && sub[i] <= t) { h.push({key(i), i}); i++; }
        if (run < 0) { run = h.top().i; h.pop(); }
        D ta = i < n ? sub[i] : INF, tc = t + rem[run];
        D tq = (mode == 3 && q[run] - att[run] < rem[run]) ? t + (q[run] - att[run]) : INF;
        if (tc <= ta + slack(ta) && tc <= tq) { t = tc; en[run] = t; rem[run] = 0; run = -1; done++; }
        else if (tq < ta) {
            D dt = tq - t; rem[run] -= dt; att[run] = q[run]; t = tq;
            if (q[run] <= 0) q[run] = att[run] > 0 ? att[run] : 1.0;
            while (q[run] <= att[run]) q[run] *= 2;
            h.push({key(run), run}); run = -1;
        }
        else { D dt = ta - t; rem[run] -= dt; att[run] += dt; t = ta; h.push({key(run), run}); run = -1; }
    }
}
static void run_rr(const V& sub, const V& p, V& en) {
    int n = sub.size(); priority_queue<PDI, vector<PDI>, greater<PDI>> h; D t = 0, Vt = 0; int i = 0, done = 0;
    while (done < n) {
        if (h.empty()) { t = max(t, sub[i]); }
        while (i < n && sub[i] <= t && (h.empty() || true)) { h.push({Vt + p[i], i}); i++; }
        D N = h.size(), ta = i < n ? sub[i] : INF, tc = t + (h.top().first - Vt) * N;
        if (tc <= ta) {
            t = tc; Vt = h.top().first;
            while (!h.empty() && h.top().first <= Vt) { en[h.top().second] = t; h.pop(); done++; }
        } else { Vt += (ta - t) / N; t = ta; }
    }
}
struct Bucket { D level; vector<PDI> h; };  // min-heap by size (std::greater)
static void run_las(const V& sub, const V& p, V& en) {
    int n = sub.size(); vector<Bucket> pool; pool.reserve(1024);
    priority_queue<PDI, vector<PDI>, greater<PDI>> fro;  // (level, bucket)
    int act = -1; D t = 0; int i = 0, done = 0; auto gt = greater<PDI>();
    auto arrive = [&](int j) {
        if (act >= 0 && pool[act].level == 0) { pool[act].h.push_back({p[j], j}); push_heap(pool[act].h.begin(), pool[act].h.end(), gt); return; }
        if (act >= 0) fro.push({pool[act].level, act});
        pool.push_back({0.0, {{p[j], j}}}); act = (int)pool.size() - 1;
    };
    while (done < n) {
        if (act < 0) {
            if (!fro.empty()) { act = fro.top().second; fro.pop(); }
            else { t = max(t, sub[i]); while (i < n && sub[i] <= t) arrive(i++); continue; }
        }
        while (!fro.empty() && fro.top().first <= pool[act].level) {
            int b = fro.top().second; fro.pop();
            auto &A = pool[act].h, &B = pool[b].h; if (A.size() < B.size()) swap(A, B);
            for (auto& e : B) { A.push_back(e); push_heap(A.begin(), A.end(), gt); }
            vector<PDI>().swap(B);
        }
        Bucket& a = pool[act]; D L = a.level, k = a.h.size(), smin = a.h.front().first;
        D ta = i < n ? sub[i] : INF, tc = t + (smin - L) * k, tm = fro.empty() ? INF : t + (fro.top().first - L) * k;
        if (tc <= tm && tc <= ta + slack(ta)) {
            t = tc; a.level = smin;
            while (!a.h.empty() && a.h.front().first <= smin) { en[a.h.front().second] = t; done++; pop_heap(a.h.begin(), a.h.end(), gt); a.h.pop_back(); }
            if (a.h.empty()) act = -1;
        } else if (tm <= ta + slack(ta)) { a.level = fro.top().first; t = tm; }
        else { a.level += (ta - t) / k; t = ta; while (i < n && sub[i] <= t) arrive(i++); }
    }
}
static void run_prr(D lam, const V& sub, const V& p, const V& q, V& en) {
    int n = sub.size(); D mu = 1 - lam;
    vector<char> st(n, 0); vector<int> stamp(n, 0); V F(n, 0.0);  // st: 1 in heaps, 2 top, 3 done
    struct FE { D f; int i, s; bool operator>(const FE& o) const { return f != o.f ? f > o.f : i > o.i; } };
    struct QE { D q; int i, s; bool operator>(const QE& o) const { return q != o.q ? q > o.q : i > o.i; } };
    priority_queue<FE, vector<FE>, greater<FE>> fh; priority_queue<QE, vector<QE>, greater<QE>> qh;
    D t = 0, Vt = 0, Ftop = 0, tstart = 0; int top = -1, N = 0, i = 0, done = 0;
    auto put = [&](int j) { st[j] = 1; stamp[j]++; fh.push({F[j], j, stamp[j]}); qh.push({q[j], j, stamp[j]}); };
    auto arrive = [&](int j) {
        F[j] = Vt + p[j]; N++;
        if (top < 0) { top = j; st[j] = 2; Ftop = F[j]; tstart = t; }
        else if (q[j] < q[top]) {
            F[top] = Ftop - lam * (t - tstart); put(top);
            top = j; st[j] = 2; Ftop = F[j]; tstart = t;
        } else put(j);
    };
    while (done < n) {
        if (N == 0) { t = max(t, sub[i]); while (i < n && sub[i] <= t) arrive(i++); continue; }
        while (!fh.empty() && !(st[fh.top().i] == 1 && stamp[fh.top().i] == fh.top().s)) fh.pop();
        D ta = i < n ? sub[i] : INF;
        D rate = lam + mu / N, Fnow = Ftop - lam * (t - tstart);
        D tt = t + max(0.0, Fnow - Vt) / rate;
        D tn = (mu > 0 && !fh.empty()) ? t + max(0.0, fh.top().f - Vt) * N / mu : INF;
        D tm = min(ta, min(tt, tn)); D dt = tm - t;
        D sl = slack(ta);
        if (tt <= tn && tt <= ta + sl) {
            Vt += mu / N * dt; t = tm; en[top] = t; st[top] = 3; N--; done++; top = -1;
            while (!qh.empty()) { QE e = qh.top(); qh.pop(); if (st[e.i] == 1 && stamp[e.i] == e.s) { top = e.i; st[top] = 2; Ftop = F[top]; tstart = t; break; } }
        } else if (tn <= ta + sl) {
            FE e = fh.top(); fh.pop(); Vt = e.f; t = tm; en[e.i] = t; st[e.i] = 3; N--; done++;
        } else { Vt += mu / N * dt; t = tm; while (i < n && sub[i] <= t) arrive(i++); }
    }
}

int main(int argc, char** argv) {
    auto T0 = chrono::steady_clock::now();
    Args A; string cmdline;
    for (int i = 1; i < argc; i++) {
        string k = argv[i]; auto nx = [&]() -> string { if (i + 1 >= argc) die("missing value for " + k); return argv[++i]; };
        if (k == "--jobs") A.jobs = nx(); else if (k == "--nodes") A.nodes = nx(); else if (k == "--policy") A.policy = nx();
        else if (k == "--lambda") A.lambda = atof(nx().c_str()); else if (k == "--pred") A.pred = nx();
        else if (k == "--noise") { A.noise = atof(nx().c_str()); A.has_noise = true; } else if (k == "--noise_mode") A.noise_mode = nx();
        else if (k == "--seed") A.seed = atoll(nx().c_str()); else if (k == "--pscale") A.pscale = atof(nx().c_str()); else if (k == "--split") { A.split = atof(nx().c_str()); A.has_split = true; }
        else if (k == "--load") A.load = atof(nx().c_str()); else if (k == "--rho") A.rho = atof(nx().c_str());
        else if (k == "--warm_frac") A.warm = atof(nx().c_str()); else if (k == "--perjob") A.perjob = nx(); else if (k == "--tag") A.tag = nx();
        else die("unknown option " + k);
    }
    if (A.jobs.empty() || A.nodes.empty() || A.policy.empty()) die("need --jobs --nodes --policy");
    if (A.load > 0 && A.rho > 0) die("--load and --rho are mutually exclusive");
    if (A.noise_mode != "sym" && A.noise_mode != "under" && A.noise_mode != "over") die("bad --noise_mode");
    static const set<string> pols = {"fifo", "spjf", "psjf", "sprpt", "sprpt2", "srpt", "rr", "las", "prr"};
    if (!pols.count(A.policy)) die("unknown policy " + A.policy);
    if (A.lambda < 0 || A.lambda > 1) die("--lambda must be in [0,1]");

    // nodes
    D C = 0; { vector<vector<D>> c; vector<bool> f; size_t nr; read_csv(A.nodes, {"cap"}, c, f, nr); if (!f[0]) die("nodes.csv has no cap column"); for (D x : c[0]) if (!std::isnan(x)) C += x; }
    if (C <= 0) die("total capacity is 0");
    // jobs
    bool oracle = A.pred == "oracle"; vector<string> want = {"jid", "submit", "dur", "ninst", "gpi", "split"};
    if (!oracle) want.push_back(A.pred);
    vector<vector<D>> c; vector<bool> f; size_t nr; read_csv(A.jobs, want, c, f, nr);
    for (int w = 1; w <= 4; w++) if (!f[w]) die("jobs.csv lacks column " + want[w]);
    if (A.has_split && !f[5]) die("--split given but no split column");
    if (!oracle && !f[6]) die("prediction column not found: " + A.pred);
    vector<int> sel; sel.reserve(nr);
    for (size_t r = 0; r < nr; r++) { if (A.has_split && c[5][r] != A.split) continue; sel.push_back((int)r); }
    bool sorted_ = true; for (size_t k = 1; k < sel.size(); k++) if (c[1][sel[k]] < c[1][sel[k - 1]]) { sorted_ = false; break; }
    if (!sorted_) stable_sort(sel.begin(), sel.end(), [&](int a, int b) { return c[1][a] < c[1][b]; });
    int n = sel.size(); if (n == 0) die("no jobs selected");
    V sub(n), p(n), q(n), en(n, 0.0), work(n); vector<long long> jid(n);
    // noise draws identical to clustersim: SplitMix64 + Box-Muller, one N(0,1) per selected row in submit order
    V zs(n, 0.0);
    if (A.has_noise && A.noise > 0) {
        uint64_t st = (uint64_t)A.seed * 0x2545F4914F6CDD1DULL + 12345;
        auto nxt = [&]() { uint64_t z = (st += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); };
        auto unif = [&]() { return ((nxt() >> 11) + 0.5) * (1.0 / 9007199254740992.0); };
        for (int k = 0; k < n; k++) { D u1 = unif(), u2 = unif(); zs[k] = sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2); }
    }
    D t0 = c[1][sel[0]], tl = c[1][sel[n - 1]], Wsum = 0;
    for (int k = 0; k < n; k++) {
        int r = sel[k]; D dur = c[2][r], ni = c[3][r], g = c[4][r]; D ph = oracle ? dur : c[6][r];
        if (!(dur > 0) || std::isnan(ni) || std::isnan(g)) die("bad job row " + to_string(r));
        if (std::isnan(ph) || !(ph > 0) || !std::isfinite(ph)) ph = 1e-6;
        if (A.has_noise && A.noise > 0) { D z = zs[k]; D e = A.noise_mode == "sym" ? z : A.noise_mode == "under" ? -fabs(z) : fabs(z); ph *= exp(A.noise * e); }
        ph *= A.pscale;
        D w = ni * g * dur; work[k] = w; Wsum += w; p[k] = w / C; q[k] = ni * g * ph / C; sub[k] = c[1][r];
        jid[k] = f[0] && !std::isnan(c[0][r]) ? (long long)c[0][r] : r;
    }
    D span = tl - t0, natural = span > 0 ? Wsum / (C * span) : INF, X = 1;
    if (A.rho > 0) { if (!(span > 0)) die("--rho needs a positive arrival span"); X = A.rho / natural; }
    else if (A.load > 0) X = A.load;
    if (X != 1) for (int k = 0; k < n; k++) sub[k] = t0 + (sub[k] - t0) / X;
    D span2 = sub[n - 1] - t0, applied = span2 > 0 ? Wsum / (C * span2) : INF;

    const string& pol = A.policy;
    if (pol == "fifo") run_fifo(sub, p, en); else if (pol == "spjf") run_spjf(sub, p, q, en);
    else if (pol == "psjf") run_prio(0, sub, p, q, en); else if (pol == "sprpt") run_prio(1, sub, p, q, en); else if (pol == "sprpt2") run_prio(3, sub, p, q, en);
    else if (pol == "srpt") run_prio(2, sub, p, q, en); else if (pol == "rr") run_rr(sub, p, en);
    else if (pol == "las") run_las(sub, p, en); else run_prr(A.lambda, sub, p, q, en);

    // metrics
    D thr = t0 + A.warm * span2; V jct, bs, wait; D sj = 0, sw = 0, sb = 0, mst = 0, mk = 0, busy = 0;
    for (int k = 0; k < n; k++) { mk = max(mk, en[k]); busy += p[k]; if (sub[k] < thr) continue;
        D J = en[k] - sub[k]; jct.push_back(J); sj += J; sw += J - p[k]; D b = max(1.0, J / max(p[k], 60.0)); bs.push_back(b); sb += b; mst = max(mst, J / p[k]); }
    int m = jct.size(); mk -= t0; sort(jct.begin(), jct.end()); sort(bs.begin(), bs.end());
    if (!A.perjob.empty()) { FILE* o = fopen(A.perjob.c_str(), "w"); if (!o) die("cannot write perjob"); fprintf(o, "jid,submit,end,dur_w\n");
        for (int k = 0; k < n; k++) fprintf(o, "%lld,%.12g,%.12g,%.12g\n", jid[k], sub[k], en[k], p[k]); fclose(o); }
    D wall = chrono::duration<D>(chrono::steady_clock::now() - T0).count();
    string o = "{\"world\":\"fluid\",\"policy\":" + js(pol) + ",\"lambda\":" + jn(A.lambda) + ",\"pred\":" + js(A.pred) +
        ",\"noise\":" + jn(A.has_noise ? A.noise : 0) + ",\"noise_mode\":" + js(A.noise_mode) + ",\"seed\":" + to_string(A.seed) + ",\"pscale\":" + jn(A.pscale) +
        ",\"split\":" + (A.has_split ? jn(A.split) : "null") + ",\"load_arg\":" + (A.load > 0 ? jn(A.load) : "null") + ",\"rho_arg\":" + (A.rho > 0 ? jn(A.rho) : "null") +
        ",\"warm_frac\":" + jn(A.warm) + ",\"tag\":" + js(A.tag) + ",\"C\":" + jn(C) + ",\"n_selected\":" + to_string(n) + ",\"n\":" + to_string(m) +
        ",\"mean_jct\":" + jn(m ? sj / m : NAN) + ",\"p50_jct\":" + jn(pct(jct, .5)) + ",\"p95_jct\":" + jn(pct(jct, .95)) + ",\"p99_jct\":" + jn(pct(jct, .99)) +
        ",\"mean_wait\":" + jn(m ? sw / m : NAN) + ",\"mean_bsld\":" + jn(m ? sb / m : NAN) + ",\"p99_bsld\":" + jn(pct(bs, .99)) + ",\"max_stretch\":" + jn(mst) +
        ",\"makespan\":" + jn(mk) + ",\"util\":" + jn(mk > 0 ? busy / mk : NAN) + ",\"natural_load\":" + jn(natural) + ",\"applied_load\":" + jn(applied) +
        ",\"wall_s\":" + jn(wall) + "}";
    puts(o.c_str());
    return 0;
}
