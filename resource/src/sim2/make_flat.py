#!/usr/bin/env python3
"""Write clustersim_flat.cpp from clustersim.cpp.

clustersim_flat is clustersim with one addition: when the scan has no bound (--window >= 1000000000) and the
queue skips or reserves, the waiting jobs are also kept in contiguous arrays, in the order of the queue, and a
pass scans these arrays instead of walking the tree.  The tests applied to a job and the actions taken are the
text of the original loop (this script copies the loop and substitutes the cursor); only the container differs.
With a scan bound the original loop runs, unchanged.

Why: without a bound a pass visits every waiting job.  On configurations whose queue grows to tens of thousands
of jobs, walking the tree costs about 50 ns per job and one run takes 15 minutes and more; the arrays cost a few
ns per job.

Output must be identical to clustersim's for every command (all fields except wall-clock times); check with
    python3 src/sim2/tests/flat_equiv.py

usage: python3 src/sim2/make_flat.py && g++ -O2 -std=c++17 -Wall -o src/sim2/clustersim_flat src/sim2/clustersim_flat.cpp
       python3 src/sim2/make_flat.py sim3 && g++ -O2 -std=c++17 -Wall -o src/sim3/clustersim_flat src/sim3/clustersim_flat.cpp

With the argument sim3 the same change is applied to src/sim3/clustersim.cpp (clustersim with --live, --kclass and
--order ufs).  There the arrays are not used when --live or --order ufs is on, because those two change the
predictions or the keys of waiting jobs; the original loop then runs.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = len(sys.argv) > 1 and sys.argv[1] == "sim3"
SRCDIR = os.path.join(os.path.dirname(HERE), "sim3") if V3 else HERE
src = open(os.path.join(SRCDIR, "clustersim.cpp")).read()


def rep(s, a, b, n=1):
    assert s.count(a) == n, f"found {s.count(a)} times, expected {n}: {a[:80]!r}"
    return s.replace(a, b)


# ---- 1. the mirror and its helpers, defined just before the pass
DECL = '''    bool isgreedy = o.queue == "greedy", iseasy = o.queue == "easy";
'''
MIRROR = DECL + '''    // ---- clustersim_flat: flat mirror of `queue` (same jobs, same order) for scans without a bound
    struct FS { int jid, sig, ninst; double phat; };
    const bool flat = (isgreedy || iseasy) && o.window >= 1000000000FLATCOND;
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
'''
src = rep(src, DECL, MIRROR.replace("FLATCOND", " && !live && !ufs" if V3 else ""))

# ---- 2. the head of the queue starts: erase it from the mirror too
src = rep(src, '''            if (!fits(h)) break;
            queue.erase(queue.begin());
            start_job(h, t, false);''', '''            if (!fits(h)) break;
            f_del(*queue.begin());
            queue.erase(queue.begin());
            start_job(h, t, false);''')

# ---- 3. the scan: a copy of the original loop with the cursor replaced
# sim3 keeps `lastkept` (the last entry left waiting) so that --order ufs can find its place again after a start has
# moved queue entries.  The arrays are off under ufs, so the flat loop does not need it.
START = ("""        rej_epoch++;
        QKey lastkept = *it;  // v3: last queue entry examined and left waiting (the head to begin with)
        ++it;
        int scanned = 0;
""" if V3 else """        rej_epoch++;
        ++it;
        int scanned = 0;
""")
i0 = src.index(START)
i1 = src.index("        while (it != queue.end() && scanned < o.window) {", i0)
TAIL = "            lastkept = *it;\n            ++it;\n        }\n" if V3 else "            ++it;\n        }\n"
i2 = src.index(TAIL + "    };\n", i1)
loop = src[i1:i2 + len(TAIL)]
flat = loop
flat = rep(flat, """        while (it != queue.end() && scanned < o.window) {
            scanned++;
            int j = it->jid;
            if (fits(j)) {""", """        while (idx < fs.size()) {
            const FS fe = fs[idx];
            int j = fe.jid;
            if ((long long)fe.ninst <= fslots[fe.sig]) {""")
flat = rep(flat, "else if (t + phat_eff[j] <= T) ok = true;", "else if (t + fe.phat <= T) ok = true;")
flat = rep(flat, "double e = t + phat_eff[j];", "double e = t + fe.phat;")
flat = rep(flat, "size_t sig = (size_t)jg[j] * (NT + 1) + (jtype[j] + 1);", "size_t sig = (size_t)fe.sig;")
if V3:
    flat = rep(flat, "if (!align && rej_stamp[sig] == rej_epoch && jobs[j].ninst >= rej_min[sig]) { n_bf_reject++; lastkept = *it; ++it; continue; }",
               "if (!align && rej_stamp[sig] == rej_epoch && fe.ninst >= rej_min[sig]) { n_bf_reject++; ++idx; continue; }")
    flat = rep(flat, "                        if (ufs) it = queue.upper_bound(lastkept);  // the start may have moved queue entries\n", "")
    flat = rep(flat, "                    if (ufs) it = queue.upper_bound(lastkept);  // the start may have moved queue entries\n", "")
else:
    flat = rep(flat, "if (!align && rej_stamp[sig] == rej_epoch && jobs[j].ninst >= rej_min[sig]) { n_bf_reject++; ++it; continue; }",
               "if (!align && rej_stamp[sig] == rej_epoch && fe.ninst >= rej_min[sig]) { n_bf_reject++; ++idx; continue; }")
flat = rep(flat, """                        it = queue.erase(it);
                        start_placed(j, t, true);
                        rej_epoch++;
""", """                        queue.erase(fk[idx]);
                        f_del_at(idx);
                        start_placed(j, t, true);
                        rej_epoch++;
                        f_slots();
""")
flat = rep(flat, """                    it = queue.erase(it);
                    start_job(j, t, true);
                    rej_epoch++;""", """                    queue.erase(fk[idx]);
                    f_del_at(idx);
                    start_job(j, t, true);
                    rej_epoch++;
                    f_slots();""")
flat = rep(flat, TAIL, "            ++idx;\n        }\n")
assert all(x not in flat for x in ("it->", "++it", "queue.erase(it)", "phat_eff", "scanned", "lastkept", "*it")), "a cursor use was left in the flat loop"
block = """        rej_epoch++;
        if (flat) {
            if (fk.size() - foff != queue.size() || fs[foff].jid != h) die("internal: flat queue out of step (scan)");
            f_slots();
            size_t idx = foff + 1;
""" + "\n".join(("    " + ln) if ln.strip() else ln for ln in flat.rstrip("\n").split("\n")) + """
            return;
        }
""" + START[len("        rej_epoch++;\n"):]
src = src[:i0] + block + src[i0 + len(START):]

# ---- 4. every other change of the queue also changes the mirror
src = rep(src, '''                        queue.erase({1, qkey[i], jobs[i].submit, i});
                        qkey[i] = tcv;
                        queue.insert({0, tcv, jobs[i].submit, i});''', '''                        f_del({1, qkey[i], jobs[i].submit, i});
                        queue.erase({1, qkey[i], jobs[i].submit, i});
                        qkey[i] = tcv;
                        queue.insert({0, tcv, jobs[i].submit, i});
                        f_ins({0, tcv, jobs[i].submit, i});''')
src = rep(src, '''                    queue.insert({0, tcv, jobs[i].submit, i});
                    inq[i] = 1;''', '''                    queue.insert({0, tcv, jobs[i].submit, i});
                    f_ins({0, tcv, jobs[i].submit, i});
                    inq[i] = 1;''')
src = rep(src, '''                        queue.erase({1, qkey[k], jobs[k].submit, k});
                        qkey[k] = vtop_rem;
                        queue.insert({1, qkey[k], jobs[k].submit, k});''', '''                        f_del({1, qkey[k], jobs[k].submit, k});
                        queue.erase({1, qkey[k], jobs[k].submit, k});
                        qkey[k] = vtop_rem;
                        queue.insert({1, qkey[k], jobs[k].submit, k});
                        f_ins({1, qkey[k], jobs[k].submit, k});''')
src = rep(src, '''                    queue.insert({1, vw, jobs[i].submit, i});''', '''                    queue.insert({1, vw, jobs[i].submit, i});
                    f_ins({1, vw, jobs[i].submit, i});''')
src = rep(src, '''                queue.insert({0, jobs[i].key, jobs[i].submit, i});
                inq[i] = 1;''', '''                queue.insert({0, jobs[i].key, jobs[i].submit, i});
                f_ins({0, jobs[i].key, jobs[i].submit, i});
                inq[i] = 1;''')
n_ins, n_er = src.count("queue.insert("), src.count("queue.erase(")
# sim3 has two more re-key sites (one of --live, one of --order ufs); they run only when the arrays are off
extra = 2 if V3 else 0
assert src.count("f_ins({") == n_ins - extra, (src.count("f_ins({"), n_ins)
# erasures: head (f_del), two inside the original loop (unchanged, never run when flat), two inside the flat loop (f_del_at), two re-keys (f_del)
assert n_er == 7 + extra and src.count("f_del({") == 2 and src.count("f_del(*queue.begin())") == 1 and src.count("f_del_at(idx)") == 2, (n_er,)
if V3:
    assert "bool live = (o.live != \"off\");" in src and "bool ufs = (o.order == \"ufs\");" in src
    assert src.index("bool live = (o.live") < src.index("const bool flat") and src.index("bool ufs = (o.order") < src.index("const bool flat")
open(os.path.join(SRCDIR, "clustersim_flat.cpp"), "w").write(src)
print("wrote clustersim_flat.cpp:", len(src.splitlines()), "lines")
