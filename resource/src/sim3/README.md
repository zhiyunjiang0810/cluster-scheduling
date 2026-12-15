# clustersim v3 = v2 plus the options below

## v3 additions

With every new option at its default the results are identical to `src/sim2` (the 45 tests of v2 pass
unchanged). `python3 tests/test_ufs.py` runs 17 hand-computed cases for the fair-share options.

- `--kclass c` (default 0 = off): the size that enters an order key is rounded to a power of c, so jobs
  of one order-of-magnitude class are served in submit order.
- `--live <family column>` (default off; needs `--repredict double`): every family (for example the user)
  carries a multiplier exp(mean of log(actual/predicted)) over its last `--live_k` finished jobs, the
  censored overruns of its running jobs and `--live_prior` pseudo-observations of 0; waiting siblings are
  re-keyed when it changes by more than `--live_eps`. `--live_cap` bounds it, `--live_floor 1` allows
  raising only.
- `--order ufs`: fair share across users, no predictions. A user's usage is the GPU time its jobs have
  received (running jobs included up to now), halved every `--fs_half` seconds (0 = never). Waiting jobs
  are ordered by their user's usage plus `--fs_run` seconds of the capacity the user holds now; ties by
  submit time, so one user's jobs stay in FIFO order. `--fs_col` names the user column. Keys are
  refreshed before every scheduling pass (`--fs_period 0`) or every `--fs_period` seconds. With decay
  the stored key is log(usage) + ln 2 / half x time, which is constant for a user with no running job.
  A user with no usage yet has key -inf (served first). All jobs under one user reproduce FIFO with the
  same queue discipline exactly.
- `--fs_w w`, 0 < w <= 1 (default 1; needs `--order ufs`): job key = w x (user key) + (1 - w) x
  log(predicted work in original quantities), i.e. waiting jobs are ordered by
  usage^w x (predicted work)^(1-w). w = 1 is pure fair share.
- Scheduling pass with `--order ufs`: a start can move queue entries (the user's key changes), so the
  scan keeps the last entry it left waiting and continues from the first entry after it.
- JSON adds `live*`, `kclass`, `fs_half`, `fs_run`, `fs_period`, `fs_w`, `n_fs_rekeys`,
  `n_live_updates`, `n_live_rekeys`.

# clustersim v2

v2 = v1 plus the changes listed in the next section. Everything else keeps v1's behaviour and CLI.
`--easy agg` reproduces v1's EASY schedules exactly (checked on pai typed and helios_saturn nodes: identical
metrics). Behaviour that differs from v1 by default: `--easy node` is the new default, and `--order boost`
in the `serial` world (section 4 below).

## v2 additions

- `--vsrpt {paper|wc}` (default paper). `paper` = v1's vsrpt, which matches A-SRPT's Algorithm 1 (release
  at virtual completion, queue ordered by virtual finish time). `wc` = every arrived job is in
  the real queue at once: virtually finished jobs first by virtual finish time, then the others by current
  remaining virtual work, ties (submit, jid). Implemented with a class field in the queue key; only the
  virtual top's key is refreshed (on arrivals), which is enough because only the top's remaining work changes
  and it stays the minimum. `--perjob key` is the virtual finish time in both modes (in `wc` a job may start
  before it).
- `--easy {agg|node}` (default node). `node`: freeT[nid] = per-node free capacity predicted for T_h (the
  replay's scratch overlay). A candidate that fits now and ends by T_h starts as in v1 (its nodes' freeT is
  pinned to the value before it was placed, since it is gone at T_h). Otherwise it is placed with the normal
  rule unit by unit, each unit on a head-eligible node is taken out of freeT and the slot count
  sum floor(freeT/gpi_h) is updated for that node only; as soon as the head no longer fits at T_h the
  placement is undone and the candidate skipped (slot losses only accumulate, so stopping early is exact).
  For pack/spread/first, a job with the same (gpi, type) and >= the units of a job rejected since the last
  start in this pass is rejected without trying (its first units would land identically). JSON
  `n_backfill_rejected_node` counts skipped candidates. Guarantee (tested, oracle predictions): a blocked
  head starts no later than its first shadow time unless a job with a smaller key arrived/was released and
  took its place. In `pooled`/`serial` agg == node (tested).
- `--place align`: for a unit of job j started at t with e = t + phat_eff(j), choose the eligible node with
  room minimising (ext, slack, free, nid), ext = max(0, e - R_v), slack = max(0, R_v - e),
  R_v = max(t, largest predicted end among units on v). Units of j placed earlier count on their node (with
  end e). `--typepref low` picks the tier group first. Data structures: per-node multiset of predicted ends;
  nodes with R_v > now in a per-type treap keyed (R_v, free, nid) with subtree max-free, nodes with
  R_v <= now (empty, or all units overdue) in a per-type set ordered (free, nid); a lazy heap moves nodes
  whose R_v has passed. In `pooled`/`serial` align == first.
- `--order boost` uses original job quantities in every world: m = phat_orig (metric dur) or
  phat_orig x demand_orig / gbar_orig (metric work), gbar_orig = mean ninst x gpi over simulated jobs; in
  `serial` the work form is used for both metrics. `boost --metric work` keys are identical in all four worlds.
  (v1 used world quantities; this changes boost results in `serial` only.) spjf/swf unchanged.
- `--pscale X` (default 1): phat = column x noise x X; echoed as `pscale` in the JSON.
- JSON metrics (measured jobs): `wait_p50/p95/p99/max`, `wwait_mean` (work-weighted wait, work = original
  demand x dur), and for X in w1 (demand <= 100), w2 (101..799), w3 (>= 800), d1 (dur < 600 s), d2 (600..14399),
  d3 (>= 14400): `X_n, X_wait_mean, X_wait_p99, X_bsld_mean` (null when the class is empty). Classes use original
  demand and duration; bsld uses v1's definition (world dur_w). Also echoed: `vsrpt`, `easy`, `pscale`.
- `--perjob` has a new last column `seq` (global start order), used by the checker to replay placements.

Build: `./build.sh` (g++ -O2 -std=c++17). Test: `python3 tests/run_tests.py` (about 15 s; `--quick` about 1 s).
Synthetic timing trace: `python3 tests/gen_synth.py OUT 200000 2000 --types --maxdur 86400`.

Other command-line options
- `--rho R`: rescale arrivals so that the offered load sum(work)/(C x span) equals R (overrides `--load`).
  The JSON reports `rho_natural`, `rho_applied`, `load_factor`.
- `--placement F`: CSV `jid,nid,amount` (one row per unit), `--shadow F`: CSV `jid,t_computed,shadow0`
  (first EASY shadow time computed for a job when it was the blocked head). Used by the test checker.
- Defaults when a flag is omitted: world nodes, pred oracle, order fifo, metric dur, beta 1, queue strict,
  window 256, place first, typepref any, repredict none, warm_frac 0.1, load 1, seed 0, noise 0,
  vsrpt paper, easy node, pscale 1.
- `--beta inf` is accepted (key = m, pure size order; ties by submit, jid).

`--perjob` columns: `jid,submit,start,end,dur_w,demand,key,seq` (submit after load rescaling; dur_w and demand in the
world's terms; key = final order key, for vsrpt the virtual finish time).

JSON: configuration, `capacity, n_nodes, n_rows, n_selected, n_infeasible, n_badpred, n_sim, n` (n = measured
jobs), `jct_mean/p50/p95/p99, wait_mean, bsld_mean, bsld_p99, max_stretch, makespan, util, delta, qlen_mean,
n_out_of_order, n_out_of_order_fifo, n_passes, wall_s, wall_sim_s`. Infinite values print as the string "inf".

## Model assumptions

1. **Simultaneous events** are batched: at one timestamp, completions are processed, then virtual (vsrpt)
   completions, then re-prediction events, then arrivals, and then a single scheduling pass. (Needed for the
   toy test: all three jobs at t=0 are ordered before any starts.)
2. **Infeasible jobs** (cannot fit even on the empty cluster: fewer than `ninst` slots of size `gpi` on nodes of
   the required type) are dropped before simulation and counted in `n_infeasible`. Feasibility is always judged
   in the *typed* view, whatever `--world`, so that every rung of the ladder simulates the same job set.
   Rows with dur <= 0 are dropped the same way. Offered load is computed on the simulated jobs.
3. **World view.** The simulator transforms each job once and then runs one generic engine:
   `serial` = one node of capacity C, every job is one unit of width C, dur_w = ninst*gpi*dur/C and
   phat_w = ninst*gpi*phat/C; `pooled` = one node of capacity C, one unit of width ninst*gpi; `nodes` = real
   nodes, all treated as one GPU type (treq and tiers ignored); `typed` = real nodes and types.
   Order keys (except boost, see v2 additions), `--perjob` demand and dur_w use these world quantities.
   Consequence: in `serial`, spjf and swf give the same order.
4. **Gang jobs across types** (typed world, treq = -1): the fit rule counts slots on all eligible nodes,
   so the units of one job may land on different GPU types. `--typepref low` places each unit in the lowest
   tier that has a node with room (types sharing a tier form one group), then applies pack/spread/first inside
   the group; `any` applies the rule over all eligible nodes.
5. **Placement tie-breaks:** pack = smallest sufficient free capacity, ties lowest nid; spread = largest free
   capacity, ties lowest nid; first = lowest nid with room. Units are placed one at a time.
6. **Window W** counts the jobs examined after the blocked head (fitting or not). `--window 0` = strict.
7. **EASY.** Running jobs are replayed in order of predicted end; with `repredict none` an overdue job counts as
   ending at t. T_h = the predicted end at which h first fits per unit on its eligible nodes. E = (free capacity on
   h's eligible nodes after releasing every job whose predicted end is <= T_h) - demand_h. A backfill candidate
   that does not end by T_h consumes E by its full demand, whatever its own eligible types. The backfill test uses
   the candidate's phat (re-prediction applies only to running jobs). The shadow result is cached while the
   running set and head are unchanged and no running job is overdue.
8. **`--easy agg` guarantee is aggregate (v1).** E counts capacity, not per-node slots, so in `nodes`/`typed` a
   backfilled job can fragment the nodes the head needs. Measured with oracle predictions: 0 late heads in
   `pooled`/`serial` and in `nodes` with uniform 1-GPU units (tested), but about 8-16 % of blocked heads start
   after their first shadow time on random mixed-width `nodes`/`typed` instances (reported as INFO by the tests).
   v2 `--easy node` removes this: 0 late heads (see Tests).
9. **Re-prediction `double`:** an event at each predicted end; if the job is still running, phat is doubled until
   start + phat > now, and the event repeats. With `none`, underestimates make many running jobs overdue, so T_h
   collapses to t and EASY behaves like greedy (observed: identical schedules on helios_earth with p_lgbm).
10. **vsrpt:** the virtual machine starts at t0, runs preemptive SRPT on predicted (world) work with ties by
    (submit, jid); the real queue holds only virtually finished jobs, ordered by virtual finish time. Jobs that have
    arrived but are not yet virtually finished count as *waiting* for `delta`, `qlen_mean` and
    `n_out_of_order_fifo`.
11. **Metrics.** Measured jobs: submit' >= t0 + warm_frac x span (span = last selected submit' - t0).
    Percentiles use numpy's linear interpolation. `max_stretch` = max JCT/dur_w. `makespan` = last end - t0 over
    all jobs. `util` = sum(demand x dur_w)/(C x makespan). `delta` and `qlen_mean` use all jobs (not only measured):
    delta = integral of idle capacity while >= 1 job waits / (C x that time); qlen_mean = time-average number of
    waiting jobs over [t0, t0 + makespan]. "Started out of order": `n_out_of_order` = jobs started by the
    greedy/easy scan past a blocked head (bypassing the policy's own order; 0 for strict);
    `n_out_of_order_fifo` = jobs started while an earlier-submitted job was still waiting.
12. **Noise:** one N(0,1) draw per selected row (before the infeasibility drop, so a job's draw does not depend on
    the world), SplitMix64 + Box-Muller, seeded by `--seed`; deterministic and compiler-independent. Missing or
    non-positive predictions are clamped to 1e-6 s and counted in `n_badpred`.
13. **Input:** columns are found by header name, extra columns are ignored; `--split K` keeps rows whose `split`
    column equals K; `nodes.csv` must list nid 0..N-1 in file order. Jobs are stably sorted by submit.

## v2 interpretations and known limits

14. EASY node: freeT and the slot count are kept only for the head's eligible nodes; the candidate's own
    eligibility is whatever the placement rule gives. The early-ending path (t + phat_c <= T_h) needs no
    check. The guarantee is exact only with exact predictions (oracle, no noise, pscale 1); with
    `--repredict double` and oracle, phat_eff never changes, so it holds as well.
15. align: R_v of a node uses the predicted ends as currently re-predicted (`double`), or max(t, start+phat)
    with `none` (overdue units count as R = t). Ties beyond (ext, slack, free) go to the lowest nid.
16. vsrpt wc: when a job starts before its virtual completion, the virtual machine keeps running it
    (the virtual machine is independent of the real schedule, as in paper mode).
17. The EASY-head guarantee is not checked for vsrpt wc (its order changes over time, so "overtaken" is not
    defined by arrival alone); every other invariant is.
18. Speed: `--place align` with EASY costs about 2.4x pack on pai typed (multi-unit trials cannot use the
    rejection shortcut, since placement depends on each job's predicted end).

## Tests (tests/run_tests.py, independent checker tests/checker.py)

The checker reads only the input CSVs, the configuration and the `--perjob/--placement/--shadow` files. It
recomputes feasibility, load rescaling, durations, keys (incl. an independent virtual-SRPT for vsrpt), per-node and
aggregate capacity, type eligibility, start >= submit, strict-order invariant, greedy work conservation (aggregate
worlds, unlimited window), the EASY shadow invariant, and every JSON metric. A mutation test confirms it rejects
corrupted schedules (v2: 9 mutations, including a unit moved to a node that breaks the placement rule and
corrupted wait/class metrics). Covered: (a) toy 16200 / 12600, (b) hand-checked pooled FIFO strict/greedy/easy and serial,
(c) 1,728 random runs over worlds x orders x queues x placements x predictors x repredict, plus determinism, noise
modes, boost beta=inf == spjf/swf, beta=0 == fifo, --split, --rho, typepref low.

v2 checker additions: recomputes boost keys from original quantities and pscale; replays the placement rule
(pack/spread/first/align, typepref low) for every unit from the perjob/placement files in start order;
vsrpt wc: an independent virtual SRPT with service segments gives the order at each start time, and
strict order is checked against it (near-ties within 1e-6 skipped); greedy work conservation uses wc
eligibility; recomputes all section-5 metrics including null for empty classes.
v2 tests (45 total, about 35 s): random runs now include vsrpt wc, place align, random --easy mode and pscale
(2,688 runs); vsrpt paper vs wc hand-checked schedule; wc strict/greedy/easy invariants; agg == node in
pooled/serial; late-head fraction with oracle on 6 random mixed-width instances x 3 orders x 4 placements
(measured: nodes agg 76/590 = 12.9 %, node 0/899; typed agg 53/638 = 8.3 %, node 0/766); align hand
example (pack vs align differ); align == first in pooled/serial; align placement replay; boost work keys
identical across worlds and serial dur == work; pscale invariance for spjf/swf/boost-inf x strict/greedy x
pack/spread/first in nodes/typed/pooled (108 pairs) and change for vsrpt/easy/finite beta/align; empty class prints null.
v1 tests updated: the checker's boost-key formula (section 4 changes serial boost keys), and the random
invariant runs now also draw --easy agg|node; the v1 INFO lines for nodes/typed became asserted tests for
`node` (0 late heads), with `agg` still reported as INFO. All other v1 tests are unchanged and pass.

## v2 speed (this machine, 2 shared cores, min of 2 runs; boost work B=4, easy, pack, double, typepref low, p_lgbm, split 1, rho 0.95)

| run | v1 | v2 agg | v2 node | v2 node + align |
|---|---|---|---|---|
| pai typed | 6.66 s | 6.68 s | 7.29 s | 15.7 s |
| helios_saturn nodes | 1.93 s | 1.91 s | 1.96 s | 2.52 s |

## v1 speed (2 cores, synthetic 200k jobs, 2,000 nodes of 3 types, all queue disciplines)

0.3-0.7 s per run at rho 0.9-0.98, up to 2.1 s at rho 1.2 (typed, easy). Real traces with p_lgbm, split 1,
rho 0.95: helios_saturn (279k jobs) 1.1 s greedy, 2.3 s easy; pai typed (286k eval jobs, 1,814 nodes) 1.0-2.6 s.
