# fluid1 (L0 world: one preemptive machine of speed C)
Build: `./build.sh` (g++ -O2 -std=c++17). Tests: `python3 tests/run_tests.py [--speed]`.
Additional options include `--rho R`, `--perjob out.csv` (jid,submit,end,dur_w; submit is the rescaled one, all selected jobs), `--tag STR`.

Interpretations / choices
- C = sum of `cap` in nodes.csv; size = ninst*gpi*dur/C seconds; predictions ninst*gpi*phat/C. Noise applied to phat before scaling, one N(0,1) draw per selected job in submit order (mt19937_64, `--seed`).
- `--rho R` sets X = R/natural_load, then submit' = t0 + (submit-t0)/X; offered load uses the arrival span (last - first selected submit). `--load` and `--rho` are mutually exclusive. natural_load/applied_load are reported.
- Metric jobs: submit' >= t0 + warm_frac*span' (so warm_frac 0 keeps all). makespan = last end - t0 over all selected jobs; util = sum(size)/makespan over all selected jobs (busy fraction of the machine).
- Percentiles: linear interpolation (numpy default). bounded slowdown max(1, JCT/max(dur_w,60)); max stretch = max JCT/dur_w; mean wait = JCT - dur_w.
- `prr`: static priority = smallest *predicted total size* among active jobs (ties: earlier submit); that job gets rate lambda + (1-lambda)/N, the others (1-lambda)/N. lambda defaults to 0.5. lambda=1 equals psjf, lambda=0 equals rr.
- `sprpt`: key = max(0, pred - attained); `psjf`: key = pred; ties by submit order. spjf/psjf/prr ties likewise.
- Completions within 1e-12 (relative) of an arrival are treated as happening first, so rounding cannot preempt a job that is ~1e-16 from done.
- Missing/non-positive prediction values are floored at 1e-9 s. Columns are located by header name; quotes not supported inside fields.
- Complexity: O(n log n) all policies (heaps; virtual time for rr/prr; bucket-merging with small-to-large for las).
