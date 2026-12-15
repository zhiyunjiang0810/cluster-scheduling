# psim: the pooled GPU world with preemption (world L2p)

`psim` adds preemption to the pooled world (L2) of `src/sim2/clustersim`. Build: `./build.sh`
(g++ -O2 -std=c++17). Tests: `python3 tests/run_tests.py [--n 2000] [--traces]`.

## Model

- C interchangeable GPUs. A job holds `ninst*gpi` of them while it runs and needs `dur` seconds of run time.
- **Rounds.** Every `--quantum Q` seconds (times `t0 + kQ`, `t0` = first submit) at which some job is
  waiting, the scheduler ranks all jobs, running and waiting, and hands out the capacity in rank order.
  A job that does not fit is skipped (`--queue greedy`) or blocks the rest (`--queue strict`).
  A running job that gets no capacity is stopped. It keeps its progress.
- **Resume cost.** A job that was stopped pays `--delta D` seconds when it starts again. It holds its GPUs
  during these seconds and makes no progress. A first start costs nothing. `D < Q` is required.
- **Between rounds** nothing is stopped. When a job ends or arrives, free capacity goes to waiting jobs in
  rank order (same queue rule).
- **Scan bound** (`--window W`, default 256, the default of `clustersim`). After the first job that does not
  fit, at most W further waiting jobs are examined, at a round and between rounds. Running jobs are always
  examined at a round. `--window 1000000000` or more removes the bound.
- `--preempt 0` removes the rounds. The world is then the non-preemptive pooled world of `clustersim`.
- Events at one time are handled in this order: completions, arrivals, then one round or one fill.

## Rank (`--order`, smaller first; ties by submit time, then input order)

`--metric dur` measures size in seconds, `--metric work` in GPU-seconds (seconds x GPUs held; one GPU is
100 units of demand, so `--level0 60000` is 10 GPU-minutes).

| order | rank of a job |
|---|---|
| `fifo` | submit time |
| `size` | predicted size (fixed) |
| `sprpt` | max(0, predicted duration - run time received), in the metric |
| `srpt` | true remaining run time, in the metric |
| `las` | run time received, in the metric (least attained service) |
| `rr` | waiting jobs first, by the time they last stopped (submit time if never run); then running jobs, latest start first |
| `prr` | two passes. First pass: all jobs by predicted size, within a budget of `--lambda` x C GPUs. Second pass: the other jobs by the `rr` rank, on the capacity that is left |

`rr` and `prr` rank running jobs only at rounds. Between rounds `prr` first fills the first-pass budget in
predicted-size order, then the rest in `rr` order. `lambda = 1` is `size`; `lambda = 0` is `rr`.

### Rules built on least attained service

Levels: an amount x in the metric has level 0 if x < `--level0`, else 1 + floor(log(x / level0) / log(`--levelbase`)).

| order | rank of a job |
|---|---|
| `mlp` | first the level of the service received (so the order between levels is `las`). Inside a level, `--within pred` (default): predicted remaining size, max(0, predicted duration - run time received) in the metric. `--within fifo`: submit time, no prediction is used. `--within start`: jobs that have started come first, by their first start, then the others by submit time; no prediction is used. `--within size`: predicted size. `--within dbl`: predicted remaining size after doubling an outlived prediction |
| `pmlf` | Predicted Multi-Level Feedback (Blue, Im and Lindermayr, arXiv:2605.23255). The queue of a job is the level of max(predicted size, service received): it starts in the queue of its predicted size and moves to the end of the next queue when its received service reaches that queue's lower bound. Lowest queue first, first in first out inside a queue. `levelbase` is 1 + delta of that paper. Implemented from the definition for underestimated sizes; predictions are used as they are |
| `lasb` | (1 - `--beta`) x service received + `--beta` x predicted size, in the metric. A job that has outlived its prediction counts its received service as the predicted size (`--repredict floor`) or doubles the prediction until it exceeds the received service (`--repredict double`). `beta = 0` is `las`; `beta = 1` with `floor` is `pmlf` without levels |
| `pmlp` | the level of max(predicted size / `--discount`, service received); inside a level the predicted remaining size. With a very large discount this is `mlp`. `--discount c` (default 1, at least 1) also acts on `pmlf`: a job then starts in the queue of its predicted size divided by c |
| `sprptd` | `sprpt`, but a job that has outlived its prediction gets the prediction doubled until it exceeds the run time received |
| `minr` | min(run time received, predicted remaining run time after doubling as in `sprptd`), in the metric |
| `plas` | `prr` with `las` in place of `rr` in the second pass |

With two levels (`--levelbase 1000000000`) and `--within start`, `mlp` is the discretized two-dimensional
LAS of Tiresias (Gu et al., NSDI 2019) without its promotion knob: two queues split at `--level0`, jobs
inside a queue in the order of their first start.

`--maxlevel M` caps the level index at M, which gives M + 1 queues (`mlp --within start --level0 360000 --levelbase 2
--maxlevel 3` is the setting (4, 1h, 2h, 4h) of the Tiresias sensitivity study).

Level keys pack a time into the fractional part of the key; a run longer than 2^32 s is refused.

## Input and output

Input handling equals `clustersim --world pooled`: job selection (`--split`), feasibility, `--rho`/`--load`
rescaling, `--pred`, `--noise/--noise_mode/--seed/--pscale`, `--warm_frac`.
Output: one JSON line. `wait_mean` is the mean of (completion - submit - `dur`); it includes time stopped
and resume costs. Also `jct_*`, `wait_p50/p95/p99/max`, `d1/d2/d3_wait_mean` (jobs under 10 min, 10 min to
4 h, over 4 h), `bsld_*`, `n_preempt`, `preempt_per_job`, `overhead_share` (GPU-seconds spent on resume
costs / total work), `n_rounds`. `--perjob FILE` writes jid, submit, first start, end, dur, demand, preemptions.

## Tests (`tests/run_tests.py`)

1. Eighteen hand-computed cases (eight of them for `pmlf`, `pmlp`, the `--within` orders and `--maxlevel`).
2. Random instances with integer times against `tests/ref.py`, an independent slow implementation written
   from this text. Completion time, first start and preemption count of every job must be equal. All
   orders, both metrics, both queue rules, scan bounds from 0 to none.
3. `--traces`: with `--preempt 0`, mean wait, mean completion time, p99 wait, job count and mean bounded
   slowdown equal those of `clustersim --world pooled` on the eight traces for seven rule, queue and
   scan-bound settings.

Test coverage (fourteen orders, five orders inside a level, a cap on the levels):
18 / 18 hand cases and 1,000 / 1,000 random instances pass (15 / 15 and 1,500 / 1,500 before `pmlp` and `--discount` were added,
17 / 17 and 1,200 / 1,200 before `--within size` and `dbl`). The trace test passed 56 / 56 before the six orders above were added
and was not repeated after; instead samples of recorded runs (108, 36, 48, 30 and 48 runs, some without preemption) were
repeated with the binary of the time and are equal in every field (`python3 tests/regress.py`).
