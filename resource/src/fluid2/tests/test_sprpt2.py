#!/usr/bin/env python3
"""Hand-computed check of sprpt2 (SPRPT with doubling).
Job 0: size 10, prediction 2, submitted at 0.  Job 1: size 1, prediction 1, submitted at 1.
SPRPT: job 0 reaches its prediction at t=2 and then has key 0, so it runs to t=10; job 1 ends at 11.
SPRPT with doubling: at t=2 the prediction of job 0 doubles to 4 (key 2 > 1), job 1 runs from 2 to 3,
job 0 resumes and ends at 3 + 8 = 11.  Ends: sprpt (10, 11), sprpt2 (11, 3)."""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_tests import write_inputs, run
with tempfile.TemporaryDirectory() as d:
    write_inputs(d, [dict(submit=0, dur=10, pred=2), dict(submit=1, dur=1, pred=1)])
    for pol, want in (("sprpt", [10, 11]), ("sprpt2", [11, 3])):
        _, ends = run(d, pol)
        assert all(abs(a - b) < 1e-9 for a, b in zip(ends, want)), (pol, ends, want)
        print(f"{pol} ok: ends {ends}")
