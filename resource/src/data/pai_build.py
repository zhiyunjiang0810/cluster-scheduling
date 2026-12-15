#!/usr/bin/env python3
"""Build data/unified/pai/ from the Alibaba PAI 2020 GPU trace.

Run from anywhere with:  python3 -I src/data/pai_build.py [ROOT]
ROOT defaults to .. Raw tables are read (never executed) from data/raw/pai/.
"""
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
RAW = os.path.join(ROOT, "data/raw/pai")
OUT = os.path.join(ROOT, "data/unified/pai")
S = str

TYPE_CODE = {"MISC": 0, "T4": 1, "P100": 2, "V100": 3, "V100M32": 4}  # code == tier


def q(s, ps=(0.5, 0.9, 0.99)):
    s = pd.Series(s, dtype="float64")
    if len(s) == 0:
        return {}
    d = {"n": int(len(s)), "mean": float(s.mean())}
    for p in ps:
        d[f"p{int(round(p * 100))}"] = float(s.quantile(p))
    return d


def main():
    os.makedirs(OUT, exist_ok=True)
    done = os.path.join(OUT, "DONE")
    if os.path.exists(done):
        os.remove(done)
    steps = []  # (rule, jobs remaining)

    # ---------------- jobs ----------------
    job = pd.read_csv(os.path.join(RAW, "pai_job_table.csv"), header=None,
                      names=["job_name", "inst_id", "user", "status", "start_time", "end_time"],
                      dtype={"job_name": S, "inst_id": S, "user": S, "status": S,
                             "start_time": "float64", "end_time": "float64"})
    job["order"] = np.arange(len(job))
    steps.append(("raw job table", len(job)))
    job_status = job.status.value_counts().to_dict()
    job = job[job.status == "Terminated"]
    steps.append(("job status == Terminated", len(job)))
    job = job[job.start_time.notna()]
    steps.append(("job submit (start_time) present", len(job)))

    # ---------------- tasks ----------------
    task = pd.read_csv(os.path.join(RAW, "pai_task_table.csv"), header=None,
                       names=["job_name", "task_name", "inst_num", "status", "start_time", "end_time",
                              "plan_cpu", "plan_mem", "plan_gpu", "gpu_type"],
                       dtype={"job_name": S, "task_name": S, "inst_num": "float64", "status": S,
                              "start_time": "float64", "end_time": "float64", "plan_cpu": "float64",
                              "plan_mem": "float64", "plan_gpu": "float64", "gpu_type": S})
    n_task_raw = len(task)
    task = task[task.job_name.isin(job.job_name)]
    n_task_in_term_jobs = len(task)
    task = task[task.status == "Terminated"]
    n_task_term = len(task)
    task = task[task.start_time.notna() & task.end_time.notna()]
    n_task_ts = len(task)

    span = task.groupby("job_name").agg(t_start=("start_time", "min"), t_end=("end_time", "max"))
    job = job.merge(span, left_on="job_name", right_index=True, how="inner")
    steps.append(("has >=1 terminated task with timestamps", len(job)))
    job["dur"] = job.t_end - job.t_start
    job = job[job.dur > 0]
    steps.append(("dur > 0", len(job)))

    gt = task[(task.plan_gpu > 0) & task.job_name.isin(job.job_name)].copy()
    n_gpu_task_nan_inst = int(gt.inst_num.isna().sum())
    gt = gt[gt.inst_num.notna()]  # cannot size a GPU task without inst_num -> its job loses that task
    gt["inst_num"] = gt.inst_num.astype("int64")
    gt["pg"] = np.ceil(gt.plan_gpu - 1e-9).astype("int64")
    gagg = gt.groupby("job_name").agg(ninst=("inst_num", "sum"), gpi=("pg", "max"),
                                      gpi_min=("pg", "min"), ntask_gpu=("pg", "size"),
                                      atype_n=("gpu_type", "nunique"),
                                      atype=("gpu_type", "first"))
    job = job.merge(gagg, left_on="job_name", right_index=True, how="inner")
    steps.append(("GPU demand > 0 (some terminated task with plan_gpu > 0)", len(job)))
    job["ninst"] = job.ninst.astype("int64")
    job["gpi"] = job.gpi.astype("int64")
    job.loc[job.atype_n > 1, "atype"] = "mixed"
    job["atype"] = job.atype.fillna("none")

    # ---------------- group tag (treq, grp) ----------------
    g = pd.read_csv(os.path.join(RAW, "pai_group_tag_table.csv"), header=None,
                    names=["inst_id", "user", "gpu_type_spec", "group", "workload"], dtype=S)
    g = g.drop_duplicates("inst_id")
    job = job.merge(g[["inst_id", "gpu_type_spec", "group", "workload"]], on="inst_id", how="left")
    n_no_tag = int(job.group.isna().sum())
    unknown_types = sorted(set(job.gpu_type_spec.dropna()) - set(TYPE_CODE))
    job["treq"] = job.gpu_type_spec.map(TYPE_CODE).fillna(-1).astype("int64")

    # ---------------- nodes ----------------
    m = pd.read_csv(os.path.join(RAW, "pai_machine_spec.csv"), header=None,
                    names=["machine", "gpu_type", "cap_cpu", "cap_mem", "cap_gpu"],
                    dtype={"machine": S, "gpu_type": S, "cap_cpu": "float64", "cap_mem": "float64",
                           "cap_gpu": "float64"})
    machine_types = m.groupby(["gpu_type", "cap_gpu"]).size().reset_index(name="n").to_dict("records")
    m = m[m.cap_gpu > 0].reset_index(drop=True)
    assert set(m.gpu_type) <= set(TYPE_CODE), set(m.gpu_type)
    nodes = pd.DataFrame({"nid": np.arange(len(m)), "type": m.gpu_type.map(TYPE_CODE).astype("int64"),
                          "cap": np.round(m.cap_gpu * 100).astype("int64")})
    nodes["tier"] = nodes["type"]
    total_cap = int(nodes.cap.sum())

    # ---------------- feasibility on an empty cluster ----------------
    caps_by_type = {t: nodes.cap[nodes.type == t].to_numpy() for t in TYPE_CODE.values()}
    caps_by_type[-1] = nodes.cap.to_numpy()
    feas = np.zeros(len(job), dtype=bool)
    for (t, gpi), idx in job.groupby(["treq", "gpi"]).groups.items():
        slots = int((caps_by_type[t] // gpi).sum())
        feas[job.index.get_indexer(idx)] = job.loc[idx, "ninst"].to_numpy() <= slots
    infeas = job[~feas]
    infeas_breakdown = (infeas.assign(treq_name=infeas.gpu_type_spec.fillna("any"))
                        .groupby("treq_name").agg(n=("gpi", "size"), max_gpi=("gpi", "max"),
                                                  max_ninst=("ninst", "max")).reset_index()
                        .to_dict("records"))
    job = job[feas]
    steps.append(("placeable on empty cluster under treq", len(job)))

    # ---------------- assemble ----------------
    job = job.sort_values(["start_time", "order"], kind="mergesort").reset_index(drop=True)
    t0 = job.start_time.iloc[0]
    job["submit"] = job.start_time - t0
    raw_wait = job.t_start - job.start_time
    wait_check = {"share_exactly_zero": float((raw_wait == 0).mean()), "min": float(raw_wait.min()),
                  "max": float(raw_wait.max())}
    # In the published trace job.start_time == min(task.start_time) for every job, i.e. the queueing
    # delay is not recorded (the README's "gap" is always 0). Write -1 (= unknown) instead of 0
    # unless a nonzero gap actually exists.
    job["orig_wait"] = raw_wait.clip(lower=0) if (raw_wait != 0).any() else -1.0
    job["user_c"] = pd.factorize(job.user)[0]
    gc = pd.factorize(job.group)[0]  # NaN -> -1
    job["grp"] = gc
    job["state"] = 1
    out = pd.DataFrame({"jid": np.arange(len(job)), "submit": job.submit, "dur": job.dur,
                        "ninst": job.ninst, "gpi": job.gpi, "treq": job.treq, "user": job.user_c,
                        "grp": job.grp, "state": job.state, "orig_wait": job.orig_wait})
    assert (out.dur > 0).all() and (out.ninst >= 1).all() and (out.gpi >= 1).all()
    assert out.submit.is_monotonic_increasing
    out.to_csv(os.path.join(OUT, "jobs.csv"), index=False, float_format="%.1f")
    nodes[["nid", "type", "cap", "tier"]].to_csv(os.path.join(OUT, "nodes.csv"), index=False)

    # ---------------- statistics ----------------
    n = len(out)
    demand = out.ninst * out.gpi
    work = demand * out.dur
    arr_span = float(out.submit.iloc[-1] - out.submit.iloc[0])
    multi = out.ninst > 1
    tname = {v: k for k, v in TYPE_CODE.items()}
    tname[-1] = "any"
    rq = out.treq.map(tname)
    het_final = float((job.gpi_min != job.gpi).mean())

    assigned = {}
    for a, sub in job.groupby("atype"):
        assigned[a] = {"jobs": int(len(sub)), "share": len(sub) / n,
                       "median_dur": float(sub.dur.median()), "mean_dur": float(sub.dur.mean())}
    wait_by_req = {}
    for t, sub in out.groupby(rq):
        rw = raw_wait.loc[sub.index]  # raw gap before the -1 substitution
        wait_by_req[t] = q(rw, (0.5, 0.9, 0.99))
        wait_by_req[t]["share_zero"] = float((rw == 0).mean())
    treq_share = {t: {"jobs": int(c), "share": c / n} for t, c in rq.value_counts().items()}
    cap_by_type = {tname[t]: {"nodes": int((nodes.type == t).sum()), "gpus": int(nodes.cap[nodes.type == t].sum() // 100)}
                   for t in sorted(nodes.type.unique())}
    # treq vs assigned type agreement (characterisation)
    req_jobs = job[job.treq >= 0]
    agree = float((req_jobs.gpu_type_spec == req_jobs.atype).mean()) if len(req_jobs) else None

    raw0 = steps[0][1]
    meta = {
        "trace": "pai",
        "source": "Alibaba PAI GPU cluster trace 2020 (cluster-trace-gpu-v2020), "
                  "https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020; tables "
                  "pai_job_table, pai_task_table, pai_group_tag_table, pai_machine_spec from "
                  "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces/",
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "builder": "src/data/pai_build.py",
        "cleaning_rules": [
            "job.status == 'Terminated' (README: only Terminated is successful); job.start_time (= submission) present",
            "tasks of kept jobs: task.status == 'Terminated' with start_time and end_time present; other tasks ignored",
            "dur = max(task.end_time) - min(task.start_time) over the job's kept tasks (all tasks incl. CPU-only ones); drop dur <= 0",
            "GPU tasks = kept tasks with plan_gpu > 0 (and inst_num present); ninst = sum inst_num; gpi = ceil(max plan_gpu) centi-GPUs; drop jobs with no GPU task",
            "treq from pai_group_tag_table.gpu_type_spec joined on inst_id (empty or no row -> -1); task.gpu_type (assigned) NOT used",
            "drop jobs that cannot be placed on the empty cluster under treq (sum over eligible nodes of floor(cap/gpi) < ninst)",
            "orig_wait = max(0, min(task.start_time) - job.start_time), but set to -1 (unknown) because that gap is identically 0 in the published trace (see orig_wait_check); submit = job.start_time - first kept submit",
            "state = 1 for all rows (only Terminated jobs are kept, so state carries no information here)",
            "user, grp = integer codes by first appearance in the sorted file; grp = -1 when no group tag",
        ],
        "type_code_map": TYPE_CODE,
        "tier": "tier == type code (MISC 0 < T4 1 < P100 2 < V100 3 < V100M32 4); names match the trace exactly",
        "raw": {"job_rows": raw0, "job_status": job_status, "task_rows": n_task_raw,
                "tasks_of_terminated_jobs": n_task_in_term_jobs, "of_which_terminated": n_task_term,
                "of_which_with_timestamps": n_task_ts, "gpu_tasks_dropped_missing_inst_num": n_gpu_task_nan_inst,
                "machine_spec_by_type_cap": machine_types},
        "cleaning_steps": [{"rule": r, "jobs_left": k, "share_of_raw": k / raw0} for r, k in steps],
        "dropped_share_by_rule": {steps[i][0]: (steps[i - 1][1] - steps[i][1]) / raw0 for i in range(1, len(steps))},
        "infeasible_jobs": {"n": int(len(infeas)), "by_treq": infeas_breakdown},
        "jobs_without_group_tag_row": n_no_tag,
        "unknown_gpu_type_spec_values": unknown_types,
        "n_jobs": n,
        "n_nodes": int(len(nodes)),
        "capacity_by_type": cap_by_type,
        "total_capacity_gpus": total_cap / 100,
        "total_capacity_centigpu": total_cap,
        "time": {"t0_raw_job_start_time": float(t0), "arrival_span_s": arr_span, "arrival_span_days": arr_span / 86400,
                 "last_completion_s": float((out.submit + out.orig_wait + out.dur).max())},
        "users": int(out.user.nunique()), "groups": int(out.grp[out.grp >= 0].nunique()),
        "share_no_group": float((out.grp < 0).mean()),
        "total_demand_gpus": {
            "share_le_1": float((demand <= 100).mean()), "share_lt_1": float((demand < 100).mean()),
            "share_eq_1": float((demand == 100).mean()), "share_gt_1": float((demand > 100).mean()),
            "share_gt_8": float((demand > 800).mean()), "max": float(demand.max() / 100),
            "quantiles": {k: v / 100 if k not in ("n",) else v for k, v in q(demand, (0.5, 0.9, 0.99, 0.999)).items()}},
        "ninst_gt_1": {"share_jobs": float(multi.mean()), "share_gpu_time": float(work[multi].sum() / work.sum()),
                       "max_ninst": int(out.ninst.max())},
        "fractional_gpi": {"share_jobs_gpi_lt_100": float((out.gpi < 100).mean()),
                           "share_jobs_gpi_not_multiple_of_100": float((out.gpi % 100 != 0).mean()),
                           "gpi_top_values": {str(k): int(v) for k, v in out.gpi.value_counts().head(12).items()}},
        "heterogeneous_gpu_tasks": {"share_jobs_with_differing_per_instance_plan_gpu": het_final,
                                    "share_jobs_with_multiple_gpu_tasks": float((job.ntask_gpu > 1).mean()),
                                    "note": "gpi takes the max over GPU tasks, so these jobs are over-provisioned (conservative)"},
        "treq": treq_share,
        "treq_matches_assigned_type_share": agree,
        "dur_s": q(out.dur, (0.5, 0.9, 0.99)),
        "offered_load": float(work.sum() / (total_cap * arr_span)),
        "offered_load_def": "sum(ninst*gpi*dur) / (total_capacity_centigpu * arrival_span)",
        "orig_wait_check": wait_check,
        "orig_wait_by_requested_type": wait_by_req,
        "orig_wait_all_raw_gap": q(raw_wait, (0.5, 0.9, 0.99)),
        "assigned_gpu_type_characterisation": assigned,
        "assigned_type_note": "task.gpu_type is the scheduler's placement, not a request; 'mixed' = GPU tasks on >1 type, 'none' = no type recorded",
        "notes": [
            "job.start_time equals the earliest task launch for every job (also for Failed jobs), so the trace records no queueing delay: orig_wait = -1. Consequently 'submit' is effectively the launch time under Alibaba's scheduler; arrival times are already shaped by that scheduler's queueing.",
            "gpu_type_spec (treq) agrees with the assigned task gpu_type for every job that has one (treq_matches_assigned_type_share).",
            "No job is infeasible on the empty cluster; the largest per-unit request is 8 GPUs (800), which fits the 8-GPU MISC/V100/V100M32 nodes.",
            "Job count 714,903 vs ~732,000 in ATLAS: 732,355 is exactly the number of Terminated jobs; the 17,452 difference are Terminated jobs with no task having plan_gpu > 0 (CPU-only or plan_gpu missing), which SPEC 1 requires dropping.",
            "dur includes CPU-only tasks (e.g. parameter servers) of the job; job.end_time == max(task.end_time) for all Terminated jobs.",
        ],
    }
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: meta[k] for k in ("cleaning_steps", "infeasible_jobs", "n_jobs", "total_capacity_gpus", "time",
                                          "total_demand_gpus", "ninst_gt_1", "fractional_gpi", "heterogeneous_gpu_tasks",
                                          "treq", "treq_matches_assigned_type_share", "dur_s", "offered_load",
                                          "orig_wait_by_requested_type", "assigned_gpu_type_characterisation",
                                          "jobs_without_group_tag_row", "share_no_group", "raw")}, indent=1))


if __name__ == "__main__":
    main()
