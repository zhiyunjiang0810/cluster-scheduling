#!/usr/bin/env python3
"""Build unified traces for Helios (venus/earth/saturn/uranus) and Acme (seren/kalos).

Run as:  python3 -I helios_acme_build.py
Reads only data/raw/helios/unz/data/<Cluster>/*.csv and data/raw/acme/repo/data/job_trace/*.csv
(plain CSV parsing, nothing from the downloads is executed). Writes data/unified/<trace>/.
"""
import json, math, os, sys
import numpy as np
import pandas as pd

ROOT = '.'
HEL = f'{ROOT}/data/raw/helios/unz/data'
ACM = f'{ROOT}/data/raw/acme/repo/data/job_trace'
OUT = f'{ROOT}/data/unified'
NODE_GPUS = 8
# Acme cluster sizes: NSDI'24 "Characterization of LLM Development in the Datacenter",
# Table 1 / text: Seren 286 nodes, 2288 GPUs; Kalos 302 nodes, 2416 GPUs (8 x A100 per node).
# Not stated in the AcmeTrace README.
ACME_GPUS = {'seren': 2288, 'kalos': 2416}


def q(a):
    a = np.asarray(a, float)
    return {'mean': float(a.mean()), 'median': float(np.median(a)), 'p99': float(np.percentile(a, 99))}


def build(name, df, total_gpus, source, extra_meta, grp_col, cut_before=None, state_ok=('COMPLETED',),
          bad_states=('RUNNING', 'SUSPENDED')):
    cnt = {'raw_rows': int(len(df))}
    notes = {}
    d = df[df.gpu_num > 0].copy()
    cnt['after_gpu_num_gt0'] = int(len(d))
    # timestamps
    for k in ['submit_time', 'start_time', 'end_time']:
        d[k] = pd.to_datetime(d[k], utc=True, errors='coerce')
    ok = d.submit_time.notna() & d.start_time.notna() & d.end_time.notna()
    ok &= ~d.state.isin(bad_states)
    ok &= (d.end_time >= d.start_time) & (d.start_time >= d.submit_time)
    notes['dropped_invalid_timestamps_or_nonterminated'] = int((~ok).sum())
    notes['dropped_by_state_nonterminated'] = int(d.state.isin(bad_states).sum())
    d = d[ok].copy()
    cnt['after_valid_timestamps_terminated'] = int(len(d))
    es = (d.end_time - d.start_time).dt.total_seconds()
    qs = (d.start_time - d.submit_time).dt.total_seconds()
    notes['duration_col_vs_end_minus_start_mismatches'] = int((d.duration != es).sum())
    if (d.duration != es).any():
        diff = (d.duration - es)
        notes['duration_mismatch_diff_seconds_mean'] = float(diff[d.duration != es].mean())
        notes['duration_mismatch_diff_seconds_min_max'] = [float(diff.min()), float(diff.max())]
    notes['dur_used'] = 'end_time - start_time'
    notes['queue_col_vs_start_minus_submit_mismatches'] = int((d['queue'] != qs).sum())
    notes['orig_wait_used'] = 'queue column (identical to start_time - submit_time where mismatches=0)'
    d['dur'] = es
    d['orig_wait'] = d['queue'].astype(float)
    d.loc[d.orig_wait.isna() | (d.orig_wait < 0), 'orig_wait'] = qs
    d = d[d.dur > 0].copy()
    cnt['after_dur_gt0'] = int(len(d))
    if cut_before is not None:
        m = d.submit_time >= cut_before
        notes['lead_in_cut'] = (f'dropped {int((~m).sum())} jobs submitted before {cut_before} '
                                f'(sparse old/long jobs before the main period)')
        d = d[m].copy()
    cnt['after_lead_in_cut'] = int(len(d))
    # stable sort by submit, original (file) order for ties
    d = d.assign(_o=np.arange(len(d))).sort_values(['submit_time', '_o'], kind='mergesort')
    node_num = d.node_num.clip(lower=1).astype(int)
    ppn = np.ceil(d.gpu_num / node_num).astype(int)
    node_gpus = int(ppn.max())
    assert node_gpus == NODE_GPUS, (name, node_gpus)
    d['ninst'] = node_num
    d['gpi'] = ppn * 100
    n_nodes = int(math.ceil(total_gpus / NODE_GPUS))
    feas = (d.ninst <= n_nodes) & (d.gpi <= NODE_GPUS * 100)
    notes['dropped_infeasible'] = int((~feas).sum())
    if (~feas).any():
        notes['infeasible_max_ninst'] = int(d.ninst[~feas].max())
    d = d[feas].copy()
    cnt['kept'] = int(len(d))
    t0 = d.submit_time.iloc[0]
    d['submit'] = (d.submit_time - t0).dt.total_seconds()
    users = pd.factorize(d.user)[0]
    grp_map = {}
    if grp_col == 'vc':
        names = sorted(d.vc.unique())
        grp_map = {n: i for i, n in enumerate(names)}
        grp = d.vc.map(grp_map).to_numpy()
    elif grp_col == 'type':
        names = sorted(d.type.unique())
        grp_map = {n: i for i, n in enumerate(names)}
        grp = d.type.map(grp_map).to_numpy()
    else:
        grp = -np.ones(len(d), int)
    # for helios vc codes must be stable across the capacity file: caller passes vc map via extra
    out = pd.DataFrame({
        'jid': np.arange(len(d)), 'submit': d.submit.to_numpy(), 'dur': d.dur.to_numpy(),
        'ninst': d.ninst.to_numpy(), 'gpi': d.gpi.to_numpy(), 'treq': -1,
        'user': users, 'grp': grp,
        'state': d.state.isin(state_ok).astype(int).to_numpy(), 'orig_wait': d.orig_wait.to_numpy()})
    odir = f'{OUT}/{name}'
    os.makedirs(odir, exist_ok=True)
    out.to_csv(f'{odir}/jobs.csv', index=False, float_format='%.3f')
    pd.DataFrame({'nid': np.arange(n_nodes), 'type': 0, 'cap': NODE_GPUS * 100, 'tier': 0}).to_csv(
        f'{odir}/nodes.csv', index=False)
    # ---- meta
    tot = (out.ninst * out.gpi / 100).to_numpy()
    work = tot * 100 * out.dur.to_numpy()
    bins = {'1': tot == 1, '2-7': (tot >= 2) & (tot < 8), '8': tot == 8, '>8': tot > 8}
    # note fractional totals do not occur here (gpi multiple of 100)
    share_jobs = {k: float(v.mean()) for k, v in bins.items()}
    share_gpu_time = {k: float(work[v].sum() / work.sum()) for k, v in bins.items()}
    cap_centi = n_nodes * NODE_GPUS * 100
    span = float(out.submit.iloc[-1] - out.submit.iloc[0])
    half = out.submit >= span / 2
    load = float(work.sum() / (cap_centi * span))
    load_half = float(work[half.to_numpy()].sum() / (cap_centi * (span / 2)))
    meta = {
        'trace': name, 'source': source,
        'cleaning_rules': [
            'keep gpu_num > 0', 'drop non-terminated jobs (RUNNING/SUSPENDED) and invalid/missing timestamps '
            '(end<start or start<submit)', 'dur = end_time - start_time, drop dur <= 0',
            'lead-in cut (Helios only; see notes)', 'drop jobs that do not fit an empty cluster',
            'ninst = max(node_num,1); gpi = ceil(gpu_num/ninst)*100; treq=-1',
            'state=1 only for COMPLETED; everything else (FAILED, CANCELLED, TIMEOUT, NODE_FAIL, PREEMPTED) = 0',
            'rows sorted by submit (stable), jid = row index; user codes by first appearance'],
        'type_code_map': {'0': 'homogeneous 8-GPU node'},
        'grp_map': grp_map,
        'counts': cnt, 'notes': notes, 'node_gpus': NODE_GPUS, 'n_nodes': n_nodes,
        'cluster_gpu_total_source': int(total_gpus),
        'capacity_centi_gpus': cap_centi, 'capacity_gpus': n_nodes * NODE_GPUS,
        'time_origin_utc': str(t0), 'arrival_span_s': span, 'arrival_span_days': span / 86400,
        'last_end_offset_s': float((out.submit + out.dur).max()),
        'share_jobs_by_total_gpu_demand': share_jobs,
        'share_gpu_time_by_total_gpu_demand': share_gpu_time,
        'share_multi_node_jobs': float((out.ninst > 1).mean()),
        'share_multi_node_gpu_time': float(work[(out.ninst > 1).to_numpy()].sum() / work.sum()),
        'state_share': {'completed(1)': float((out.state == 1).mean()), 'other(0)': float((out.state == 0).mean())},
        'dur_s': q(out.dur), 'orig_wait_s': q(out.orig_wait),
        'natural_offered_load': load, 'natural_offered_load_second_half_of_span': load_half,
        'load_definition': 'sum(ninst*gpi*dur) / (n_nodes*800 * arrival span)',
    }
    meta.update(extra_meta)
    json.dump(meta, open(f'{odir}/meta.json', 'w'), indent=1)
    return out, meta, d


def check(name, n_nodes):
    odir = f'{OUT}/{name}'
    j = pd.read_csv(f'{odir}/jobs.csv')
    nd = pd.read_csv(f'{odir}/nodes.csv')
    assert list(j.columns) == ['jid', 'submit', 'dur', 'ninst', 'gpi', 'treq', 'user', 'grp', 'state', 'orig_wait']
    assert (j.jid == np.arange(len(j))).all() and (j.submit.diff().dropna() >= 0).all() and j.submit.iloc[0] == 0
    assert (j.dur > 0).all() and (j.ninst >= 1).all() and (j.gpi >= 1).all() and (j.gpi <= 800).all()
    assert (j.ninst <= len(nd)).all() and len(nd) == n_nodes and (nd.cap == 800).all()
    assert not j.isna().any().any()
    # the job-level feasibility on an empty cluster: ninst units each <= node cap
    open(f'{odir}/DONE', 'w').close()


def main():
    summary = {}
    for cl in ['Venus', 'Earth', 'Saturn', 'Uranus']:
        name = 'helios_' + cl.lower()
        df = pd.read_csv(f'{HEL}/{cl}/cluster_log.csv')
        gn = pd.read_csv(f'{HEL}/{cl}/cluster_gpu_number.csv')
        tot_mode = int(gn.total.value_counts().idxmax())
        first_date = pd.Timestamp(gn.date.min(), tz='UTC')
        vcs = sorted(set(df.vc.unique()) | set(c for c in gn.columns if c not in ('date', 'total')))
        extra = {'cluster_gpu_number_period': [str(gn.date.min()), str(gn.date.max())],
                 'cluster_gpu_total_mode_count': int((gn.total == tot_mode).sum()),
                 'cluster_gpu_total_min_max': [int(gn.total.min()), int(gn.total.max())],
                 'timestamps_note': 'Helios timestamps are naive local time, treated as UTC for offsets'}
        # NOTE: vc codes must be consistent with vc_capacity.csv -> map over union of names.
        df['vc'] = df['vc'].astype(str)
        out, meta, d = build(name, df, tot_mode, 'HeliosData (S-Lab-System-Group) %s' % cl, extra, 'vc',
                             cut_before=first_date)
        # rebuild grp with the union map (superset of used VCs)
        vmap = {n: i for i, n in enumerate(vcs)}
        out['grp'] = d.vc.map(vmap).to_numpy()
        out.to_csv(f'{OUT}/{name}/jobs.csv', index=False, float_format='%.3f')
        meta['grp_map'] = vmap
        json.dump(meta, open(f'{OUT}/{name}/meta.json', 'w'), indent=1)
        cap = pd.DataFrame({'grp': [vmap[v] for v in vcs], 'vc': vcs,
                            'gpus': [float(np.median(gn[v])) if v in gn.columns else 0.0 for v in vcs]})
        cap.to_csv(f'{OUT}/{name}/vc_capacity.csv', index=False)
        meta['vc_capacity_sum_of_medians'] = float(cap.gpus.sum())
        meta['vcs_in_jobs_not_in_capacity_table'] = [v for v in vcs if v not in gn.columns]
        json.dump(meta, open(f'{OUT}/{name}/meta.json', 'w'), indent=1)
        check(name, meta['n_nodes'])
        summary[name] = meta
    for cl in ['seren', 'kalos']:
        name = 'acme_' + cl
        df = pd.read_csv(f'{ACM}/trace_{cl}.csv')
        out, meta, d = build(name, df, ACME_GPUS[cl], 'AcmeTrace (InternLM) trace_%s.csv' % cl,
                             {'cluster_size_source': 'NSDI24 Acme paper (Hu et al.), Table 1 / text; not in AcmeTrace README',
                              'grp_note': 'grp = workload type column (Eval, SFT, Other, MLLM, Debug, Pretrain)',
                              'timestamps_note': 'parsed as tz-aware (Seren +08:00, Kalos +00:00) and converted to UTC',
                              'no_lead_in_cut': 'daily counts ramp up gradually; no isolated old jobs, so nothing cut'},
                             'type', cut_before=None)
        check(name, meta['n_nodes'])
        summary[name] = meta
    for k, m in summary.items():
        print(k, m['counts'], round(m['natural_offered_load'], 3))


if __name__ == '__main__':
    main()
