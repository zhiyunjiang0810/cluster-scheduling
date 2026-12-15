#!/usr/bin/env python3
"""Build data/unified/philly from the Philly trace.
Run: python3 -I src/data/philly_build.py"""
import json, math, os, re
import numpy as np, pandas as pd

ROOT = '.'
PQ = './data/raw/philly/tables/'
RAW = f'{ROOT}/data/raw/philly/ex/trace-data/'
OUT = f'{ROOT}/data/unified/philly/'
os.makedirs(OUT, exist_ok=True)
if os.path.exists(OUT + 'DONE'):
    os.remove(OUT + 'DONE')

jobs = pd.read_parquet(PQ + 'jobs.parquet')
att = pd.read_parquet(PQ + 'attempts_all.parquet')
cnt = {'jobs_in_parquet': len(jobs), 'attempts_in_parquet': len(att)}

# users and machines from the original trace
have_users = have_machines = False
user_of = {}
if os.path.exists(RAW + 'cluster_job_log'):
    for r in json.load(open(RAW + 'cluster_job_log')):
        user_of[r['jobid']] = r.get('user')
    have_users = True
ml = None
if os.path.exists(RAW + 'cluster_machine_list'):
    ml = pd.read_csv(RAW + 'cluster_machine_list', skipinitialspace=True)
    ml.columns = ['machine', 'gpus', 'mem']
    ml['mem_gb'] = ml.mem.str.extract(r'(\d+)').astype(int)
    have_machines = True

# valid attempts
v = att[att.valid_positive_interval].sort_values(['job_id', 'attempt_index'])
cnt['attempts_valid'] = len(v)
g = v.groupby('job_id', sort=False)
first = g.first()
agg = pd.DataFrame({'dur': g.duration.sum(), 'n_valid': g.size(),
                    'ngpu_distinct': g.allocated_gpu_count.nunique()})
d = jobs.set_index('job_id').join(first[['start_sec', 'allocated_gpu_count', 'machine_count']], how='left').join(agg)
d['job_row'] = jobs.set_index('job_id').job_row
cnt['after_no_valid_attempt_drop'] = int(d.dur.notna().sum())
cnt['dropped_no_valid_attempt'] = int(d.dur.isna().sum())
d = d[d.dur.notna() & (d.dur > 0)].copy()
d['mc'] = d.machine_count.clip(lower=1).astype(int)
zero = d.allocated_gpu_count <= 0
cnt['dropped_zero_gpu'] = int(zero.sum())
d = d[~zero].copy()
cnt['after_zero_gpu_drop'] = len(d)
d['ninst'] = d.mc
d['gpi'] = (np.ceil(d.allocated_gpu_count / d.mc) * 100).astype(int)
cnt['jobs_changing_gpu_count_between_valid_attempts'] = int((d.ngpu_distinct > 1).sum())
cnt['jobs_gpu_count_varies_flag_any_attempt_parquet'] = int(d.gpu_count_varies.sum()) if 'gpu_count_varies' in d else None
d['orig_wait'] = (d.start_sec - d.submission_sec).clip(lower=0)

# nodes
if have_machines:
    ml = ml.sort_values('machine', key=lambda s: s.str[1:].astype(int)).reset_index(drop=True)
    mems = sorted(ml.mem_gb.unique())
    tier = {m: i for i, m in enumerate(mems)}
    nodes = pd.DataFrame({'nid': range(len(ml)), 'type': ml.mem_gb.map(tier), 'cap': ml.gpus * 100})
    nodes['tier'] = nodes['type']
    typemap = {int(tier[m]): f'{m}GB GPU memory' for m in mems}
    cap_nodes = nodes.cap.values
else:
    # fallback: homogeneous 8-GPU nodes, 1.1 x peak concurrent allocated GPUs
    ev = pd.concat([pd.DataFrame({'t': v.start_sec, 'x': v.allocated_gpu_count}),
                    pd.DataFrame({'t': v.end_sec, 'x': -v.allocated_gpu_count})]).sort_values(['t', 'x'])
    peak = ev.x.cumsum().max()
    nn = int(math.ceil(1.1 * peak / 8))
    nodes = pd.DataFrame({'nid': range(nn), 'type': 0, 'cap': 800, 'tier': 0})
    typemap = {0: 'homogeneous 8-GPU'}
    cap_nodes = nodes.cap.values
C = int(nodes.cap.sum())

# feasibility on empty cluster: units must pack into nodes
def slots(gpi):
    return int((cap_nodes // gpi).sum())
sl = {int(x): slots(int(x)) for x in d.gpi.unique()}
infeas = d.ninst > d.gpi.map(sl)
cnt['dropped_infeasible'] = int(infeas.sum())
infeas_detail = d[infeas].groupby(['ninst', 'gpi']).size().reset_index(name='n').to_dict('records')
d = d[~infeas].copy()
cnt['final'] = len(d)

# codes, ordering
d['user'] = (d.index.map(lambda j: user_of.get(j)) if have_users else -1)
if have_users:
    d['user'] = pd.factorize(d.user.fillna('NA'), sort=True)[0]
d['grp'] = pd.factorize(d.virtual_cluster, sort=True)[0]
d['state'] = (d.status == 'Pass').astype(int)
d['treq'] = -1
t0 = d.submission_sec.min()
d['submit'] = d.submission_sec - t0
d = d.sort_values(['submit', 'job_row'], kind='mergesort').reset_index()
d['jid'] = range(len(d))
cols = ['jid', 'submit', 'dur', 'ninst', 'gpi', 'treq', 'user', 'grp', 'state', 'orig_wait']
d[cols].to_csv(OUT + 'jobs.csv', index=False)
nodes.to_csv(OUT + 'nodes.csv', index=False)

# meta
tot = (d.ninst * d.gpi).values
work = tot * d.dur.values
bins = {'1': tot == 100, '2-7': (tot >= 200) & (tot <= 700), '8': tot == 800, '>8': tot > 800}
def q(s):
    return {'median': float(s.median()), 'mean': float(s.mean()), 'p99': float(s.quantile(.99))}
span = float(d.submit.max() - d.submit.min())
meta = {
    'trace': 'philly', 'source': 'Microsoft Philly DL cluster trace (msr-fiddle/philly-traces, trace-data.tar.gz, LFS sha256 2037ccf6...); parsed tables jobs.parquet/attempts_all.parquet; users from cluster_job_log; machines from cluster_machine_list',
    'machine_list_obtained': have_machines, 'users_obtained': have_users,
    'cleaning_rules': [
        'valid attempt = valid_positive_interval flag (positive interval, start and end present)',
        'dur = sum of durations of valid attempts; drop jobs with no valid attempt',
        'ninst = max(1, machine_count) and gpi = ceil(allocated_gpu_count/machine_count)*100, both from the first valid attempt; drop jobs with zero GPUs there',
        'state = 1 iff status == Pass; grp = virtual-cluster code; treq = -1; user = code of hashed user',
        'orig_wait = max(0, start of first valid attempt - submission)',
        'drop jobs whose ninst units cannot be packed on the empty cluster (units must fit in one node)',
        'submit = seconds since first kept job; submission times as parsed (local-time strings, DST-naive)'],
    'type_code_map': typemap, 'counts': cnt, 'infeasible_ninst_gpi_groups': infeas_detail,
    'share_dropped_of_parquet_jobs': {k: cnt[k] / cnt['jobs_in_parquet'] for k in ['dropped_no_valid_attempt', 'dropped_zero_gpu', 'dropped_infeasible']},
    'time_span_sec': span, 'time_span_days': span / 86400,
    'last_job_end_sec': float((d.submit + d.orig_wait + d.dur).max()),
    'nodes': {'n_nodes': len(nodes), 'by_cap_type': nodes.groupby(['cap', 'type']).size().rename('n').reset_index().to_dict('records')},
    'total_capacity_centi_gpu': C, 'total_gpus': C / 100,
    'demand_share_jobs': {k: float(m.mean()) for k, m in bins.items()},
    'demand_share_gpu_time': {k: float(work[m].sum() / work.sum()) for k, m in bins.items()},
    'share_multi_machine_jobs': float((d.ninst > 1).mean()),
    'state_shares': {'completed(1)': float((d.state == 1).mean()), 'other(0)': float((d.state == 0).mean()),
                     'by_status': (d.status.value_counts(normalize=True)).to_dict()},
    'share_jobs_more_than_one_attempt_recorded': float((d.attempt_count > 1).mean()),
    'share_jobs_more_than_one_valid_attempt': float((d.n_valid > 1).mean()),
    'dur': q(d.dur), 'orig_wait': q(d.orig_wait),
    'natural_offered_load': float(work.sum() / (C * span)),
    'notes': ['gpi derives from allocated (not requested) GPUs; the trace has no request field',
              'a few jobs have very long dur because dur sums all valid attempts, including idle retries',
              'the 2-GPU 12GB machines (tier 0) cannot host jobs with gpi > 200; type is not constrained by treq=-1']}
json.dump(meta, open(OUT + 'meta.json', 'w'), indent=1)

# checks
j = pd.read_csv(OUT + 'jobs.csv')
assert list(j.columns) == cols and (j.jid == range(len(j))).all()
assert j.submit.is_monotonic_increasing and (j.dur > 0).all() and (j.ninst >= 1).all() and (j.gpi >= 1).all()
assert (j.ninst > j.gpi.map(sl)).sum() == 0
open(OUT + 'DONE', 'w').close()
print(json.dumps({k: meta[k] for k in ['counts', 'time_span_days', 'total_gpus', 'natural_offered_load', 'dur', 'orig_wait']}, indent=1))
