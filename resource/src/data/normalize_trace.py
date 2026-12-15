"""Preserve every raw attempt/allocation; derive audited analysis subsets.

Job timestamps have no timezone. *_sec are naive wall-clock coordinates,
NOT Unix UTC. Possible Pacific fall-back ambiguity is excluded from primary
duration/gap metrics rather than silently assigning an offset.
"""
from pathlib import Path
from collections import Counter
import json
import numpy as np
import pandas as pd
from interval_metrics import overlap_flags

ROOT=Path(__file__).resolve().parents[2]/'data'
RAW=ROOT/'raw'/'philly'/'ex'/'trace-data'
OUT=ROOT/'raw'/'philly'/'tables'
DST_BEGIN=pd.Timestamp('2017-11-05 01:00:00').value/1e9
DST_END=pd.Timestamp('2017-11-05 02:00:00').value/1e9

def parse(series):
    return pd.to_datetime(series,format='%Y-%m-%d %H:%M:%S',errors='coerce')

def seconds(series):
    # pandas 3 defaults to microsecond storage; explicitly request seconds.
    return series.astype('datetime64[s]').astype('int64').astype(float).where(series.notna(),np.nan)

def dst_sensitive(start,end):
    return (start < DST_END) & (end > DST_BEGIN)

def main():
    OUT.mkdir(exist_ok=True)
    data=json.loads((RAW/'cluster_job_log').read_text())
    machines=pd.read_csv(RAW/'cluster_machine_list',skipinitialspace=True)
    machines.columns=['machine_id','gpu_count','gpu_memory']
    machines['gpu_memory']=machines['gpu_memory'].str.strip()
    capacities=dict(zip(machines.machine_id,machines.gpu_count))
    machines.to_csv(OUT/'machines.csv',index=False)
    jobs, attempts, allocs=[],[],[]
    audit=Counter(raw_jobs=len(data),raw_attempts=0,raw_allocation_rows=0)
    for ji,job in enumerate(data):
        base=dict(job_row=ji,job_id=job['jobid'],virtual_cluster=job['vc'],
                  submission_time=job['submitted_time'],status=job['status'])
        counts=[]
        for ai,attempt in enumerate(job['attempts']):
            audit['raw_attempts']+=1
            pairs=[(detail['ip'],gpu) for detail in attempt.get('detail',[]) for gpu in detail.get('gpus',[])]
            count=len(set(pairs)); counts.append(count)
            row=dict(base,attempt_id=f'{ji}:{ai}',attempt_index=ai,
                start_time=attempt.get('start_time'),end_time=attempt.get('end_time'),
                allocated_gpu_count=count,requested_or_allocated_gpu_count=count,
                gpu_count_kind='observed_allocation_not_request',
                machine_count=len(set(x[0] for x in pairs)),raw_detail_gpu_count=len(pairs),
                duplicate_detail_count=len(pairs)-count)
            attempts.append(row)
            seen=set()
            for machine,gpu in pairs:
                idx=int(gpu[3:]) if isinstance(gpu,str) and gpu.startswith('gpu') and gpu[3:].isdigit() else -1
                allocs.append(dict(attempt_id=row['attempt_id'],machine_id=machine,gpu_id=gpu,
                    duplicate_detail=(machine,gpu) in seen,
                    known_gpu=machine in capacities and 0<=idx<8,
                    inventory_match=machine in capacities and 0<=idx<capacities[machine]))
                seen.add((machine,gpu)); audit['raw_allocation_rows']+=1
        jobs.append(dict(base,attempt_count=len(job['attempts']),
            first_start_time=job['attempts'][0].get('start_time') if counts else None,
            first_allocated_gpu_count=counts[0] if counts else None,
            all_attempts_single_gpu=bool(counts) and all(n==1 for n in counts),
            gpu_count_varies=len(set(counts))>1))
    jobs=pd.DataFrame(jobs); attempts=pd.DataFrame(attempts)
    for frame in (jobs,attempts):
        frame['submission_sec']=seconds(parse(frame.submission_time))
    for stem in ('start','end'):
        attempts[stem+'_sec']=seconds(parse(attempts[stem+'_time']))
    attempts['duration']=attempts.end_sec-attempts.start_sec
    attempts['missing_start']=attempts.start_sec.isna()
    attempts['missing_end']=attempts.end_sec.isna()
    attempts['negative_duration']=attempts.duration<0
    attempts['zero_duration']=attempts.duration==0
    attempts['dst_sensitive']=dst_sensitive(attempts.start_sec,attempts.end_sec)
    attempts['start_before_submission']=attempts.start_sec<attempts.submission_sec
    attempts['valid_positive_interval']=attempts.duration.gt(0)
    attempts['primary_duration_eligible']=attempts.valid_positive_interval & ~attempts.dst_sensitive
    # Job-level classification never changes the observed individual attempts.
    attempts=attempts.merge(jobs[['job_row','all_attempts_single_gpu','attempt_count','gpu_count_varies']],on='job_row',validate='many_to_one')
    jobs['first_start_sec']=seconds(parse(jobs.first_start_time))
    jobs['initial_wait']=jobs.first_start_sec-jobs.submission_sec
    jobs['initial_wait_dst_sensitive']=dst_sensitive(jobs.submission_sec,jobs.first_start_sec)
    allocations=pd.DataFrame(allocs).merge(attempts,on='attempt_id',validate='many_to_one')
    allocations['gpu_key']=allocations.machine_id+'/'+allocations.gpu_id
    timeline=allocations[allocations.valid_positive_interval & allocations.known_gpu & ~allocations.duplicate_detail].copy()
    timeline=timeline.sort_values(['gpu_key','start_sec','end_sec','attempt_id']).reset_index(drop=True)
    timeline['overlap_flag']=False
    for gpu,idx in timeline.groupby('gpu_key',sort=False).groups.items():
        group=timeline.loc[idx]
        timeline.loc[idx,'overlap_flag']=overlap_flags(group.start_sec.to_numpy(),group.end_sec.to_numpy())
    # Missing endpoints block potential apparent gaps conservatively. No guessed completion.
    censor=allocations[allocations.known_gpu & ~allocations.duplicate_detail & (allocations.missing_start|allocations.missing_end)]
    censored_by_gpu={key:g for key,g in censor.groupby('gpu_key',sort=False)}
    gaps=[]
    for key,g in timeline.groupby('gpu_key',sort=False):
        records=list(g.itertuples(index=False))
        uncertain=censored_by_gpu.get(key)
        for prev,nxt in zip(records[:-1],records[1:]):
            gap=nxt.start_sec-prev.end_sec
            if gap<0:
                audit['adjacent_negative_gaps']+=1
                continue
            audit['adjacent_nonnegative_gaps']+=1
            if prev.overlap_flag or nxt.overlap_flag:
                audit['gap_excluded_overlap_endpoint']+=1; continue
            if dst_sensitive(prev.end_sec,nxt.start_sec) or prev.dst_sensitive or nxt.dst_sensitive:
                audit['gap_excluded_possible_dst']+=1; continue
            blocked=False
            if uncertain is not None:
                lo=uncertain.start_sec.fillna(-np.inf).to_numpy()
                hi=uncertain.end_sec.fillna(np.inf).to_numpy()
                blocked=bool(np.any((lo<nxt.start_sec)&(hi>prev.end_sec)))
            if blocked:
                audit['gap_missing_endpoint_uncertainty']+=1
            gaps.append(dict(gpu_key=key,machine_id=prev.machine_id,gpu_id=prev.gpu_id,
                prev_attempt_id=prev.attempt_id,next_attempt_id=nxt.attempt_id,
                prev_job_id=prev.job_id,next_job_id=nxt.job_id,
                prev_virtual_cluster=prev.virtual_cluster,next_virtual_cluster=nxt.virtual_cluster,
                prev_start=prev.start_sec,prev_end=prev.end_sec,next_start=nxt.start_sec,
                next_end=nxt.end_sec,gap=gap,prev_duration=prev.duration,
                normalized_gap=gap/prev.duration,
                prev_gpu_count=prev.allocated_gpu_count,next_gpu_count=nxt.allocated_gpu_count,
                prev_status=prev.status,next_status=nxt.status,
                missing_endpoint_uncertainty=blocked,
                inventory_match=prev.inventory_match and nxt.inventory_match))
    gaps=pd.DataFrame(gaps)
    audit.update(raw_unique_job_ids=jobs.job_id.nunique(),raw_unique_vcs=jobs.virtual_cluster.nunique(),
        jobs_no_attempts=int((jobs.attempt_count==0).sum()),jobs_multiple_attempts=int((jobs.attempt_count>1).sum()),
        jobs_gpu_count_varies=int(jobs.gpu_count_varies.sum()),
        attempts_missing_start=int(attempts.missing_start.sum()),attempts_missing_end=int(attempts.missing_end.sum()),
        attempts_negative_duration=int(attempts.negative_duration.sum()),attempts_zero_duration=int(attempts.zero_duration.sum()),
        attempts_start_before_submission=int(attempts.start_before_submission.sum()),
        attempts_positive_duration=int(attempts.valid_positive_interval.sum()),
        attempts_possible_dst=int((attempts.valid_positive_interval & attempts.dst_sensitive).sum()),
        attempts_primary_duration=int(attempts.primary_duration_eligible.sum()),
        attempts_no_gpu_detail=int((attempts.allocated_gpu_count==0).sum()),
        allocation_duplicate_detail=int(allocations.duplicate_detail.sum()),
        allocation_unknown_gpu=int((~allocations.known_gpu).sum()),
        allocation_inventory_mismatch=int((~allocations.inventory_match).sum()),
        timeline_positive_allocation_rows=len(timeline),timeline_overlap_rows=int(timeline.overlap_flag.sum()),
        timeline_gpus=timeline.gpu_key.nunique(),timeline_machines=timeline.machine_id.nunique(),
        machine_list_machines=len(machines),machine_list_gpus=int(machines.gpu_count.sum()),
        known_endpoint_gaps=len(gaps),primary_gaps=int((~gaps.missing_endpoint_uncertainty).sum()))
    summary=dict(counts=dict(audit),status=jobs.status.value_counts().to_dict(),
        submission_min=jobs.submission_time.min(),submission_max=jobs.submission_time.max(),
        start_min=str(parse(attempts.start_time).min()),start_max=str(parse(attempts.start_time).max()),
        end_min=str(parse(attempts.end_time).min()),end_max=str(parse(attempts.end_time).max()),
        time_basis='naive wall-clock coordinates; job timestamp timezone not documented',
        dst_exclusion='Intervals intersecting 2017-11-05 01:00-02:00 wall time; possible Pacific fall-back sensitivity',
        machine_types=machines.groupby(['gpu_count','gpu_memory']).size().reset_index(name='machines').to_dict('records'))
    for name,frame in [('jobs',jobs),('attempts_all',attempts),('allocations_all',allocations),('allocations_timeline',timeline),('gaps_all_known',gaps),('gaps',gaps[~gaps.missing_endpoint_uncertainty])]:
        frame.to_parquet(OUT/(name+'.parquet'),index=False)
    attempts[attempts.primary_duration_eligible].to_parquet(OUT/'attempts_clean.parquet',index=False)
    jobs[(jobs.attempt_count==1)&jobs.all_attempts_single_gpu&(jobs.status=='Pass')].merge(
        attempts[attempts.primary_duration_eligible][['job_row','duration']],on='job_row',how='inner').to_parquet(OUT/'model_single_gpu_jobs.parquet',index=False)
    attempts[~attempts.primary_duration_eligible|attempts.start_before_submission].to_csv(OUT/'attempt_anomalies.csv',index=False)
    timeline[timeline.overlap_flag].to_parquet(OUT/'overlapping_allocations.parquet',index=False)
    (OUT/'schema_audit.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': main()
