"""Small, explicit interval primitives. Intervals are half-open [start, end)."""
import numpy as np

def merge_intervals(intervals):
    out = []
    for start, end in sorted(intervals):
        if not np.isfinite(start) or not np.isfinite(end) or end <= start:
            continue
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out

def union_length(intervals):
    return sum(end-start for start,end in merge_intervals(intervals))

def intersect_length(start, end, merged):
    return sum(max(0, min(end,b)-max(start,a)) for a,b in merged if a < end and b > start)

def backlog_at(starts, ends, times):
    return np.searchsorted(np.sort(starts), times, side='right') - np.searchsorted(np.sort(ends), times, side='right')

def overlap_flags(starts, ends):
    """Input sorted by start. Flag every interval intersecting any other."""
    starts, ends = np.asarray(starts), np.asarray(ends)
    if not len(starts):
        return np.array([],dtype=bool)
    left = np.r_[-np.inf, np.maximum.accumulate(ends)[:-1]] > starts
    right = ends > np.r_[starts[1:], np.inf]
    return left | right

def circular_distance(values, offset, period):
    rem = (np.asarray(values)-offset) % period
    return np.minimum(rem,period-rem)
