"""Paired winner audit. Python >=3.10, standard library only.
Use 'python verify.py' from the repository root to check the stopped streams.
For other studies, call audit() once per fixed case with the same d and budget.
Each pair contains two waits on the same weight, constant first, tree second.
Call on fresh independent streams, never choose the distribution on these draws.
"""
from fractions import Fraction
from math import isfinite



def budget(d,epsilon="0.05",alpha="0.05",fixed=False):
    """Smallest integer m using exact binomial powers. For fixed=True the
    candidate for each scenario must be chosen before sampling."""
    e,a=Fraction(str(epsilon)),Fraction(str(alpha))
    if not isinstance(d,int) or d<1 or not 0<e<Fraction(1,2) or not 0<a<1:raise ValueError('invalid d, epsilon or alpha')
    def fails(m):
        p=(1-e)**m+(0 if fixed else e**m)
        return (1-p)**d < 1-a
    lo,hi=(0,1) if fixed else (1,2)
    while fails(hi):lo,hi=hi,2*hi
    while hi-lo>1:
        mid=(lo+hi)//2
        if fails(mid):lo=mid
        else:hi=mid
    return hi
def winner(c,t):
    if not (isfinite(c) and isfinite(t) and min(c,t)>=0):raise ValueError('Invalid mean')
    if c<t:return 'fixed'
    if c>t:return 'tree'
    return 'tie'
def audit(stream,m,candidate=None,seek_opposite=True):
    """Return decision and number consumed. A truncated unanimous stream cannot pass.
    If seek_opposite, keep sampling after a tie but never certify on a tie."""
    if candidate not in (None,'fixed','tree') or type(m)!=int or m<1:raise ValueError()
    seen=set()
    for i,(c,t) in enumerate(stream,1):
        label=winner(c,t)
        seen.add(label)
        if candidate and label!=candidate:return 'reject',i
        if 'fixed' in seen and 'tree' in seen:return 'mixed',i
        if label=='tie' and not seek_opposite:return 'tie',i
        if i==m:return ('tie' if 'tie' in seen else label),i
    raise ValueError('insufficient draws for verdict')
