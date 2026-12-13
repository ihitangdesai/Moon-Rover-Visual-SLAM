"""Offline body-rate SO(3) integration. No bias, offset or mounting fit."""
import bisect
import numpy as np
from scipy.spatial.transform import Rotation as R


def integrate(times,rates,start,end,max_gap_ns=50_000_000,subdivisions=1):
    times=[int(t) for t in times];w=np.asarray(rates,float)
    if len(times)<2 or w.shape!=(len(times),3) or not np.isfinite(w).all():raise ValueError('Invalid gyro arrays')
    if any(b<=a for a,b in zip(times,times[1:])):raise ValueError('Gyro stamps must be unique and increasing')
    if end<=start or subdivisions<1:raise ValueError('Invalid integration interval')
    if start<times[0] or end>times[-1]:return None,dict(valid=False,reason='outside_sensor')
    knots=[int(start)]+[t for t in times if start<t<end]+[int(end)]
    lo=max(0,bisect.bisect_right(times,start)-1);hi=min(len(times)-1,bisect.bisect_left(times,end))
    gaps=np.diff(np.asarray(times[lo:hi+1],dtype=np.int64));gap=int(gaps.max()) if len(gaps) else 0
    meta=dict(valid=gap<=max_gap_ns,raw_inside_samples=sum(start<=t<=end for t in times),
        bracketing_samples=hi-lo+1,max_gap_ns=gap,lower_header_ns=times[lo],upper_header_ns=times[hi],
        start_bracket_ns=0 if start in times else times[lo+1]-times[lo],
        end_bracket_ns=0 if end in times else times[hi]-times[hi-1],subdivisions=subdivisions)
    if gap>max_gap_ns:return None,dict(meta,reason='sensor_gap')
    def value(t):
        j=bisect.bisect_left(times,t)
        if times[j]==t:return w[j]
        alpha=(t-times[j-1])/(times[j]-times[j-1]);return (1-alpha)*w[j-1]+alpha*w[j]
    result=R.identity()
    for a,b in zip(knots,knots[1:]):
        wa,wb=value(a),value(b);dt=(b-a)/1e9/subdivisions
        for k in range(subdivisions):
            average=wa+(wb-wa)*(k+.5)/subdivisions
            result=result*R.from_rotvec(average*dt)
    return result,meta
