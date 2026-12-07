"""Offline scalar SO(3) diagnostics, no estimator inputs or fitted calibration."""
import bisect
import numpy as np
from scipy.spatial.transform import Rotation


def normalized_xyzw(q):
    q=np.asarray(q,dtype=float)
    if q.shape[-1]!=4 or not np.isfinite(q).all():raise ValueError('Invalid quaternion')
    n=np.linalg.norm(q,axis=-1,keepdims=True)
    if np.any(n<1e-12):raise ValueError('Zero quaternion')
    return q/n


def interpolate(times,quaternions,query,max_gap_ns=100_000_000):
    """Integer bracketing before fractional arithmetic; never epoch-float subtraction."""
    j=bisect.bisect_left(times,int(query))
    if j<len(times) and times[j]==query:
        return Rotation.from_quat(normalized_xyzw(quaternions[j])),dict(lower=j,upper=j,gap_ns=0,fraction=0.)
    if j==0 or j==len(times):return None,dict(reason='outside_gt')
    a,b=times[j-1],times[j];gap=b-a
    meta=dict(lower=j-1,upper=j,gap_ns=gap,fraction=(int(query)-a)/gap)
    if gap<=0 or gap>max_gap_ns:return None,dict(meta,reason='bracket_too_wide')
    q0,q1=normalized_xyzw(np.asarray([quaternions[j-1],quaternions[j]]))
    # Lie-group geodesic equals shortest-arc quaternion SLERP, including antipodal storage.
    r0,r1=Rotation.from_quat(q0),Rotation.from_quat(q1)
    return r0*Rotation.from_rotvec((r0.inv()*r1).as_rotvec()*meta['fraction']),meta


def angle(a,b):return float(np.degrees((a.inv()*b).magnitude()))


def metrics(vo,reference):
    a,b=np.asarray(vo,dtype=float),np.asarray(reference,dtype=float)
    if a.ndim!=1 or a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Metrics require equal finite one-dimensional paired populations')
    e=a-b
    return dict(count=len(a),mae_deg=float(np.mean(abs(e))),rmse_deg=float(np.sqrt(np.mean(e*e))),
        mean_signed_difference_deg=float(e.mean()),vo_accumulated_deg=float(a.sum()),reference_accumulated_deg=float(b.sum())) if len(a) else dict(count=0)
