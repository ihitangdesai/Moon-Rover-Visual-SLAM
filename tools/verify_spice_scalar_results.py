"""Independent saved-result cross-check: explicit quaternion SLERP and trace angles."""
import argparse,csv,json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    p=argparse.ArgumentParser()
    for k in ('dataset','analysis','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    gt=list(csv.DictReader((Path(a.dataset)/'manifests/final_audit_20261030/verified_raw_gt.csv').open()))
    by_id={int(r['raw_record']):r for r in gt}
    rows=list(csv.DictReader((Path(a.analysis)/'rotation_pairs_all_shifts.csv').open()))
    errors=[];trace_errors=[];quatnorm=[]
    def at(row,prefix):
        lo,hi=[by_id[int(row[prefix+'_'+key+'_raw_record'])] for key in ('lower','upper')]
        q0,q1=[np.array([float(r[k]) for k in ('qx','qy','qz','qw')]) for r in (lo,hi)]
        q0/=np.linalg.norm(q0);q1/=np.linalg.norm(q1)
        t=int(row['query_'+prefix+'_ns']);t0,t1=int(lo['header_ns']),int(hi['header_ns'])
        f=(t-t0)/(t1-t0) if t1!=t0 else 0
        dot=np.dot(q0,q1)
        if dot<0:q1=-q1;dot=-dot
        if dot>1-1e-12:q=(1-f)*q0+f*q1
        else:
            theta=np.arccos(np.clip(dot,-1,1));q=(np.sin((1-f)*theta)*q0+np.sin(f*theta)*q1)/np.sin(theta)
        return q/np.linalg.norm(q)
    for row in rows:
        if row['evaluable']!='True':continue
        q0,q1=at(row,'source'),at(row,'target')
        theta=np.degrees(2*np.arccos(np.clip(abs(np.dot(q0,q1)),0,1)))
        matrix=R.from_quat(q0).as_matrix().T@R.from_quat(q1).as_matrix()
        traced=np.degrees(np.arccos(np.clip((np.trace(matrix)-1)/2,-1,1)))
        errors.append(abs(theta-float(row['marker_angle_deg'])));trace_errors.append(abs(theta-traced))
    # Explicit spherical interpolation; linear limit only at floating-point coincidence.
    assert max(errors)<1e-5 and max(trace_errors)<1e-6
    nominal=[r for r in rows if r['shift_ms']=='0']
    lo=min(int(r['source_lower_raw_record']) for r in nominal);hi=max(int(r['target_upper_raw_record']) for r in nominal)
    local=[r for r in gt if lo<=int(r['raw_record'])<=hi]
    rr=R.from_quat([[float(r[k]) for k in ('qx','qy','qz','qw')] for r in local])
    increments=(rr[:-1].inv()*rr[1:]).magnitude()*180/np.pi
    report=dict(evaluable_shifted_pairs_checked=len(errors),max_independent_slerp_angle_difference_deg=max(errors),
        max_trace_vs_quaternion_angle_difference_deg=max(trace_errors),
        raw_marker_bracketing_samples=len(local),raw_marker_adjacent_angle_max_deg=float(max(increments)),
        raw_marker_adjacent_angle_median_deg=float(np.median(increments)),
        raw_record_range=[lo,hi],no_new_vo=True,no_offset_fitted=True)
    out.write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
