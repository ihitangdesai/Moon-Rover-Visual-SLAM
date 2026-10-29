"""Diagnostic measurement substitutions, never installed in the frozen frontend."""
import argparse,json,sys
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.slam_core import ImprovedVisualSLAM
from tools.run_local_mapping import encode
from tools.analyze_frontend_capture import rotation_stats


def main():
    p=argparse.ArgumentParser();p.add_argument('--experiments',required=True);p.add_argument('--captures',required=True);a=p.parse_args();out=Path(a.experiments);K=dict(C=np.zeros(3),A=np.array([0.,0.,1.]),H=np.array([610.17784,0,512.]),V=np.array([0,610.17784,512.]));core=ImprovedVisualSLAM(K,dict(K,C=np.array([310.,0,0])),output_dir=out/'pnp_controls',triangulation_backend='manual');cv2.setNumThreads(1)
    def fit(x,uv):
        np.random.seed(42);cv2.setRNGSeed(42);t,R,s=core.estimate_pose_change_pnp(x*1000,[dict(kp_t1_pt=p) for p in uv],[])
        s.pop('inlier_indices',None);return dict(status=s['status'],summary=s,rotation=R,translation=t,angle_deg=float(np.degrees(Rotation.from_matrix(R).magnitude())),translation_m=float(np.linalg.norm(t)))
    results={}
    for label in ['static','moving']:
        z=np.load(out/(label+'_zero')/'measurements.npz');x=z['pnp_object_m'];u=z['pnp_source_uv'];v=z['pnp_target_uv'];exact=np.linalg.norm(u-v,axis=1)<1e-9;projected=x[:,:2]/x[:,2,None]*610.17784+512;anchored=np.c_[(u-512)/610.17784*x[:,2,None],x[:,2]]
        results[label+'_zero']=dict(count=len(x),exact_temporal=int(exact.sum()),full_refit=fit(x,v),exact_temporal_only=fit(x[exact],v[exact]),measured_left_self=fit(x,u),projected_self=fit(x,projected),left_bearing_anchored=fit(anchored,v),
            self_residual_mean_px=np.mean(u-projected,axis=0).tolist())
    refits=[];anchored=[];self_bias=[]
    for i in range(13,21):
        r=json.loads((Path(a.captures)/'new_low_motion'/f'{i:04d}.json').read_text());t=r['mapping_tracks'];x=np.array([v['source_point'] for v in t]);u=np.array([v['source_pixels'][0] for v in t]);v=np.array([v['target_pixels'][0] for v in t]);ray=np.c_[(u-512)/610.17784*x[:,2,None],x[:,2]]
        refits.append(fit(x,v));anchored.append(fit(ray,v));self_bias.append(fit(x,u))
    results['real_static_same_accepted_support']=dict(original_refit=refits,bearing_diagnostic=anchored,self_bias=self_bias,
        original_rotation_stats=rotation_stats([r['rotation'] for r in refits]),bearing_rotation_stats=rotation_stats([r['rotation'] for r in anchored]),
        caution='Uses saved accepted subset; fresh fixed solver seed per pair. Bearing substitution is a diagnostic, not a validated correction or known physical truth.')
    with (out/'pnp_control_results.json').open('x') as f:json.dump(results,f,default=encode,indent=2,allow_nan=False)


if __name__=='__main__':main()
