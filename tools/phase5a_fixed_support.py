"""Same measured point pairs in both directions; synthetic identity truth checks."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tests.test_phase5a_diagnostics import fixture,fit,costs
from tools.run_local_mapping import encode


def magnitude(T):return dict(rotation_deg=float(np.degrees(Rotation.from_matrix(T[:3,:3]).magnitude())),translation_m=float(np.linalg.norm(T[:3,3])))


def main():
    p=argparse.ArgumentParser();p.add_argument('--experiments',required=True);p.add_argument('--captures',required=True);p.add_argument('--result-name',default='fixed_support_results.json');a=p.parse_args();out=Path(a.experiments);result={'synthetic':{},'fixed_support':{}}
    for name,noise in [('exact',0.),('right_vertical_correlated_0.4px',.4),('right_vertical_independent_sigma0.2px',np.random.default_rng(91).normal(0,.2,100))]:
        core,x,l,r=fixture(noise);D=fit(core,x,l);repeat=fit(core,x,l)
        result['synthetic'][name]=dict(**magnitude(D),identity_left_right_mse_px2=costs(core,x,l,r,np.eye(4)),fit_left_right_mse_px2=costs(core,x,l,r,D),deterministic_repeat_max_difference=float(np.max(abs(D-repeat))),true_motion='identity',point_count=len(x))
    for name,start in [('new_low_motion',13),('new_strong_turn',797)]:
        rows=[]
        for i in range(start,start+8):
            r=json.loads((Path(a.captures)/name/f'{i:04d}.json').read_text());tracks=r['mapping_tracks'];x=np.array([t['source_point'] for t in tracks]);y=np.array([t['target_point'] for t in tracks]);u=np.array([t['source_pixels'][0] for t in tracks]);v=np.array([t['target_pixels'][0] for t in tracks]);F,fs=fit(core,x,v,True);B,bs=fit(core,y,u,True)
            xr=np.c_[(u-512)/610.17784*x[:,2,None],x[:,2]];yr=np.c_[(v-512)/610.17784*y[:,2,None],y[:,2]];Fr=fit(core,xr,v);Br=fit(core,yr,u)
            rows.append(dict(index=i,points=len(x),forward_inliers=fs['num_inliers'],reverse_inliers=bs['num_inliers'],common_inliers=len(set(fs['inlier_indices'])&set(bs['inlier_indices'])),forward=F,reverse=B,closure=magnitude(F@B),bearing_counterfactual_closure=magnitude(Fr@Br)))
        result['fixed_support'][name]=rows
    with (out/a.result_name).open('x') as f:json.dump(result,f,default=encode,indent=2,allow_nan=False)


if __name__=='__main__':main()
