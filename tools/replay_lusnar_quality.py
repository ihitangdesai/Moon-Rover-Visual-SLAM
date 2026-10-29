"""Frozen B/E replay with pre-update landmark-age and depth diagnostics.

Depth and GT are never supplied to either estimator. Measurements are analyzed
after the frozen update calls; matched prospective predictions precede them.
"""
import argparse,csv,json,sys,time
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.local_mapping import LocalMap,StereoRig,StereoTrack
from visual_slam.local_ba import LocalBundleAdjuster
from tools.compare_local_stability import policy_config
from tools.diagnose_mapping_predictions import prior_associations
from tools.analyze_frontend_capture import read_airsim_pfm,depth_at,quantiles,coverage
from tools.run_local_mapping import encode


def main():
    p=argparse.ArgumentParser();p.add_argument('--captures',nargs='+',required=True);p.add_argument('--intervals',nargs='+',required=True);p.add_argument('--dataset',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1);np.random.seed(42)
    K=np.array([[610.17784,0,512],[0,610.17784,512],[0,0,1.]]);E=np.eye(4);E[0,3]=.31;rig=StereoRig(K,K,E);report={}
    for root in a.captures:
        for folder in sorted(Path(root).iterdir()):
            if folder.name not in a.intervals or not (folder/'summary.json').exists():continue
            maps={};rows=[];details=[];states=[]
            for f in sorted(folder.glob('[0-9]*.json')):
                r=json.loads(f.read_text());info=r['frame_info'];source=info['frame_t_number'];target=info['frame_t1_number']
                if not r['success']:maps={};continue
                for k in ['phase4a','phase4c']:
                    if k not in maps or maps[k].last_image_id!=source:maps[k]=LocalMap(rig,r['segment_id'],policy_config(k))
                tracks=[StereoTrack(**{k:np.array(v) if isinstance(v,list) else v for k,v in t.items()}) for t in r['mapping_tracks']];D=np.array(r['vo_increment'])
                association={k:prior_associations(m,tracks) for k,m in maps.items()};common=sorted(set(association['phase4a'])&set(association['phase4c']))
                for i in common:
                    t=tracks[i];row=dict(index=r['index'],track_index=i,source_feature=t.source_feature,x=float(t.source_pixels[0,0]),y=float(t.source_pixels[0,1]),depth_m=float(t.source_point[2]))
                    for k,m in maps.items():
                        lm=m.landmarks[association[k][i]];row[k+'_prior_track_frames']=lm.tracked_frames;row[k+'_prior_keyframe_observations']=len(lm.observations)
                        try:e=m.rig.project(m.current_pose@D,lm.position)-t.target_pixels;row[k+'_error_px']=float(np.sqrt(np.mean(np.sum(e*e,axis=1))));row[k+'_signed_left_x']=float(e[0,0]);row[k+'_signed_left_y']=float(e[0,1])
                        except ValueError:row[k+'_error_px']=None;row[k+'_signed_left_x']=row[k+'_signed_left_y']=None
                    rows.append(row)
                call=(source,target,info['frame_t_timestamp_ns'],info['frame_t1_timestamp_ns'],D,tracks)
                updates={k:m.consume(*call,backend=LocalBundleAdjuster()) for k,m in maps.items()}
                states.append(dict(index=r['index'],updates=updates))
                depth=read_airsim_pfm(Path(a.dataset)/'image0/depth'/f'{source}.pfm')
                uv=np.array([t.source_pixels[0] for t in tracks]);z=np.array([t.source_point[2] for t in tracks]);reference=depth_at(depth,uv)
                flipped=depth_at(np.flipud(depth),uv);ranges=np.sqrt(1+np.sum(((uv-[512,512])/610.17784)**2,axis=1))*z
                disparity=np.array([t.source_pixels[0,0]-t.source_pixels[1,0] for t in tracks]);valid=np.isfinite(reference)&(reference>0)&(z>0)&(disparity>0)
                details.append(dict(index=r['index'],correspondences=len(tracks),coverage=coverage(uv),depth_m=quantiles(z),
                    depth_relative_error=quantiles(np.abs(z[valid]-reference[valid])/reference[valid]),pfm_vs_optical_z_median_ratio=float(np.median(reference[valid]/z[valid])),
                    range_relative_error=quantiles(np.abs(ranges[valid]-reference[valid])/reference[valid]),flipped_depth_relative_error=quantiles(np.abs(z[valid]-flipped[valid])/flipped[valid]),
                    implied_baseline_m=quantiles(reference[valid]*disparity[valid]/610.17784),relative_depth_change_per_disparity_pixel=quantiles(1/disparity[valid])))
                print(folder.name,r['index'],len(common),flush=True)
            summary={}
            for name,selected in [('all',rows),('E_track_frames_0_1',[r for r in rows if r['phase4c_prior_track_frames']<=1]),('E_track_frames_ge2',[r for r in rows if r['phase4c_prior_track_frames']>=2])]:
                valid=[r for r in selected if all(r[k+'_error_px'] is not None for k in maps)]
                summary[name]=dict(points=len(selected),valid=len(valid),**{k+'_rms_px':float(np.sqrt(np.mean([r[k+'_error_px']**2 for r in valid]))) if valid else None for k in maps})
            report[folder.name]=dict(summary=summary,depth=details,states=states,capture_source=str(folder))
            with (out/(folder.name+'_matched_quality.csv')).open('w',newline='') as f:
                if rows:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/'quality.json').write_text(json.dumps(report,default=encode,indent=2,allow_nan=False))


if __name__=='__main__':main()
