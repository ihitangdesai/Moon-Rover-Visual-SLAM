"""Two exact-image replays instrumenting identity, stereo and fixed-support cost.

Uses existing feature cache. An uncached extraction per unique image verifies
repeatability, then seeds are reset before the frozen pipeline is called.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.slam_core import ImprovedVisualSLAM
from tools.run_local_mapping import encode


def keypoints(kp):return np.array([[*k.pt,k.size,k.angle,k.response,k.octave,k.class_id] for k in kp])


def main():
    p=argparse.ArgumentParser();p.add_argument('--experiments',required=True);p.add_argument('--dataset',required=True);a=p.parse_args();parent=Path(a.experiments);out=parent/'zero_trace';out.mkdir(exist_ok=False);report={};cv2.setNumThreads(1)
    for label in ['static','moving']:
        old=json.loads((parent/(label+'_zero')/'result.json').read_text());image_id=old['actual_image_ids'][0];ims=[cv2.imread(str(Path(a.dataset)/side/'color'/f'{image_id}.png'),0) for side in ['image0','image1']]
        K=dict(C=np.zeros(3),A=np.array([0.,0.,1.]),H=np.array([610.17784,0,512.]),V=np.array([0,610.17784,512.]));core=ImprovedVisualSLAM(K,dict(K,C=np.array([310.,0,0])),output_dir=out/label,triangulation_backend='manual');features={};repeat=[]
        for im in ims:
            h=hashlib.sha256(im.tobytes()).hexdigest();z=np.load(parent/'features'/(h+'.npz'));fresh,desc=core.extract_features(im);np.testing.assert_array_equal(keypoints(fresh),z['keypoints']);np.testing.assert_array_equal(desc,z['descriptors']);features[h]=(fresh,desc);repeat.append(dict(keypoints=len(fresh),uncached_matches_cached_exactly=True))
        core.extract_features=lambda im:features[hashlib.sha256(im.tobytes()).hexdigest()]
        core.visualization_system.save_stereo_matches=lambda *x,**kw:None;core.visualization_system.save_temporal_matches=lambda *x,**kw:None
        stereo=[];tri=[];temporal=[];state={};arrays={}
        original_stereo=core.match_stereo_features
        def match(*args):
            r=original_stereo(*args);stereo.append(list(r));return r
        core.match_stereo_features=match
        original_tri=core.triangulate_stereo_points
        def triangulate(*args):
            r=original_tri(*args);tri.append(dict(points=np.array(r[0]),ids=list(r[1]),right={i:np.array(args[1][j].pt) for i,j in r[1]}));return r
        core.triangulate_stereo_points=triangulate
        original_temporal=core.temporal_matcher.match_temporal_features_smart
        def tm(*args):
            r=original_temporal(*args);temporal.extend((m.queryIdx,m.trainIdx) for m in r);return r
        core.temporal_matcher.match_temporal_features_smart=tm
        original_filter=core.correspondence_finder._validate_correspondences_complete_3stage
        def filtered(*args):
            r=original_filter(*args);state['filter_input']=len(args[0]);state['filter_output']=len(r[0]);return r
        core.correspondence_finder._validate_correspondences_complete_3stage=filtered
        original_corr=core.correspondence_finder.find_3d_correspondences
        def corr(*args):
            r=original_corr(*args);arrays['target_3d_m']=np.array(r[1])/1000;return r
        core.correspondence_finder.find_3d_correspondences=corr
        original_pnp=core.estimate_pose_change_pnp
        def pnp(*args):
            r=original_pnp(*args);arrays.update(points_m=np.array(args[0])/1000,left_source=np.array([x['kp_t_pt'] for x in args[1]]),left_target=np.array([x['kp_t1_pt'] for x in args[1]]),right_source=np.array([tri[0]['right'][x['left_idx_t']] for x in args[1]]),inliers=np.array(r[2].get('inlier_indices',[]),dtype=int));return r
        core.estimate_pose_change_pnp=pnp
        np.random.seed(42);cv2.setRNGSeed(42);r=core.process_frame_pair(ims[0],ims[1],ims[0],ims[1],frame_info=old['processing_frame_info']);D=np.array(r['transformation_matrix']);np.testing.assert_array_equal(D,old['increment'])
        points=arrays['points_m'];L=arrays['left_target'];R=arrays['right_source'];mask=arrays['inliers'];focal=610.17784
        def projections(T):
            x=(points-T[:3,3])@T[:3,:3];right=x-[.31,0,0];return x[:,:2]/x[:,2,None]*focal+512,right[:,:2]/right[:,2,None]*focal+512
        l0,r0=projections(np.eye(4));lf,rf=projections(D)
        calibration_error=max(np.max(abs(l0-np.array([core.left_camera.project_point(x*1000) for x in points]))),np.max(abs(r0-np.array([core.right_camera.project_point(x*1000) for x in points]))))
        arrays.update(left_identity_residual=l0-L,right_identity_residual=r0-R,left_fit_residual=lf-L,right_fit_residual=rf-R)
        objectives={}
        for name,idx in [('all',np.arange(len(points))),('accepted',mask)]:
            objectives[name]={key:float(np.mean(np.sum(arrays[key][idx]**2,axis=1))) for key in ['left_identity_residual','right_identity_residual','left_fit_residual','right_fit_residual']}
        source_points={i:p for (i,j),p in zip(tri[0]['ids'],tri[0]['points'])};target_points={i:p for (i,j),p in zip(tri[1]['ids'],tri[1]['points'])};common=set(source_points)&set(target_points)
        regions=[]
        for region in range(4):
            chosen=mask[((L[mask,0]>=512).astype(int)+2*(L[mask,1]>=512))==region]
            regions.append(dict(region=region,points=len(chosen),mean_left_identity_residual=np.mean((l0-L)[chosen],axis=0).tolist() if len(chosen) else None,depth_median_m=float(np.median(points[chosen,2])) if len(chosen) else None))
        selected=r['pose_comparison']['pnp'];P=np.eye(4);P[:3,:3]=selected['rotation'];P[:3,3]=selected['translation']
        report[label]=dict(feature_repeatability=repeat,stereo_counts=list(map(len,stereo)),stereo_pairs_equal=stereo[0]==stereo[1],stereo_symmetric_difference=len(set(stereo[0])^set(stereo[1])),triangulated_counts=[len(t['points']) for t in tri],
            common_triangulated_left_ids=len(common),identical_3d_for_common_ids=sum(np.array_equal(source_points[i],target_points[i]) for i in common),
            temporal_matches=len(temporal),temporal_identical_feature_ids=sum(i==j for i,j in temporal),exact_pixel_temporal=len(points) if np.array_equal(arrays['left_source'],L) else None,
            unique_rounded_left_pixels=len(np.unique(np.rint(L),axis=0)),pnp_input=len(points),pnp_inliers=len(mask),filter=state,objectives_squared_px=objectives,regions=regions,
            source_target_3d_difference_rms_m=float(np.sqrt(np.mean(np.sum((points-arrays['target_3d_m'])**2,axis=1)))),cahv_vs_optical_projection_max_px=float(calibration_error),
            stored_increment_equals_pnp_output=bool(np.array_equal(D,P)),integrated_pose_equals_increment=bool(np.array_equal(r['current_pose'],D)),replay_equals_original=True)
        np.savez_compressed(out/(label+'_trace.npz'),**arrays)
    (out/'trace.json').write_text(json.dumps(report,default=encode,indent=2))


if __name__=='__main__':main()
