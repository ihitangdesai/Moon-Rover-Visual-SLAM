"""Persistent-map PnP and geometry-based selection; no ground truth or smoothing."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from visual_slam.geometry import rigid_transform


def associations(m,tracks):
    prior=[(lm,uv) for lm,uv in m.previous_tracks.values() if m.landmarks[lm].state=='active']
    if not prior:return []
    ids=np.array([x[0] for x in prior]);pixels=np.array([x[1] for x in prior]);used=set();accepted=[];result=[]
    for t in tracks:
        candidates=set(ids[np.all(np.linalg.norm(pixels-t.source_pixels,axis=2)<m.config.duplicate_pixels,axis=1)])
        if len(candidates)!=1:continue
        lm=int(next(iter(candidates)))
        if lm in used or m._duplicate(t.target_pixels,accepted):continue
        result.append((lm,t));used.add(lm);accepted.append(t.target_pixels)
    return result


def normalized(K,pixels):
    x=np.c_[pixels,np.ones(len(pixels))]@np.linalg.inv(K).T
    return x[:,:2]/x[:,2,None]


def balanced_tracks(rig,tracks,source):
    """Round robin angular cells, best stereo intersection angle first."""
    cells={};K=rig.left_K
    for t in tracks:
        uv=t.source_pixels if source else t.target_pixels
        a=np.linalg.solve(K,np.r_[uv[0],1.]);a/=np.linalg.norm(a)
        b=rig.T_left_right[:3,:3]@np.linalg.solve(rig.right_K,np.r_[uv[1],1.]);b/=np.linalg.norm(b)
        score=float(np.linalg.norm(np.cross(a,b)))
        cell=tuple(np.floor((a[:2]/a[2])/.2).astype(int))
        cells.setdefault(cell,[]).append((-score,t.source_feature,t.target_feature,t))
    queues=[sorted(cells[c],key=lambda x:x[:3]) for c in sorted(cells)]
    return [q[i][-1] for i in range(max(map(len,queues),default=0)) for q in queues if i<len(q)]


def keyframe_decision(m,tracked):
    last=m.keyframes[m.window[-1]];common=[(lm,uv) for lm,uv in tracked.values() if lm in last.observations]
    coverage=len(common)/max(1,len(last.observations))
    relative=np.linalg.inv(last.pose)@m.current_pose
    angle=float(np.degrees(Rotation.from_matrix(relative[:3,:3]).magnitude()))
    ratios=[];parallax=[]
    for lm,uv in common:
        p=(np.linalg.inv(last.pose)@np.r_[m.landmarks[lm].position,1.])[:3]
        ratios.append(np.linalg.norm(relative[:3,3])/np.linalg.norm(p))
        a=np.linalg.solve(m.rig.left_K,np.r_[last.observations[lm].pixels[0],1.]);a/=np.linalg.norm(a)
        b=relative[:3,:3]@np.linalg.solve(m.rig.left_K,np.r_[uv[0],1.]);b/=np.linalg.norm(b)
        parallax.append(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b))
    ratio=float(np.median(ratios)) if ratios else 0.;par=float(np.median(parallax)) if parallax else 0.
    reasons=[]
    if coverage<m.config.min_coverage:reasons.append('coverage')
    if angle>=m.config.keyframe_rotation_deg:reasons.append('rotation')
    if ratio>=.1 and par>=3/min(m.rig.left_K[0,0],m.rig.left_K[1,1]):reasons.append('baseline_depth')
    return bool(reasons),dict(reasons=reasons,coverage=coverage,rotation_deg=angle,baseline_depth_ratio=ratio,parallax_rad=par)


def estimate_map_pose(m,tracks):
    """Absolute ^S T_CL from old landmarks; withheld pixels never fit the pose."""
    result=dict(status='rejected',accepted=False,reason='insufficient_support')
    pairs=associations(m,tracks)
    pairs.sort(key=lambda p:(float(p[1].target_pixels[0,0]),float(p[1].target_pixels[0,1]),p[0]))
    result['independent_candidates']=len(pairs)
    if len(pairs)<20:return result
    points=np.array([m.landmarks[lm].position for lm,t in pairs]);pixels=np.array([t.target_pixels for lm,t in pairs])
    xy=normalized(m.rig.left_K,pixels[:,0]);hold=np.arange(len(pairs))%5==0;fit=~hold
    try:
        singular=np.linalg.svd(points[fit]-points[fit].mean(axis=0),compute_uv=False)
        if singular[1]<=1e-6*singular[0]:raise ValueError('degenerate_map_geometry')
        best=np.zeros(len(points),bool);best_error=np.inf;rng=np.random.default_rng(42)
        fit_ids=np.flatnonzero(fit)
        def project_left(r,t):
            R=cv2.Rodrigues(r)[0];q=points@R.T+t.reshape(3);p=q@m.rig.left_K.T
            return p[:,:2]/p[:,2,None],q[:,2]
        for _ in range(100):
            sample=rng.choice(fit_ids,6,replace=False)
            ok,r,t=cv2.solvePnP(points[sample],xy[sample],np.eye(3),None,flags=cv2.SOLVEPNP_EPNP)
            if not ok:continue
            projected,z=project_left(r,t);e=np.linalg.norm(projected-pixels[:,0],axis=1)
            mask=fit&(z>0)&(e<=3.)
            score=float(np.median(e[mask])) if mask.any() else np.inf
            if mask.sum()>best.sum() or (mask.sum()==best.sum() and score<best_error):best=mask;best_error=score;solution=(r,t)
        if best.sum()<12 or best.sum()<.6*fit.sum():raise ValueError('insufficient_robust_support')
        r,t=cv2.solvePnPRefineLM(points[best],xy[best],np.eye(3),None,*solution)
        C=np.eye(4);C[:3,:3]=cv2.Rodrigues(r)[0];C[:3,3]=t.reshape(3);pose=rigid_transform(np.linalg.inv(C))
        projected=np.array([m.rig.project(pose,p) for p in points]);errors=np.linalg.norm(projected-pixels,axis=2)
        inliers=best&np.all(errors<=3.,axis=1)
        if inliers.sum()<12 or inliers.sum()<.6*fit.sum():raise ValueError('stereo_inconsistent_support')
        span=np.ptp(xy[inliers],axis=0);cells=np.unique(np.floor(xy[inliers]/.2),axis=0)
        if np.prod(span)<.0025 or len(cells)<4:raise ValueError('poor_spatial_coverage')
        validation=errors[hold]
        result.update(validation_median_px=float(np.median(validation)),validation_p90_px=float(np.quantile(validation,.9)),fit_inliers=int(inliers.sum()),spatial_cells=len(cells))
        if np.median(validation)>3. or np.quantile(validation,.9)>6.:raise ValueError('withheld_observations_rejected')
        # PnP fits LEFT pixels only. Right pixels validate stereo consistency;
        # counting them in information would overstate the fitted information.
        # Dimensionless perturbations: radians and translation/median depth.
        depth=float(np.median((points[inliers]@C[:3,:3].T+C[:3,3])[:,2]));J=[]
        p=points[inliers];base=projected[inliers,0].ravel();step=1e-6
        for j in range(6):
            delta=np.eye(4)
            if j<3:
                v=np.zeros(3);v[j]=step;delta[:3,:3]=Rotation.from_rotvec(v).as_matrix()
            else:delta[j-3,3]=step*depth
            J.append((np.array([m.rig.project(pose@delta,x)[0] for x in p]).ravel()-base)/step)
        J=np.array(J).T;s=np.linalg.svd(J,compute_uv=False)
        if s[-1]<=0 or s[0]/s[-1]>1e4:raise ValueError('ill_conditioned_projection')
        covariance=np.linalg.inv(J.T@J);std=np.sqrt(np.diag(covariance))
        result.update(jacobian_condition=float(s[0]/s[-1]),conditional_rotation_std_deg=np.degrees(std[:3]).tolist(),conditional_translation_std_m=(std[3:]*depth).tolist())
        if np.max(np.degrees(std[:3]))>1 or np.max(std[3:])>.05:raise ValueError('uncertain_pose')
        result.update(status='success',accepted=True,reason=None,pose=pose,landmark_ids=[pairs[i][0] for i in np.flatnonzero(inliers)])
    except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:result['reason']=str(exc)
    return result
