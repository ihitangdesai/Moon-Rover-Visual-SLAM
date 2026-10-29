"""Local robust normal-equation diagnostics with landmark Schur elimination.

Nominal independent pixel noise, fixed oldest-pose gauge, linearized at the
supplied state. This is NOT a calibrated posterior or a drift guarantee.
"""
import numpy as np


def skew(v):
    x,y,z=v
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def projection_jacobians(rig,pose,point,camera):
    """Original pixels; right-local pose [rotation radians, translation metres]."""
    E=np.eye(4) if camera==0 else rig.T_left_right
    K=rig.left_K if camera==0 else rig.right_K
    left=pose[:3,:3].T@(point-pose[:3,3]);q=E[:3,:3].T@(left-E[:3,3])
    x,y,z=q
    if not np.isfinite(q).all() or z<=1e-6:raise ValueError('Invalid information cheirality')
    P=np.array([[K[0,0]/z,K[0,1]/z,-(K[0,0]*x+K[0,1]*y)/z**2],
                [0,K[1,1]/z,-K[1,1]*y/z**2]])
    pose_J=P@E[:3,:3].T@np.c_[skew(left),-np.eye(3)]
    point_J=P@E[:3,:3].T@pose[:3,:3].T
    pixel=(K@q)[:2]/z
    return pixel,pose_J,point_J


def reduced_pose_information(rig,poses,points,observations,anchor,sigma_px=1.):
    keys=sorted(k for k in poses if k!=anchor);n=6*len(keys);indices={k:6*i for i,k in enumerate(keys)}
    if not keys:raise ValueError('No variable poses')
    ranges=[np.linalg.norm(points[o.landmark_id]-poses[o.keyframe_id][:3,3]) for o in observations]
    scale=float(np.median(ranges));D=np.diag([1.,1.,1.,scale,scale,scale])
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid information scale')
    H=np.zeros((n,n));blocks={};seen={k:set() for k in poses}
    for o in observations:
        if o.landmark_id not in blocks:blocks[o.landmark_id]=[np.zeros((3,3)),np.zeros((n,3))]
        Q,W=blocks[o.landmark_id];seen[o.keyframe_id].add(o.landmark_id)
        for camera in (0,1):
            pixel,A,B=projection_jacobians(rig,poses[o.keyframe_id],points[o.landmark_id],camera)
            error=np.linalg.norm(pixel-o.pixels[camera])/sigma_px
            weight=np.sqrt(min(1.,1.345/max(error,1e-12)))/sigma_px
            A=weight*A@D;B=weight*B;Q+=B.T@B
            if o.keyframe_id!=anchor:
                j=indices[o.keyframe_id];H[j:j+6,j:j+6]+=A.T@A;W[j:j+6]+=A.T@B
    S=H.copy()
    for Q,W in blocks.values():
        eigen=np.linalg.eigvalsh(Q)
        if eigen[0]<=1e-12*eigen[-1]:raise ValueError('Unobservable landmark geometry')
        S-=W@np.linalg.solve(Q,W.T)
    S=(S+S.T)/2;eigen=np.linalg.eigvalsh(S)
    result=dict(variable_poses=len(keys),landmarks=len(blocks),scale_m=scale,
        eigenvalues=eigen.tolist(),fixed_point_eigenvalues=np.linalg.eigvalsh(H).tolist(),poses={})
    if eigen[0]<=1e-10*max(eigen[-1],1.):
        result.update(observable=False,reason='rank_deficient_reduced_pose_information');return result
    covariance=np.linalg.inv(S);focal=max(rig.left_K[0,0],rig.left_K[1,1],rig.right_K[0,0],rig.right_K[1,1])
    for k,j in indices.items():
        block=covariance[j:j+6,j:j+6];std=np.sqrt(np.maximum(0,np.diag(block)))
        others=set().union(*(seen[x] for x in seen if x!=k))
        result['poses'][k]=dict(shared_landmarks=len(seen[k]&others),rotation_std_deg=np.degrees(std[:3]).tolist(),
            translation_std_m=(std[3:]*scale).tolist(),pixel_equivalent_std=float(focal*np.max(std)),covariance_scaled=block.tolist())
    result.update(observable=True,condition=float(eigen[-1]/eigen[0]),max_pixel_equivalent_std=max(v['pixel_equivalent_std'] for v in result['poses'].values()))
    return result
