"""Fresh, bounded stereo BA graphs with transactional map updates."""
import time
import numpy as np


class LocalBundleAdjuster:
    def __init__(self, sigma_px=1., max_iterations=30, min_shared=6):
        if sigma_px<=0 or max_iterations<1:raise ValueError('Invalid BA configuration')
        self.sigma_px=sigma_px;self.max_iterations=max_iterations;self.min_shared=min_shared

    @staticmethod
    def _valid_pose(T):
        return (T.shape==(4,4) and np.isfinite(T).all() and
            np.allclose(T[3],[0,0,0,1],atol=1e-8) and
            np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-7) and np.linalg.det(T[:3,:3])>0)

    def optimize(self, local_map):
        start=time.perf_counter();m=local_map
        result={'status':'rejected','committed':False}
        try:
            import gtsam
            keys=list(m.window)
            if len(keys)<2:return dict(status='insufficient_keyframes',committed=False)
            observations=[];excluded=[]
            for k in keys:
                if m.keyframes[k].id!=k or m.keyframes[k].segment_id!=m.segment_id:
                    raise ValueError('Keyframe identity/segment mismatch')
                if not self._valid_pose(m.keyframes[k].pose):raise ValueError('Invalid initial pose')
                for lm_id,o in m.keyframes[k].observations.items():
                    lm=m.landmarks[lm_id]
                    if o.keyframe_id!=k or o.landmark_id!=lm_id or lm.id!=lm_id:
                        raise ValueError('Observation identity mismatch')
                    if not o.active or lm.state!='active':continue
                    try:
                        e=np.linalg.norm(m.rig.project(m.keyframes[k].pose,lm.position)-o.pixels,axis=1)
                        if not np.isfinite(e).all() or np.max(e)>20*self.sigma_px:
                            excluded.append(o);continue
                    except (ValueError,np.linalg.LinAlgError):excluded.append(o);continue
                    observations.append(o)
            anchor=keys[0]
            def supported(ids):
                if len(ids)<self.min_shared:return False
                points=np.array([m.landmarks[i].position for i in ids])
                singular=np.linalg.svd(points-points.mean(axis=0),compute_uv=False)
                return singular[1]>1e-6*max(singular[0],1e-12)
            def connected(obs):
                reached={anchor};visible={o.landmark_id for o in obs if o.keyframe_id==anchor}
                while True:
                    new={k for k in keys if k not in reached and supported({o.landmark_id for o in obs if o.keyframe_id==k}&visible)}
                    if not new:break
                    reached|=new;visible|={o.landmark_id for o in obs if o.keyframe_id in new}
                return reached==set(keys)
            if not connected(observations):return dict(status='insufficient_shared_support',committed=False)
            validation=[]
            guarded=getattr(m.config,'information_guard',False)
            if guarded:
                # Reserve current measurements of OLD landmarks before fitting.
                # A full training fit followed by evaluation on these same pixels
                # would not be an independent observation check.
                latest=keys[-1];old_ids={o.landmark_id for o in observations if o.keyframe_id!=latest}
                shared=sorted([o for o in observations if o.keyframe_id==latest and o.landmark_id in old_ids],key=lambda o:o.landmark_id)
                validation=shared[::5];validation_ids={id(o) for o in validation}
                observations=[o for o in observations if id(o) not in validation_ids]
                if len(validation)<2 or not connected(observations):
                    return dict(status='insufficient_validation_support',committed=False,withheld_observations=len(validation))
            calibration=lambda K:gtsam.Cal3_S2(float(K[0,0]),float(K[1,1]),float(K[0,1]),float(K[0,2]),float(K[1,2]))
            calibrations=[calibration(m.rig.left_K),calibration(m.rig.right_K)]
            extrinsics=[gtsam.Pose3(),gtsam.Pose3(m.rig.T_left_right)]
            noise=gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345),
                gtsam.noiseModel.Isotropic.Sigma(2,self.sigma_px))
            # The graph and initial Values are rebuilt on every solve; keys are
            # stable map IDs, not vector positions or image timestamps.
            def solve(obs):
                graph=gtsam.NonlinearFactorGraph();initial=gtsam.Values()
                for k in keys:initial.insert(gtsam.symbol('x',k),gtsam.Pose3(m.keyframes[k].pose))
                ids={o.landmark_id for o in obs}
                for i in ids:initial.insert(gtsam.symbol('l',i),m.landmarks[i].position)
                graph.add(gtsam.NonlinearEqualityPose3(gtsam.symbol('x',anchor),gtsam.Pose3(m.keyframes[anchor].pose)))
                for o in obs:
                    for camera in (0,1):
                        graph.add(gtsam.GenericProjectionFactorCal3_S2(o.pixels[camera],noise,
                            gtsam.symbol('x',o.keyframe_id),gtsam.symbol('l',o.landmark_id),
                            calibrations[camera],True,False,extrinsics[camera]))
                params=gtsam.LevenbergMarquardtParams();params.setMaxIterations(self.max_iterations)
                optimizer=gtsam.LevenbergMarquardtOptimizer(graph,initial,params);values=optimizer.optimize()
                poses={k:values.atPose3(gtsam.symbol('x',k)).matrix() for k in keys}
                points={i:values.atPoint3(gtsam.symbol('l',i)) for i in ids}
                return poses,points,graph.error(initial),graph.error(values),optimizer.iterations()
            for attempt in range(2):
                poses,points,before,after,iterations=solve(observations)
                if not np.isfinite([before,after]).all() or after>before+1e-8:raise ValueError('Objective did not improve')
                if iterations>=self.max_iterations:raise ValueError('Iteration limit; convergence unconfirmed')
                if any(not self._valid_pose(T) for T in poses.values()) or any(not np.isfinite(p).all() for p in points.values()):
                    raise ValueError('Invalid optimized geometry')
                if not np.allclose(poses[anchor],m.keyframes[anchor].pose,atol=1e-8):raise ValueError('Gauge moved')
                bad=[];errors=[]
                for o in observations:
                    # Cheirality failures reject the entire transaction.
                    e=np.linalg.norm(m.rig.project(poses[o.keyframe_id],points[o.landmark_id])-o.pixels,axis=1)
                    errors.extend(e)
                    if np.max(e)>5*self.sigma_px:bad.append(o)
                if not bad:break
                if attempt:raise ValueError('Residual outliers persist')
                bad_ids={id(o) for o in bad};excluded.extend(bad)
                observations=[o for o in observations if id(o) not in bad_ids]
                if not connected(observations):raise ValueError('Outlier removal disconnected graph')
            before_errors=[np.linalg.norm(m.rig.project(m.keyframes[o.keyframe_id].pose,m.landmarks[o.landmark_id].position)-o.pixels,axis=1) for o in observations]
            if guarded:
                from visual_slam.ba_information import reduced_pose_information
                information=reduced_pose_information(m.rig,poses,points,observations,anchor,self.sigma_px)
                result['information']=information;result['withheld_observations']=len(validation)
                if not information['observable'] or information['max_pixel_equivalent_std']>m.config.pixel_gate:
                    result.update(status='insufficient_pose_information',seconds=time.perf_counter()-start);return result
                validation_errors=np.array([np.linalg.norm(m.rig.project(poses[o.keyframe_id],points[o.landmark_id])-o.pixels,axis=1) for o in validation])
                result.update(validation_median_px=float(np.median(validation_errors)),validation_p90_px=float(np.quantile(validation_errors,.9)))
                if np.median(validation_errors)>m.config.pixel_gate or np.quantile(validation_errors,.9)>2*m.config.pixel_gate:
                    result.update(status='validation_rejected',seconds=time.perf_counter()-start);return result
            # Synchronize the tracking pose too. During consume(), a new pending
            # keyframe is not in frames yet; direct BA calls instead use the
            # recorded relative pose of the latest (possibly non-key) frame.
            latest=keys[-1]
            if m.frames and m.frames[-1]['anchor']==latest:
                relative=m.frames[-1]['relative']
            else:relative=np.linalg.inv(m.keyframes[latest].pose)@m.current_pose
            current_pose=poses[latest]@relative
            if not self._valid_pose(current_pose):raise ValueError('Invalid propagated tracking pose')
            # No mutation above this line. Only accepted poses, points and masks
            # are committed; an exception leaves all map estimates unchanged.
            for k,T in poses.items():m.keyframes[k].pose=T.copy()
            for i,p in points.items():m.landmarks[i].position=p.copy()
            m.current_pose=current_pose.copy()
            for o in excluded:o.active=False
            for lm in m.landmarks.values():
                if not any(k in m.window and o.active for k,o in lm.observations.items()):
                    lm.state='retired'
                    if getattr(m.config,'stable_lifecycle',False):lm.tracking_state='archived'
            result.update(status='success',committed=True,objective_before=float(before),objective_after=float(after),
                rms_before_px=float(np.sqrt(np.mean(np.square(before_errors)))),
                rms_after_px=float(np.sqrt(np.mean(np.square(errors)))),iterations=iterations,
                keyframes=len(keys),landmarks=len(points),stereo_observations=len(observations),
                excluded_observations=len(excluded),anchor_keyframe=anchor)
        except Exception as exc:
            result.update(reason=f'{type(exc).__name__}: {exc}')
        result['seconds']=time.perf_counter()-start
        return result
