"""Persistent, segment-local stereo map; metres and left optical camera poses."""
from dataclasses import dataclass, field
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation
from visual_slam.geometry import rigid_transform


@dataclass
class StereoRig:
    left_K: np.ndarray
    right_K: np.ndarray
    T_left_right: np.ndarray

    def __post_init__(self):
        self.T_left_right=rigid_transform(self.T_left_right)
        if np.linalg.norm(self.T_left_right[:3,3])<1e-6:raise ValueError('Stereo baseline is degenerate')
        for K in (self.left_K,self.right_K):
            if np.asarray(K).shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0 or not np.allclose(K[2],[0,0,1]):
                raise ValueError('Invalid stereo intrinsics')

    @classmethod
    def from_cahv(cls, left, right):
        return cls(left.intrinsics_from_cahv(), right.intrinsics_from_cahv(),
                   np.linalg.inv(left.optical_pose()) @ right.optical_pose())

    def project(self, pose, point):
        pixels=[]
        for K,E in ((self.left_K,np.eye(4)),(self.right_K,self.T_left_right)):
            camera=np.linalg.inv(pose@E)@np.r_[point,1.]
            if not np.isfinite(camera).all() or camera[2]<=1e-6:
                raise ValueError('Invalid stereo cheirality')
            p=K@camera[:3];pixels.append(p[:2]/p[2])
        return np.asarray(pixels)


@dataclass
class StereoTrack:
    source_feature: int
    target_feature: int
    source_point: np.ndarray
    target_point: np.ndarray
    source_pixels: np.ndarray
    target_pixels: np.ndarray


@dataclass
class Observation:
    landmark_id: int
    keyframe_id: int
    pixels: np.ndarray  # row 0 = left optical; row 1 = right optical
    camera_ids: tuple = ('left','right')
    active: bool = True


@dataclass
class Landmark:
    id: int
    position: np.ndarray
    observations: dict = field(default_factory=dict)  # keyframe ID -> stereo observation
    state: str = 'active'
    tracked_frames: int = 1
    tracking_state: str = 'eligible'  # separate from graph active/retired
    last_seen_image_id: object = None
    missed_frames: int = 0
    visibility: str = 'observed'


@dataclass
class Keyframe:
    id: int
    image_id: int
    timestamp_ns: int
    segment_id: int
    pose: np.ndarray
    observations: dict = field(default_factory=dict)  # landmark ID -> shared observation
    quality: dict = field(default_factory=dict)
    active: bool = True


@dataclass
class MapConfig:
    window_size: int = 5
    max_landmarks: int = 200
    keyframe_pixels: float = 20.
    keyframe_rotation_deg: float = 3.
    min_coverage: float = .6
    max_frame_gap: int = 5
    pixel_gate: float = 3.
    duplicate_pixels: float = 2.
    min_shared: int = 6
    map_tracking: bool = False
    balanced_seeding: bool = False
    geometric_keyframes: bool = False
    stable_lifecycle: bool = False
    information_guard: bool = False
    eviction_aware_seeding: bool = False


def export_stereo_tracks(core, source_points, target_points, info, inliers,
                         source_matches, target_matches, source_left, source_right,
                         target_left, target_right):
    """Transport validated observations without changing matching or estimation."""
    sr=dict(source_matches);tr=dict(target_matches);tracks=[]
    E=np.linalg.inv(core.T_F_left)
    for i in inliers:
        c=info[i];a=c.get('left_idx_t');b=c.get('left_idx_t1')
        if a not in sr or b not in tr:continue  # Fallbacks without identity cannot seed a map.
        convert=lambda p:(E@np.r_[np.asarray(p)/1000.,1.])[:3]
        tracks.append(StereoTrack(a,b,convert(source_points[i]),convert(target_points[i]),
            np.array([source_left[a].pt,source_right[sr[a]].pt]),
            np.array([target_left[b].pt,target_right[tr[b]].pt])))
    return tracks


def _consistent(rig, gate, pose, point, pixels):
    if np.asarray(pixels).shape!=(2,2) or not np.isfinite(pixels).all():return False
    try:return bool(np.all(np.linalg.norm(rig.project(pose,point)-pixels,axis=1)<=gate))
    except (ValueError,np.linalg.LinAlgError):return False


def recovered_tracks(core, source, info, inliers, source_xyz, target_xyz,
                     source_matches, target_matches, sl, sr, tl, tr):
    """Join this call's validated PnP rows to unique stereo rows in each image."""
    from collections import Counter

    def index(matches, xyz, left, right):
        if len(matches) != len(xyz):
            raise ValueError("Stereo identity/point count mismatch")
        lc = Counter(a for a, b in matches)
        rc = Counter(b for a, b in matches)
        return {a: p for (a, b), p in zip(matches, xyz)
                if lc[a] == rc[b] == 1 and 0 <= a < len(left) and 0 <= b < len(right)}

    old = index(source_matches, source_xyz, sl, sr)
    new = index(target_matches, target_xyz, tl, tr)
    rows = [(i, info[i]['left_idx_t'], info[i]['left_idx_t1'])
            for i in inliers if 0 <= i < len(info)]
    ac = Counter(a for i, a, b in rows)
    bc = Counter(b for i, a, b in rows)
    selected = [i for i, a, b in rows
                if ac[a] == bc[b] == 1 and a in old and b in new
                and np.array_equal(source[i], old[a])
                and np.array_equal(sl[a].pt, info[i]['kp_t_pt'])
                and np.array_equal(tl[b].pt, info[i]['kp_t1_pt'])]
    target = {i: new[info[i]['left_idx_t1']] for i in selected}
    tracks = export_stereo_tracks(core, source, target, info, selected,
                                  source_matches, target_matches, sl, sr, tl, tr)
    # Use the map's existing two-eye gate in each observation's own optical frame.
    rig = StereoRig.from_cahv(core.left_camera, core.right_camera)
    gate = getattr(core, "mapping_config", MapConfig()).pixel_gate
    return [t for t in tracks
            if _consistent(rig, gate, np.eye(4), t.source_point, t.source_pixels)
            and _consistent(rig, gate, np.eye(4), t.target_point, t.target_pixels)]


class LocalMap:
    def __init__(self, rig, segment_id, config=None):
        self.rig=rig;self.segment_id=segment_id;self.config=config or MapConfig()
        if self.config.window_size<2 or self.config.max_landmarks<self.config.min_shared:
            raise ValueError('Invalid local map bounds')
        if self.config.eviction_aware_seeding and self.config.stable_lifecycle:
            raise ValueError('Eviction-aware seeding requires the Phase 4A capacity policy')
        self.keyframes={};self.landmarks={};self.window=deque()
        self.frames=[];self.previous_tracks={};self.current_pose=np.eye(4)
        self.last_image_id=None;self.frames_since_keyframe=0;self.optimizations=[]
        self._next_landmark=0;self._next_keyframe=0
        self._seed_rejections={}

    @staticmethod
    def _validated_tracks(tracks):
        """Reject malformed rows and contradictory per-image feature identities.

        A feature ID cannot denote two different stereo measurements/points in
        one image. Reject every conflicting row, rather than keeping an arbitrary
        first row and allowing another row to create a new landmark later.
        """
        valid=[];invalid=0;seen=({},{});conflicts=(set(),set())
        for t in tracks or []:
            try:
                ids=(t.source_feature,t.target_feature)
                if any(not isinstance(i,(int,np.integer)) or i<0 for i in ids):raise ValueError('Invalid feature ID')
                a,b=np.asarray(t.source_point,float),np.asarray(t.target_point,float)
                u,v=np.asarray(t.source_pixels,float),np.asarray(t.target_pixels,float)
                if a.shape!=(3,) or b.shape!=(3,) or u.shape!=(2,2) or v.shape!=(2,2):raise ValueError('Invalid shape')
                if not all(np.isfinite(x).all() for x in (a,b,u,v)) or a[2]<=0 or b[2]<=0:raise ValueError('Invalid stereo data')
                row=StereoTrack(int(ids[0]),int(ids[1]),a.copy(),b.copy(),u.copy(),v.copy())
                for side,(i,point,pixels) in enumerate(zip(ids,(a,b),(u,v))):
                    value=np.r_[point,pixels.ravel()]
                    if i in seen[side] and not np.allclose(seen[side][i],value,rtol=0,atol=1e-9):conflicts[side].add(i)
                    seen[side][i]=value
                valid.append(row)
            except (AttributeError,TypeError,ValueError):invalid+=1
        clean=[t for t in valid if t.source_feature not in conflicts[0] and t.target_feature not in conflicts[1]]
        return clean,dict(invalid_tracks=invalid,conflicting_identity_tracks=len(valid)-len(clean))

    def _reject_seed(self, reason):
        self._seed_rejections[reason]=self._seed_rejections.get(reason,0)+1
        return None

    def _consistent(self, pose, point, pixels):
        return _consistent(self.rig, self.config.pixel_gate, pose, point, pixels)

    def _expiring(self, transferred):
        """IDs losing their last active observation on this selected promotion."""
        if not self.config.eviction_aware_seeding or len(self.window) < self.config.window_size:
            return frozenset()
        remaining = set(list(self.window)[1:])
        return frozenset(j for j in self.keyframes[self.window[0]].observations
                         if j not in transferred and self.landmarks[j].state == 'active'
                         and not any(k in remaining and o.active
                                     for k, o in self.landmarks[j].observations.items()))

    def _seed(self, point, pixels, pose, expiring=frozenset()):
        if not np.isfinite(point).all() or point[2]<=0:return self._reject_seed('invalid_depth')
        world=(pose@np.r_[point,1.])[:3]
        if not self._consistent(pose,world,pixels):return self._reject_seed('stereo_reprojection')
        # Reserve only the post-slide capacity. Keep outgoing IDs in the
        # duplicate check until _add_keyframe commits the actual retirement.
        occupied = sum(l.state == 'active' and l.id not in expiring and
                       (not self.config.stable_lifecycle or l.tracking_state == 'eligible')
                       for l in self.landmarks.values())
        if occupied >= self.config.max_landmarks:
            return self._reject_seed('capacity')
        # Suppress duplicates of active but temporarily untracked landmarks.
        # Do not merge identities or claim relocalization from this check.
        for lm in self.landmarks.values():
            if lm.state!='active':continue
            try:
                if np.all(np.linalg.norm(self.rig.project(pose,lm.position)-pixels,axis=1)<self.config.duplicate_pixels):return self._reject_seed('duplicate_landmark')
            except ValueError:continue
        i=self._next_landmark;self._next_landmark+=1
        self.landmarks[i]=Landmark(i,world,last_seen_image_id=getattr(self,'_pending_image_id',None))
        return i

    def _refresh_tracking_eligibility(self,tracked,image_id):
        """Unobserved graph points keep identity/history, but release seed slots."""
        observed={lm for lm,uv in tracked.values()}
        for lm in self.landmarks.values():
            if lm.state!='active':lm.tracking_state='archived';continue
            if lm.id in observed:
                lm.tracking_state='eligible';lm.last_seen_image_id=image_id;lm.missed_frames=0;lm.visibility='observed'
            else:
                lm.tracking_state='dormant';lm.missed_frames+=1
                try:self.rig.project(self.current_pose,lm.position);lm.visibility='positive_depth_unobserved'
                except ValueError:lm.visibility='invalid_projection'

    def _duplicate(self, pixels, accepted):
        if not accepted:return False
        return bool(np.any(np.all(np.linalg.norm(np.asarray(accepted)-pixels,axis=2)<self.config.duplicate_pixels,axis=1)))

    def _add_keyframe(self, image_id, timestamp, tracked):
        k=self._next_keyframe;self._next_keyframe+=1
        key=Keyframe(k,image_id,timestamp,self.segment_id,self.current_pose.copy(),quality={'tracked_landmarks':len(tracked)})
        self.keyframes[k]=key;self.window.append(k)
        for lm_id,pixels in tracked.values():
            if lm_id in key.observations:continue
            obs=Observation(lm_id,k,pixels.copy());key.observations[lm_id]=obs
            self.landmarks[lm_id].observations[k]=obs
        while len(self.window)>self.config.window_size:
            self.keyframes[self.window.popleft()].active=False
        for lm in self.landmarks.values():
            if not any(k in self.window and o.active for k,o in lm.observations.items()):
                lm.state='retired'
                if self.config.stable_lifecycle:lm.tracking_state='archived'
        self.frames_since_keyframe=0
        return k

    def frame_poses(self):
        return [dict(image_id=r['image_id'],timestamp_ns=r['timestamp_ns'],segment_id=self.segment_id,
            pose=self.keyframes[r['anchor']].pose@r['relative']) for r in self.frames]

    def consume(self, source_id, target_id, source_time, target_time, increment, tracks, backend=None):
        args = source_id, target_id, source_time, target_time, increment, tracks, backend
        if not self.config.eviction_aware_seeding:
            return self._consume(*args)
        # Stage the opt-in transaction privately. An exception leaves the live
        # map intact. A normal BA rejection keeps the unoptimized VO update.
        from copy import deepcopy
        staged = deepcopy(self)
        result = staged._consume(*args)
        if result['active_landmarks'] > self.config.max_landmarks:
            raise RuntimeError('Landmark capacity exceeded')
        self.__dict__.update(staged.__dict__)
        return result

    def _consume(self, source_id, target_id, source_time, target_time, increment, tracks, backend):
        increment=rigid_transform(increment)
        if source_id==target_id:raise ValueError('Repeated image identity')
        if source_time is not None and target_time is not None and target_time<=source_time:raise ValueError('Non-increasing timestamps')
        if self.last_image_id is not None and source_id!=self.last_image_id:
            raise ValueError('Disconnected image identities require a new map')
        tracks,association_counts=self._validated_tracks(tracks)
        self._seed_rejections={};landmarks_before=len(self.landmarks)
        association_counts.update(duplicate_source_pixels=0,duplicate_target_pixels=0,
            duplicate_landmark_identity=0,geometry_rejected=0,duplicate_seed_pixels=0)
        if not self.window:
            self._pending_image_id=source_id
            accepted={};pixels=[]
            seed_tracks=tracks
            if self.config.balanced_seeding:
                from visual_slam.map_tracking import balanced_tracks
                seed_tracks=balanced_tracks(self.rig,tracks,True)
            for t in seed_tracks:
                if self._duplicate(t.source_pixels,pixels):
                    association_counts['duplicate_source_pixels']+=1;continue
                lm=self._seed(t.source_point,t.source_pixels,self.current_pose)
                if lm is not None:
                    accepted[t.source_feature]=(lm,t.source_pixels.copy());pixels.append(t.source_pixels)
            if not accepted:
                self.current_pose = self.current_pose @ increment
                self.last_image_id = target_id
                return dict(status='insufficient_map_support', keyframe_id=None,
                            tracked_landmarks=0, active_keyframes=0, active_landmarks=0,
                            pose=self.current_pose.copy(), association_counts=association_counts,
                            ba=dict(status='not_requested'))
            anchor=self._add_keyframe(source_id,source_time,accepted)
            self.frames.append(dict(image_id=source_id,timestamp_ns=source_time,anchor=anchor,relative=np.eye(4)))
            self.previous_tracks=accepted
        predicted=self.current_pose@increment
        self._pending_image_id=target_id
        tracking={'status':'disabled','accepted':False}
        if self.config.map_tracking:
            from visual_slam.map_tracking import estimate_map_pose
            tracking=estimate_map_pose(self,tracks)
        self.current_pose=tracking['pose'].copy() if tracking['accepted'] else predicted
        if tracking['accepted']:
            difference=np.linalg.inv(predicted)@self.current_pose
            tracking['vo_difference_translation_m']=float(np.linalg.norm(difference[:3,3]))
            tracking['vo_difference_rotation_deg']=float(np.degrees(Rotation.from_matrix(difference[:3,:3]).magnitude()))
        self.frames_since_keyframe+=1
        tracked={};used=set();pixels=[];ambiguous=0;rejected_targets=set()
        prior=[(lm,uv) for lm,uv in self.previous_tracks.values() if self.landmarks[lm].state=='active']
        prior_ids=np.array([lm for lm,uv in prior],dtype=int)
        prior_pixels=np.array([uv for lm,uv in prior]).reshape(-1,2,2)
        prediction_errors=[]
        # Persistent ID transfer requires unique source stereo proximity AND
        # projection consistency in both target cameras, not descriptor alone.
        for t in tracks:
            if self._duplicate(t.target_pixels,pixels):
                association_counts['duplicate_target_pixels']+=1;continue
            near=np.all(np.linalg.norm(prior_pixels-t.source_pixels,axis=2)<self.config.duplicate_pixels,axis=1)
            candidates=set(prior_ids[near].tolist())
            if len(candidates)>1:
                ambiguous+=1;rejected_targets.add(t.target_feature);continue
            if len(candidates)==1:
                lm=next(iter(candidates))
                try:prediction_errors.append(float(np.linalg.norm(self.rig.project(self.current_pose,self.landmarks[lm].position)-t.target_pixels)))
                except ValueError:pass
                if lm in used or not self._consistent(self.current_pose,self.landmarks[lm].position,t.target_pixels):
                    association_counts['duplicate_landmark_identity' if lm in used else 'geometry_rejected']+=1
                    rejected_targets.add(t.target_feature);continue
                tracked[t.target_feature]=(lm,t.target_pixels.copy());used.add(lm);pixels.append(t.target_pixels)
                self.landmarks[lm].tracked_frames+=1
        if self.config.stable_lifecycle:self._refresh_tracking_eligibility(tracked,target_id)
        last=self.keyframes[self.window[-1]]
        common=[np.linalg.norm(uv[0]-last.observations[lm].pixels[0]) for lm,uv in tracked.values() if lm in last.observations]
        angle=np.degrees(Rotation.from_matrix(last.pose[:3,:3].T@self.current_pose[:3,:3]).magnitude())
        coverage=len(tracked)/max(1,len(self.previous_tracks))
        promote=(self.frames_since_keyframe>=self.config.max_frame_gap or angle>=self.config.keyframe_rotation_deg or
                 (bool(common) and np.median(common)>=self.config.keyframe_pixels) or coverage<self.config.min_coverage)
        decision=dict(coverage=coverage,rotation_deg=float(angle),image_displacement_px=float(np.median(common)) if common else None)
        if self.config.geometric_keyframes:
            from visual_slam.map_tracking import keyframe_decision
            promote,decision=keyframe_decision(self,tracked)
        keyframe=None;ba={'status':'not_requested'}
        if promote and tracks:
            expiring = self._expiring(used)
            seed_tracks=tracks
            if self.config.balanced_seeding:
                from visual_slam.map_tracking import balanced_tracks
                seed_tracks=balanced_tracks(self.rig,tracks,False)
            for t in seed_tracks:
                if t.target_feature in tracked or t.target_feature in rejected_targets:continue
                if self._duplicate(t.target_pixels,pixels):
                    association_counts['duplicate_seed_pixels']+=1;continue
                lm=self._seed(t.target_point,t.target_pixels,self.current_pose,
                              **({'expiring': expiring} if expiring else {}))
                if lm is not None:
                    tracked[t.target_feature]=(lm,t.target_pixels.copy());pixels.append(t.target_pixels)
        if promote and tracked:
            keyframe=self._add_keyframe(target_id,target_time,tracked)
            if self.config.eviction_aware_seeding:
                association_counts['expiring_ids'] = sorted(expiring)
                if any(self.landmarks[j].state != 'retired' for j in expiring):
                    raise RuntimeError('Reserved landmark did not expire')
            if backend is not None:
                ba=backend.optimize(self);self.optimizations.append(ba)
                self.current_pose=self.keyframes[keyframe].pose.copy()
        anchor=self.window[-1]
        self.frames.append(dict(image_id=target_id,timestamp_ns=target_time,anchor=anchor,
            relative=np.linalg.inv(self.keyframes[anchor].pose)@self.current_pose))
        self.previous_tracks={i:(lm,uv) for i,(lm,uv) in tracked.items() if self.landmarks[lm].state=='active' and
            (keyframe is None or self.keyframes[keyframe].observations[lm].active)}
        if self.config.stable_lifecycle:
            accepted_ids={lm for lm,uv in self.previous_tracks.values()}
            for lm in self.landmarks.values():
                if lm.tracking_state=='eligible' and lm.id not in accepted_ids:
                    lm.tracking_state='dormant' if lm.state=='active' else 'archived'
                    lm.visibility='rejected_observation';lm.missed_frames=max(1,lm.missed_frames)
        self.last_image_id=target_id
        association_counts.update(ambiguous=ambiguous,rejected_target_features=len(rejected_targets),
            new_landmarks=len(self.landmarks)-landmarks_before,seed_rejections=self._seed_rejections.copy())
        return dict(status='mapped' if len(self.previous_tracks)>=self.config.min_shared else 'insufficient_map_support',keyframe_id=keyframe,tracked_landmarks=len(self.previous_tracks),ambiguous_associations=ambiguous,
            association_counts=association_counts,
            map_tracking=tracking,keyframe_decision=decision,
            lifecycle_counts={s:sum(l.tracking_state==s for l in self.landmarks.values()) for s in ('eligible','dormant','archived')} if self.config.stable_lifecycle else None,
            active_keyframes=len(self.window),active_landmarks=sum(l.state=='active' for l in self.landmarks.values()),
            prediction_residual_median_px=float(np.median(prediction_errors)) if prediction_errors else None,
            ba=ba,pose=self.current_pose.copy())


class StereoMappingPipeline:
    """Explicit opt-in wrapper. VO stays independent; no GT or recovery backend."""
    def __init__(self, vo, config=None, backend=None):
        if vo.pose_frame!='left_optical_camera':raise ValueError('Mapping requires left optical output')
        self.vo=vo;vo.export_mapping_data=True;self.config=config or MapConfig();self.backend=backend
        vo.mapping_config = self.config
        self.maps=[];self.current=None;self.lost=False

    def process_frame_pair(self,*images,frame_info=None):
        result=self.vo.process_frame_pair(*images,frame_info=frame_info)
        if not result['success']:
            self.lost=True
            return {'vo':result,'mapping':{'status':'tracking_failed','pose':None}}
        if self.current is None or self.lost or self.current.segment_id!=result['segment_id'] or self.current.last_image_id!=result['source_frame_id']:
            self.current=LocalMap(StereoRig.from_cahv(self.vo.left_camera,self.vo.right_camera),result['segment_id'],self.config)
            self.maps.append(self.current);self.lost=False
        mapped=self.current.consume(result['source_frame_id'],result['target_frame_id'],result['source_timestamp_ns'],
            result['target_timestamp_ns'],result['transformation_matrix'],result.get('mapping_tracks',[]),self.backend)
        return {'vo':result,'mapping':mapped}
