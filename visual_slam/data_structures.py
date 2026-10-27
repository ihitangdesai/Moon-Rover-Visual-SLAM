"""
Data structures (@dataclass types) used throughout the Visual SLAM system.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class PlaceDescriptor:
    """Container for place descriptor data."""
    place_id: int
    descriptors: np.ndarray
    pose: np.ndarray
    timestamp: float
    feature_count: int


@dataclass
class LoopClosureCandidate:
    """Container for loop closure candidate data."""
    current_frame_id: int
    matched_frame_id: int
    similarity_score: float
    spatial_distance: float
    temporal_distance: int
    relative_pose: Optional[np.ndarray] = None
    confidence: float = 0.0


@dataclass
class PoseGraphEdge:
    """Container for pose graph edge data."""
    from_id: int
    to_id: int
    relative_pose: np.ndarray
    information: np.ndarray
    edge_type: str


@dataclass
class CAHVCamera:
    """CAHV Camera Model with proper coordinate handling."""
    C: np.ndarray
    A: np.ndarray
    H: np.ndarray
    V: np.ndarray

    def _optical_decomposition(self):
        """Decompose CAHV projection as K R_CF (X_F-C), invariant to common scale.

        Choose optical y from V's transverse component, z from A, x=y cross z.
        H's remaining y component is pinhole skew. This fixes camera roll using
        H/V rather than inventing it from A alone. C is stored in millimetres.
        """
        C,A,H,V=(np.asarray(v,dtype=float) for v in (self.C,self.A,self.H,self.V))
        if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (C,A,H,V)):
            raise ValueError('Invalid CAHV vectors')
        norm=np.linalg.norm(A)
        if norm<=0:raise ValueError('Zero CAHV optical axis')
        z=A/norm;h=H/norm;v=V/norm
        cx,cy=float(h@z),float(v@z)
        vy=v-cy*z;fy=np.linalg.norm(vy)
        if fy<=1e-12:raise ValueError('Degenerate vertical projection')
        y=vy/fy;x=np.cross(y,z)
        fx,skew=float(h@x),float(h@y)
        if fx<=1e-12:raise ValueError('Degenerate or reflected CAHV pixel axes')
        K=np.array([[fx,skew,cx],[0.,fy,cy],[0.,0.,1.]])
        T=np.eye(4);T[:3,:3]=np.column_stack([x,y,z]);T[:3,3]=C/1000.
        return K,T

    def intrinsics_from_cahv(self):
        return self._optical_decomposition()[0]

    def optical_pose(self):
        """Return ^F T_C, optical camera to CAHV reference, translation in metres."""
        return self._optical_decomposition()[1]

    def cahv_to_gtsam_pose(self):
        import gtsam
        T=self.optical_pose()
        return gtsam.Pose3(gtsam.Rot3(T[:3,:3]),T[:3,3])

    def to_gtsam_camera(self) -> 'gtsam.PinholeCameraCal3_S2':
        """Convert CAHV to GTSAM PinholeCamera."""
        from visual_slam import GTSAM_AVAILABLE
        import gtsam
        if not GTSAM_AVAILABLE:
            raise ImportError("GTSAM not available for camera conversion")

        K = self.intrinsics_from_cahv()
        cal = gtsam.Cal3_S2(K[0,0], K[1,1], K[0,1], K[0,2], K[1,2])
        pose = self.cahv_to_gtsam_pose()

        return gtsam.PinholeCameraCal3_S2(pose, cal)

    def project_point(self, point_3d: np.ndarray) -> np.ndarray:
        """Project 3D point to image coordinates using CAHV model."""
        w = point_3d - self.C
        depth = np.dot(w, self.A)

        if depth <= 1e-6:
            return np.array([np.nan, np.nan])

        u = np.dot(w, self.H) / depth
        v = np.dot(w, self.V) / depth

        return np.array([u, v])

    def unproject_ray(self, image_point: np.ndarray):
        """Unproject image point to 3D ray using CAHV model."""
        u, v = image_point

        H_term = self.H - u * self.A
        V_term = self.V - v * self.A

        ray_dir = np.cross(H_term, V_term)
        ray_dir_norm = np.linalg.norm(ray_dir)

        if ray_dir_norm < 1e-10:
            ray_dir = self.A
        else:
            ray_dir = ray_dir / ray_dir_norm

        if np.dot(ray_dir, self.A) < 0:
            ray_dir = -ray_dir

        return self.C, ray_dir
