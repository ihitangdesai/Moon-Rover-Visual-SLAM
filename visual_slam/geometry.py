"""Column-vector transforms: T_A_B maps B coordinates into A; metres."""
import numpy as np


def rigid_transform(T):
    T=np.asarray(T,dtype=float)
    if (T.shape!=(4,4) or not np.isfinite(T).all() or
        not np.allclose(T[3],[0,0,0,1],atol=1e-10) or
        not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-8) or
        not np.isclose(np.linalg.det(T[:3,:3]),1.,atol=1e-8)):
        raise ValueError('Expected a finite proper SE(3) transform in metres')
    return T.copy()


def convert_increment(T_Fprev_Fnext,T_output_F):
    """Full conjugation includes the camera lever arm; no fitted correction."""
    G=rigid_transform(T_output_F)
    return G@rigid_transform(T_Fprev_Fnext)@np.linalg.inv(G)
