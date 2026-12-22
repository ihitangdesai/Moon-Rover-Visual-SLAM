"""How far sideways the rover's path can be off, in the worst case it plans for. See LOOP_CLOSURE_PLAN.md, drift estimate D.

Poses are camera to world in metres, world z vertical. The numbers come from the used routes Moon_1 to 4 through
tools/drift_fit.py. The estimator only ever gets the fixed numbers.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DriftModel:
    steady: tuple  # turn, tilt, roll in rad per metre, largest of any route and seed
    walk: tuple  # variance of turn, tilt, roll in rad^2 per metre
    length: float  # steady length error, as a share
    position: float  # position variance in m^2 per metre
    safety: float = 1.5

    def worst(self, poses):
        """Worst sideways error of the last pose as seen from each earlier one, in metres. The last entry is 0."""
        poses = np.asarray(poses, float)
        p, ahead = poses[:, :3, 3], poses[:-1, :2, 2]
        ahead = ahead/np.linalg.norm(ahead, axis=1, keepdims=True)
        s, r = np.linalg.norm(np.diff(p, axis=0), axis=1), p[-1]-p[1:]
        tail = lambda x: np.cumsum(x[::-1], 0)[::-1]
        size = lambda x: np.linalg.norm(tail(x), axis=1)
        right = np.c_[-ahead[:, 1], ahead[:, 0]]
        lift = (s*r[:, 2])[:, None]
        steady = (self.steady[0]*size(s[:, None]*r[:, :2])+self.steady[1]*size(lift*right)+self.steady[2]*size(lift*ahead)
                  + self.length*np.linalg.norm(p[-1, :2]-p[:-1, :2], axis=1))
        var = tail(self.walk[0]*s*(r[:, :2]**2).sum(1)+(self.walk[1]+self.walk[2])*s*r[:, 2]**2+self.position*s)
        return np.r_[self.safety*steady+3*np.sqrt(var), 0.]

    def edge_covariance(self, pose, length):
        """6x6 (rotation, position) of one motion of this length in camera axes, for spreading a correction."""
        ahead = np.r_[pose[:2, 2], 0]/np.linalg.norm(pose[:2, 2])
        axes = np.stack([[0, 0, 1.], [-ahead[1], ahead[0], 0], ahead], 1)
        turn = pose[:3, :3].T @ axes
        out = np.zeros((6, 6))
        length = max(length, .01)  # a rover that stood still
        out[:3, :3] = turn @ np.diag([length*(v+100*b*b) for v, b in zip(self.walk, self.steady)]) @ turn.T
        out[3:, 3:] = np.eye(3)*length*self.position
        return out


# From tools/drift_fit.py on Moon_1 to 4, five seeds, 2026-12-22 (loop_closure_v1/stage1/drift_fit.json).
LUNAR = DriftModel(steady=(3.740410941879121e-05, 4.343418681848323e-05, 7.620158925937401e-05),
                   walk=(1.7847549946528095e-08, 3.2096747503718575e-07, 5.525598720502578e-07),
                   length=0.0004951757172028628, position=3.275717800291786e-06)
