"""Coexistence check for the isolated research environment."""
import sys
import importlib.metadata as metadata
from pathlib import Path
import numpy as np

if sys.argv[1]=='gtsam-first':
    import gtsam
import cv2 as cv
import cv2.xfeatures2d
import scipy
import gtsam
from scipy.linalg import norm
from visual_slam.feature_extraction import OptimizedASIFTMatcher
from visual_slam import local_mapping, local_ba
assert "sklearn" not in sys.modules and "visual_slam.place_recognition" not in sys.modules

assert Path(sys.prefix).name=='moon-kitti-ba'
for m in (cv,scipy,gtsam,np):
    assert Path(m.__file__).is_relative_to(sys.prefix)
    print(m.__name__,m.__file__)
print(sys.version,np.__version__,scipy.__version__,cv.__version__,metadata.version('gtsam'))
assert (np.__version__,cv.__version__,metadata.version('gtsam'))==('2.2.6','4.12.0','4.3.0')
cv.setNumThreads(1)
cv.setRNGSeed(42)
image = np.random.default_rng(42).integers(0,256,(256,256),dtype=np.uint8)
warped = cv.warpAffine(image,cv.getRotationMatrix2D((128,128),5,1),(256,256))
kp,d = cv.SIFT_create().detectAndCompute(warped,None)
assert len(kp)>10 and len(cv.FlannBasedMatcher().knnMatch(d,d,k=2))==len(kp)
X = np.random.default_rng(1).uniform([-1,-1,3],[1,1,8],(80,3))
K = np.array([[707.,0,600],[0,707.,180],[0,0,1]])
p = gtsam.Pose3(gtsam.Rot3.Ry(.01),np.array([0.,0.,.3]))
uv = cv.projectPoints(X,np.array([0.,.01,0.]),p.translation(),K,None)[0]
ok,r,t,mask = cv.solvePnPRansac(X,uv,K,None)
assert ok and norm(p.translation()-t.ravel())<1e-5 and len(mask)==80
cam = gtsam.PinholeCameraCal3_S2(p.inverse(),gtsam.Cal3_S2(707,707,0,600,180))
np.testing.assert_allclose([cam.project(x) for x in X],uv[:,0],atol=1e-9,rtol=0)
assert cv.xfeatures2d.BriefDescriptorExtractor_create().compute(image,kp)[1].size
P = K @ np.eye(3,4)
Q = P.copy()
Q[0,3] = -707*.54
right = cv.projectPoints(X,np.array([0.,.01,0.]),p.translation()-[.54,0,0],K,None)[0]
h = cv.triangulatePoints(P,Q,uv[:,0].T,right[:,0].T)
np.testing.assert_allclose((h[:3]/h[3]).T,[p.transformFrom(x) for x in X],atol=1e-9)
graph = gtsam.NonlinearFactorGraph()
values = gtsam.Values()
values.insert(1,gtsam.Pose3())
for x,y in zip(X,uv[:,0]):
    graph.add(gtsam.GenericProjectionFactorCal3_S2(y,gtsam.noiseModel.Unit.Create(2),
              1,2+graph.size(),cam.calibration()))
    key = graph.size()+1
    values.insert(key,x)
    graph.add(gtsam.PriorFactorPoint3(key,x,gtsam.noiseModel.Isotropic.Sigma(3,.001)))
result = gtsam.LevenbergMarquardtOptimizer(graph,values).optimize()
assert graph.error(result)<1e-9 and result.atPose3(1).equals(p.inverse(),1e-6)
print('PASS',sys.argv[1],len(kp),'SIFT',len(mask),'PnP',graph.error(result),'graph error')
