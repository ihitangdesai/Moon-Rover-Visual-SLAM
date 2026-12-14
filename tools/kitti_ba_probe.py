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
print('PASS',sys.argv[1],len(kp),'SIFT',len(mask),'PnP')
