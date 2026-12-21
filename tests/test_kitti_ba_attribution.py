import numpy as np
from scipy.spatial.transform import Rotation
import pytest
from tools.kitti_ba_attribution import decompose, propagated, predict, project, close


def pose(axis,angle,p):
    t=np.eye(4)
    t[:3,:3]=Rotation.from_euler(axis,angle,degrees=True).as_matrix()
    t[:3,3]=p
    return t


def test_noncommuting_update_transport():
    i=np.eye(4)
    u=pose('z',90,[1,0,0])
    v=pose('x',90,[0,1,0])
    w=pose('y',45,[0,0,2])
    corr=pose('y',90,[1,0,0])
    a=np.array([i,u,u@v,u@v@w])
    b=np.array([i,u@corr,u@corr@v,u@corr@v@w])
    close(b[1,:3,3],[1,1,0])
    close(propagated(a,u,b[1],1),b[1:,:3,3]-a[1:,:3,3])
    parts=decompose(a,b)
    close(parts['T'],[[0,0,0]]+[[0,1,0]]*3)
    close(parts['R'][-1],(u@corr@v@w-u@v@w)[:3,3]-[0,1,0])
    assert not np.allclose(u@corr,corr@u)


def test_order_interaction_and_exact():
    i=np.eye(4)
    a=np.array([i,i,pose('x',0,[1,0,0])])
    t=pose('z',90,[0,0,0])
    b=np.array([i,t,t@pose('y',0,[2,0,0])])
    s=decompose(a,b)
    close(s['R'][-1],[-1,1,0])
    close(s['T'][-1],[0,1,0])
    close(s['T_first'][-1],[1,0,0])
    close(decompose(b,b)['total'],np.zeros((3,3)))


def test_stereo_and_body_pose():
    g=pytest.importorskip('gtsam')
    t=pose('y',90,[2,3,4])
    p=np.array([12.,4.,3.])
    left=g.Pose3(t)
    close(left.transformTo(p),[1,1,10])
    right=left.compose(g.Pose3(g.Rot3(),np.array([.5,0,0])))
    close(right.transformTo(p),[.5,1,10])
    k=np.diag([100.,100.,1.])
    P=np.stack([np.c_[k,[0,0,0]],np.c_[k,[-50,0,0]]])
    close(project(t,p,P)[1],[[10,10],[5,10]])
    close(predict(t,right.matrix(),np.array([[1.,1,10,5,10]]),k),[0])
    with pytest.raises(AssertionError):
        predict(t,t,np.array([[1.,1,-1,0,0]]),k)
