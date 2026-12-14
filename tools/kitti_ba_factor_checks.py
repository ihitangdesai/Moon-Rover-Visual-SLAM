"""Independent synthetic GTSAM API checks. No application, OpenCV or data dependencies."""
import unittest
import numpy as np
import gtsam as g

K = np.array([[707.0912,0,601.8873],[0,707.0912,183.1104],[0,0,1.]])
CAL = g.Cal3_S2(707.0912,707.0912,0.,601.8873,183.1104)
BASE = 379.8145/707.0912
X = g.symbol_shorthand.X
L = g.symbol_shorthand.L


def pixel(pose,p,camera):
    T = pose.matrix()
    q = T[:3,:3].T@(p-T[:3,3])-np.array([BASE*camera,0,0])
    if q[2]<=0:
        raise ValueError('behind camera')
    return (K@q)[:2]/q[2]


def factor(j,k,camera,uv,robust=True):
    noise = g.noiseModel.Isotropic.Sigma(2,1.)
    if robust:
        noise = g.noiseModel.Robust.Create(g.noiseModel.mEstimator.Huber.Create(1.345),noise)
    E = g.Pose3(g.Rot3(),np.array([BASE*camera,0.,0.]))
    return g.GenericProjectionFactorCal3_S2(uv,noise,X(j),L(k),CAL,True,False,E)


class GtsamFactors(unittest.TestCase):
    def test_residual_and_jacobians(self):
        T = g.Pose3.Expmap(np.array([.05,-.08,.01,.2,.3,.7]))
        p = np.array([1.,-.7,9.])
        values = g.Values()
        values.insert(X(0),T)
        values.insert(L(0),p)
        for eye in [0,1]:
            z = pixel(T,p,eye)
            f = factor(0,0,eye,z+[.6,-.8],False)
            A,b = f.linearize(values).jacobian()
            np.testing.assert_allclose(b,[.6,-.8],atol=1e-10)
            self.assertAlmostEqual(f.error(values),.5)
            def project(d):
                return pixel(T.retract(d[:6]),p+d[6:],eye)
            D = np.column_stack([(project(d)-project(-d))/2e-6 for d in np.eye(9)*1e-6])
            print('camera',eye,'max Jacobian difference',abs(D-A).max())
            np.testing.assert_allclose(A,D,rtol=0,atol=1e-6)

    def test_outlier_and_cheirality(self):
        values = g.Values()
        values.insert(X(0),g.Pose3())
        p = np.array([0.,0.,6.])
        values.insert(L(0),p)
        z = pixel(g.Pose3(),p,0)+[12,0]
        self.assertAlmostEqual(factor(0,0,0,z).error(values),1.345*(12-.5*1.345))
        self.assertAlmostEqual(factor(0,0,0,z,False).error(values),72.)
        bad = g.Values()
        bad.insert(X(0),g.Pose3())
        bad.insert(L(0),-p)
        with self.assertRaises(RuntimeError):
            factor(0,0,0,z).error(bad)

    def verify_scene(self,perturb,sigma):
        rng = np.random.default_rng(711)
        points = rng.uniform([-3,-1.5,6],[3,1.5,14],(36,3))
        poses = [g.Pose3.Expmap(j*np.array([.01,-.03,.005,.3,.01,.2])) for j in range(3)]
        graph,initial = g.NonlinearFactorGraph(),g.Values()
        for j,T in enumerate(poses):
            initial.insert(X(j),T.retract(perturb*rng.normal(0,[.005]*3+[.03]*3)) if j else T)
        graph.add(g.NonlinearEqualityPose3(X(0),poses[0]))
        for k,p in enumerate(points):
            initial.insert(L(k),p+perturb*rng.normal(0,.04,3))
            for j,T in enumerate(poses):
                for eye in (0,1):
                    graph.add(factor(j,k,eye,pixel(T,p,eye)+rng.normal(0,sigma,2)))
        settings = g.LevenbergMarquardtParams()
        settings.setMaxIterations(30)
        solver = g.LevenbergMarquardtOptimizer(graph,initial,settings)
        result = solver.optimize()
        def errors(v):
            ds = [T.localCoordinates(v.atPose3(X(j))) for j,T in enumerate(poses)]
            return np.array([max(np.linalg.norm(d[:3]) for d in ds),
                             max(np.linalg.norm(d[3:]) for d in ds),
                             np.mean([np.linalg.norm(v.atPoint3(L(k))-p) for k,p in enumerate(points)])])
        print('perturb',perturb,'sigma',sigma,'iterations',solver.iterations(),
              'objective',graph.error(initial),graph.error(result),'errors rad,m,m',errors(initial),errors(result))
        np.testing.assert_allclose(result.atPose3(X(0)).matrix(),np.eye(4),atol=1e-10)
        self.assertLess(solver.iterations(),30)
        self.assertLessEqual(graph.error(result),graph.error(initial)+1e-9)
        if perturb:
            self.assertTrue(np.all(errors(result)<errors(initial)))
        if not sigma:
            self.assertLess(max(errors(result)),1e-8)

    def test_exact(self):
        self.verify_scene(0,0)

    def test_known_motion(self):
        self.verify_scene(1,0)

    def test_noisy(self):
        self.verify_scene(1,.1)


if __name__=='__main__':
    unittest.main(verbosity=2)
