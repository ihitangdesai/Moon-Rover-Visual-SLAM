"""Independent post-fit audit of archived row identities, scoring and support."""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

from tools.lusnar_pnp_depth import jacobian
from tools.lusnar_depth_validation import read, save_csv


def main(v,out):
    if not __debug__:
        raise RuntimeError("Assertions required")
    a = out/'analysis'
    fits = read(a/'fits.json')
    prior = v/'cross_dataset_rotation_20261207/lusnar_controls_412/captures'
    fig,axes = plt.subplots(2,2,figsize=(12,6.6),layout="constrained")
    audit = []
    K = np.array([[610.17784,0,512],[0,610.17784,512],[0,0,1.]])
    for col,(label,items) in enumerate(fits.items()):
        for item in items:
            i = item['index']
            with np.load(a/f'{i:04d}.npz') as archive:
                data = dict(archive)
            ids = np.load(out/'ids'/f'{i:04d}.npy')
            np.testing.assert_array_equal(ids,data['ids'])
            with np.load(prior/label/f'{i:04d}.npz') as raw:
                for key,saved in [('uv0','corr_uv0'),('uv1','corr_uv1'),('xyz_mm','corr_xyz0_mm')]:
                    np.testing.assert_array_equal(data[key],raw[saved])
            common,train,test = [data[k] for k in ('common','train','test')]
            assert not (train & test).any() and not ((train|test)&~common).any()
            assert np.array_equal(common,data['good'] & ~data['edge'])
            for j in (0,1):
                assert not set(ids[train,j]).intersection(ids[test,j])
                points = np.rint(data['uv'+str(j)])
                assert not set(map(tuple,points[train])).intersection(map(tuple,points[test]))
            models = {k:data[x]/1000 for k,x in zip('ABC',['xyz_mm','B_mm','C_mm'])}
            np.testing.assert_array_equal(models['B'][:,2],models['A'][:,2])
            for k in 'BC':
                p = models[k][common]@K.T
                np.testing.assert_allclose(p[:,:2]/p[:,2,None],data['uv0'][common],atol=1e-10,rtol=0)
            peak = 0.
            for name,f in item['fits'].items():
                target = test if name.startswith('hold_') else common
                fit = train if name.startswith('hold_') else common
                if name=='full':
                    fit = np.ones_like(common)
                assert f['n']==int(sum(fit)) and fit[f['ransac']].all()
                D = np.array(f['D'])
                P = np.linalg.inv(D)
                for k,model in models.items():
                    y = model@P[:3,:3].T+P[:3,3]
                    p = y@K.T
                    err = np.linalg.norm(p[:,:2]/p[:,2,None]-data['uv1'],axis=1)
                    peak = max(peak,float(max(abs(err[target]-data[name+'_'+k+'_px']))))
                    if k==('A' if name=='full' else name[-1]):
                        np.testing.assert_array_equal(np.flatnonzero(fit&(err<8)&(y[:,2]>0)),f['final'])
                    if name=='B' and k=='B':
                        sub = y[common][::50]
                        def pixel(d):
                            uvw = (Rotation.from_rotvec(d[3:]).apply(sub)+d[:3])@K.T
                            return uvw[:,:2]/uvw[:,2,None]
                        numeric = np.stack([(pixel(d)-pixel(-d))/2e-6 for d in np.eye(6)*1e-6],axis=2)
                        jac_max = abs(numeric-jacobian(sub)).max()
                        assert jac_max<1e-5
            assert peak<1e-8
            audit.append(dict(source=i,max_score_error_px=peak,max_jac_difference=jac_max,
                              unique_source_ids=len(set(ids[common,0])),unique_target_ids=len(set(ids[common,1]))))
        x = [str(i['index']) for i in items]
        for key,color in zip(['full','A','B','C'],['#8a8d94','#164584','#bc5025','#008271']):
            line = [i['fits'][key] for i in items]
            axes[0,col].plot(x,[f['deg'] for f in line],'.-',color=color,label=key)
        for u,w,color in [('A','B','#bc5025'),('B','C','#008271')]:
            vals = []
            for item in items:
                l,r = [np.array(item['fits'][k]['D'])[:3,:3] for k in (u,w)]
                vals.append(np.degrees(Rotation.from_matrix(l.T@r).magnitude()))
            axes[1,col].plot(x,vals,'.-',color=color,label=u+' → '+w)
        axes[0,col].set_title(['Near-stationary','Moving'][col])
        axes[0,col].set_ylabel('Increment magnitude (°)')
        axes[1,col].set_ylabel('Change between estimates (°)')
        axes[1,col].set_xlabel('Source image index')
        for ax in axes[:,col]:
            ax.grid(axis='y',alpha=.25)
            ax.legend(ncol=2,fontsize=8)
    save_csv(a/'audit.csv',audit)
    with (a/'comparison.png').open('xb') as f:
        fig.savefig(f,dpi=150,format='png')
    print('Maximum score and Jacobian differences',max(x['max_score_error_px'] for x in audit),
          max(x['max_jac_difference'] for x in audit))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
