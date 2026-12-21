"""Offline reference check and figure. No optimizer calls."""
from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tools.kitti_dataset import sha
from tools.kitti_evaluate import poses


def main(p,q):
    ref=Path('/mnt/e/KITTI-Odometry/verified/data_odometry_poses/dataset/poses/04.txt')
    assert sha(ref)=='4e1e0a630543706d76904b45f6ee2dbfa8b03b6e4319d6fc268ef302062806e1'
    g=poses(ref,271)[:41]
    g=np.linalg.inv(g[0])@g
    z=np.load(p/'verified/available_poses.npz')
    np.testing.assert_array_equal(g,z['reference'])
    print('GT exact after published rotation rounding normalization')
    fig,ax=plt.subplots(3,1,figsize=(10,8),sharex=True,layout='constrained')
    def table(name):
        with open(q/'results'/(name+'.csv')) as f:
            return list(csv.DictReader(f))
    for name,lab,color in [('A','VO','#1f567a'),('B1_online','Online BA','#a36c20'),
                           ('B1_retro','Retrospective BA','#007967')]:
        v=z[name]
        pos=np.linalg.norm(v[:,:3,3]-g[:,:3,3],axis=1)
        d=np.linalg.inv(v[:-1])@v[1:]
        t=np.linalg.inv(g[:-1])@g[1:]
        r=d[:,:3,:3].transpose(0,2,1)@t[:,:3,:3]
        a=np.rad2deg(np.arccos(np.clip((np.trace(r,axis1=1,axis2=2)-1)/2,-1,1)))
        print(lab,'ATE, RPE m and deg',np.sqrt(np.mean(pos**2)),
              np.sqrt(np.mean(np.sum((d[:,:3,3]-t[:,:3,3])**2,axis=1))),np.sqrt(np.mean(a**2)))
        ax[0].plot(pos,label=lab,color=color)
    ax[0].legend()
    ax[0].set_ylabel('Position error (m)')
    u=table('updates')
    x=[int(r['frame']) for r in u]
    y=np.array([float(r['shift_z'])*100 for r in u])
    ax[1].bar(x,y,color=np.where(y>0,'#bb462c','#007967'))
    ax[1].set_ylabel('Immediate BA shift\ninitial camera Z (cm)')
    h=np.array([float(r['p90']) for r in table('held')]).reshape(3,40)
    y=h[2]-h[0]
    ax[2].bar(range(1,41),y,color=np.where(y>0,'#bb462c','#007967'))
    ax[2].set_ylabel('Held P90 change (px)\nretrospective minus VO')
    ax[2].set_xlabel('Target frame')
    for a in ax:
        a.axhline(0,lw=.6,c='black')
        a.grid(axis='y',alpha=.2)
    fig.suptitle('KITTI 04   /   Local BA improves orientation but increases position error')
    fig.savefig(q/'audit.png',dpi=160)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
