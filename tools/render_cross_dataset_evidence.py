"""Saved-capture geometry and image panels; no new features or pose estimates."""
import argparse,json,sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.spice_dataset import SpiceDataset


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--research',required=True)
    a=p.parse_args();root=Path(a.research);out=root/'supporting_evidence';out.mkdir(exist_ok=False)
    d=SpiceDataset(a.dataset)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(14,6))
    ims=[d.frames[i].load()[0] for i in range(13,17)]
    for ax,i,im in zip(axes[0],range(13,17),ims):ax.imshow(im,cmap='gray',vmin=0,vmax=255);ax.set_title(f'Published frame {i}');ax.axis('off')
    for j in range(3):
        delta=np.abs(ims[j+1].astype(float)-ims[j]);axes[1,j].imshow(delta,cmap='magma',vmin=0,vmax=100)
        axes[1,j].set_title(f'{13+j}→{14+j} absolute difference\nmean {delta.mean():.3f} gray levels');axes[1,j].axis('off')
    with np.load(root/'spice_offline/flow_14.npz') as z:
        good=z['accepted'];x=z['source'][good][::20];v=(z['target']-z['source'])[good][::20]
    axes[1,3].imshow(ims[1],cmap='gray',vmin=0,vmax=255)
    axes[1,3].quiver(x[:,0],x[:,1],v[:,0]*20,v[:,1]*20,color='lime',angles='xy',scale_units='xy',scale=1)
    axes[1,3].set_title('14→15 accepted diagnostic LK\narrows ×20, every 20th point');axes[1,3].axis('off')
    fig.tight_layout();fig.savefig(out/'spice_13_to_16_images.png',dpi=150);plt.close(fig)
    result={}
    for label in ('static','moving'):
        residuals=[[],[]];depth=[]
        for path in sorted((root/'lusnar_controls_412/captures'/label).glob('*.npz')):
            with np.load(path) as z:
                for i in (0,1):
                    xyz=z[f'tri_{i}_xyz_mm']/1000;depth.extend(xyz[:,2].tolist())
                    for side in (0,1):
                        camera=xyz-np.array([side*.31,0,0]);uv=camera[:,:2]/camera[:,2,None]*610.17784+512
                        obs=z[f'tri_{i}_uv_'+('left' if side==0 else 'right')]
                        residuals[side].extend(np.linalg.norm(uv-obs,axis=1).tolist())
        def quantiles(x):return dict(count=len(x),mean=float(np.mean(x)),median=float(np.median(x)),p95=float(np.percentile(x,95)))
        result[label]=dict(left_px=quantiles(residuals[0]),right_px=quantiles(residuals[1]),depth_m=quantiles(depth),positive_depth=sum(x>0 for x in depth))
    (out/'lusnar_stereo_geometry.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
