"""Additional axis, residual, runtime and bounded-cache accounting."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.analyze_frontend_capture import quantiles


def main():
    p=argparse.ArgumentParser()
    for k in ('root','dataset','output'):p.add_argument('--'+k,required=True)
    args=p.parse_args();root=Path(args.root);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    s=json.loads((root/'comparison_final/summary.json').read_text());pairs=json.loads((root/'comparison_final/translation_pairs.json').read_text())
    report=dict(axis_diagnostics={},runtime={},localization={},image_tracking={})
    for label in ('baseline','candidate'):
        v=np.array(s['translation']['methods'][label]['rotation']['per_step_reference_rotvec_deg'])
        _,sing,V=np.linalg.svd(v-v.mean(axis=0),full_matrices=False);axis=V[0]
        if axis[1]<0:axis=-axis
        z=v@axis;res=np.array([r[label]['quality']['signed_residual_mean_px'] for r in pairs])
        report['axis_diagnostics'][label]=dict(principal_axis_optical=axis.tolist(),principal_variance_fraction=float(sing[0]**2/(sing@sing)),
            lag1_signed_axis_correlation=float(np.corrcoef(z[:-1],z[1:])[0,1]),
            residual_mean_u_v_correlation_with_rotation_y=np.corrcoef(np.column_stack([v[:,1],res]).T)[0,1:].tolist(),
            mean_residual_range_px=dict(min=res.min(axis=0).tolist(),max=res.max(axis=0).tolist()),
            median_residual_px=float(np.median([r[label]['quality']['residual_median_px'] for r in pairs])))
        records=[json.loads(f.read_text()) for f in sorted((root/f'timing_{label}'/'validation_sustained').glob('[0-9]*.json'))]
        assert len(records)==2
        report['runtime'][label]=dict(frontend_seconds=[r['frontend_wall_s'] for r in records],
            feature_seconds=[sum(r['timings']['feature_extraction']) for r in records],
            descriptor_buffer_bytes_for_four_images=[sum(len(np.load(root/f'timing_{label}/validation_sustained/{r["index"]:04d}.npz')[f'features_{i}_uv'])*128*4 for i in range(4)) for r in records],
            note='Both use identical four-image extraction cache. First pair cold, second overlaps. Descriptor byte count excludes keypoint objects, temporary views and allocator/RSS overhead.')
    sweep=json.loads((root/'sift_precision_sweep.json').read_text())
    report['localization']['sweep']=sweep['results'];report['localization']['opencv']=sweep['opencv']
    lk=json.loads((root/'image_probes/lk_pairs.json').read_text())
    report['image_tracking']=dict(fb_median_error_px=quantiles([r['fb_error_px']['median'] for r in lk]),
        lk_minus_sift_median_px=quantiles([r['lk_minus_sift_magnitude_px']['median'] for r in lk]),
        lk_minus_sift_mean_vectors_px=[r['lk_minus_sift_mean_px'] for r in lk])
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    # Same target images and grid for baseline/candidate. These are residuals
    # after pose fitting, never ground-truth optical flow.
    fig,axes=plt.subplots(2,2,figsize=(12,11),layout='constrained')
    for row,r in enumerate(pairs[:2]):
        im=cv2.imread(str(Path(args.dataset)/'image0/color'/f'{r["frame_info"]["frame_t1_number"]}.png'),0)
        for col,label in enumerate(('baseline','candidate')):
            ax=axes[row,col];ax.imshow(im,cmap='gray');means=r[label]['quality']['cell_mean_residual_px'];ids=np.array([int(k) for k in means]);arrows=np.array(list(means.values()))
            q=ax.quiver((ids%4)*256+128,(ids//4)*256+128,arrows[:,0],arrows[:,1],color='red',angles='xy',scale_units='xy',scale=.002)
            counts=r[label]['quality']['coverage']['cell_counts']
            for cell in ids:
                ax.text((cell%4)*256+128,(cell//4)*256+150,f'n={counts[cell]}',color='yellow',fontsize=7)
            ax.quiverkey(q,.85,.95,.05,'0.05 px',labelcolor='red');ax.set_title(f'{label}, pair {r["index"]}');ax.axis('off')
    fig.suptitle('Regional residuals of rigid-filter points (including PnP rejects)\nArrows magnified 500x, not optical flow; n = observations per cell')
    fig.savefig(out/'regional_residuals.png',dpi=130);plt.close(fig)


if __name__=='__main__':main()
