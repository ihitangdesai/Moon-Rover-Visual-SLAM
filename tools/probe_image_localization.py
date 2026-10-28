"""Image-level temporal tracking, descriptor reciprocity and timestamp evidence.

Diagnostic only: LK is not installed in VO and GT never enters estimation.
"""
import argparse, json, sys, csv
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.diagnose_localization import diagnostic_core, estimate
from tools.analyze_frontend_capture import quantiles, rotation_stats


def timestamps(dataset):
    def read(path):
        with path.open() as f:
            return [int(r[0]) for r in csv.reader(f) if r and not r[0].startswith('#')]
    left=read(dataset/'image0/color_timestamp.txt');right=read(dataset/'image1/color_timestamp.txt')
    depth=read(dataset/'image0/depth_timestamp.txt');gt=read(dataset/'gt.txt');imu=read(dataset/'imu.txt')
    def nearest(a,b):
        b=np.asarray(b,dtype=np.int64);a=np.asarray(a,dtype=np.int64);j=np.searchsorted(b,a)
        lo=np.maximum(j-1,0);hi=np.minimum(j,len(b)-1)
        ids=np.where(np.abs(b[lo]-a)<np.abs(b[hi]-a),lo,hi)
        return b[ids]-a
    return dict(counts=dict(left=len(left),right=len(right),depth=len(depth),gt=len(gt),imu=len(imu)),
        stereo_timestamp_lists_identical=left==right,depth_timestamp_list_identical=left==depth,
        filename_ids_match_left_list=sorted(int(p.stem) for p in (dataset/'image0/color').glob('*.png'))==sorted(left),
        image_interval_s=quantiles(np.diff(left)/1e9),gt_interval_s=quantiles(np.diff(gt)/1e9),
        imu_interval_s=quantiles(np.diff(imu)/1e9),image_to_gt_nearest_offset_ns=quantiles(nearest(left,gt)),
        image_to_imu_nearest_offset_ns=quantiles(nearest(left,imu)),
        limitation='Matching labels do not establish synchronized rendering/exposure/physics states. No time offset fitted or applied.')


def main():
    p=argparse.ArgumentParser()
    for k in ('capture','paired','dataset','output'):p.add_argument('--'+k,required=True)
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    dataset=Path(args.dataset);capture=Path(args.capture);core=diagnostic_core();cv2.setNumThreads(1)
    (out/'timestamps.json').write_text(json.dumps(timestamps(dataset),indent=2))
    records=[]
    paired=json.loads((Path(args.paired)/'translation_rigid_consensus.json').read_text())
    files=sorted((dataset/'image0/color').glob('*.png'),key=lambda p:int(p.stem))
    for r in paired:
        i=r['index'];a=dict(np.load(capture/f'translation/{i:04d}.npz'));ids=r['prefilter_indices']
        x=a['stage2_xyz0_mm'][ids]/1000;u=a['stage2_uv0'][ids].astype(np.float32);v=a['stage2_uv1'][ids].astype(np.float32)
        im0=cv2.imread(str(files[i]),0);im1=cv2.imread(str(files[i+1]),0)
        tracked,s,e=cv2.calcOpticalFlowPyrLK(im0,im1,u[:,None],v[:,None].copy(),winSize=(21,21),maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        back,sb,eb=cv2.calcOpticalFlowPyrLK(im1,im0,tracked,u[:,None].copy(),winSize=(21,21),maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        fb=np.linalg.norm(back[:,0]-u,axis=1);valid=s[:,0].astype(bool)&sb[:,0].astype(bool)&np.isfinite(tracked[:,0]).all(axis=1)
        record=dict(index=i,sift_count=len(u),lk_valid=int(valid.sum()),fb_error_px=quantiles(fb[valid]),
            lk_minus_sift_mean_px=(tracked[valid,0]-v[valid]).mean(axis=0).tolist(),
            lk_minus_sift_magnitude_px=quantiles(np.linalg.norm(tracked[valid,0]-v[valid],axis=1)),estimates={})
        for label,mask in [('status_only',valid),('fb_under_1px',valid&(fb<1.))]:
            record['estimates'][label+'_sift_common']=estimate(core,x[mask],v[mask],i)
            record['estimates'][label+'_lk']=estimate(core,x[mask],tracked[mask,0],i)
        records.append(record)
    summary={}
    for label in records[0]['estimates']:
        es=[r['estimates'][label] for r in records]
        summary[label]=dict(failures=sum(e['status']!='success' for e in es))
        if not summary[label]['failures']:
            summary[label]['rotation']=rotation_stats([np.array(e['increment'])[:3,:3] for e in es])
    (out/'lk_pairs.json').write_text(json.dumps(records,indent=2,allow_nan=False))
    (out/'lk_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    # Descriptor measurements require extraction: only one predeclared pair,
    # both SIFT pyramid settings, same views. Saved captures lack descriptors.
    descriptor_report={}
    for precise in (False,True):
        core.asift.detector=cv2.SIFT_create(nfeatures=1200,contrastThreshold=.04,edgeThreshold=10,sigma=1.6,enable_precise_upscale=precise)
        pairs=[]
        for index in (709,710):
            image=cv2.imread(str(files[index]),0);kp,desc=core.extract_features(image)
            pairs.append((np.array([k.pt for k in kp]),desc))
        (u,d0),(v,d1)=pairs
        cv2.setRNGSeed(42);matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=50))
        f=matcher.knnMatch(d0,d1,k=2);b=matcher.knnMatch(d1,d0,k=2)
        accepted=[m for m,n in f if m.distance<.8*n.distance]
        reverse={m.queryIdx:m.trainIdx for m,n in b if m.distance<.8*n.distance}
        mutual=sum(reverse.get(m.trainIdx)==m.queryIdx for m in accepted)
        physical=sum(m.trainIdx in reverse and np.linalg.norm(u[reverse[m.trainIdx]]-u[m.queryIdx])<1. for m in accepted)
        descriptor_report[str(precise)]=dict(feature_counts=[len(u),len(v)],forward_ratio_pass=len(accepted),
            mutual_index_fraction=mutual/len(accepted),mutual_source_within_1px_fraction=physical/len(accepted),
            nearest_second_ratio=quantiles([m.distance/n.distance for m,n in f if n.distance>0]),
            unique_source_rounded_pixels=len(np.unique(np.rint(u),axis=0)),unique_target_rounded_pixels=len(np.unique(np.rint(v),axis=0)))
    (out/'descriptor_probe.json').write_text(json.dumps(descriptor_report,indent=2))
    print('Image probes completed',flush=True)


if __name__=='__main__':main()
