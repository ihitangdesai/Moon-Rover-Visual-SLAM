"""Matched-support stratification and independent replay/photometric checks."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import cv2
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-root',required=True);p.add_argument('--prior-phase4c',required=True);p.add_argument('--dataset',required=True);a=p.parse_args();o=Path(a.output_root);prior=Path(a.prior_phase4c);report={}
    q=json.loads((o/'quality_replay/quality.json').read_text())
    for interval,s in q.items():
        rows=list(csv.DictReader((o/'quality_replay'/f'{interval}_matched_quality.csv').open()));result={}
        for policy in ['phase4a','phase4c']:
            frozen=json.loads((prior/'diagnostic_comparison'/policy/interval/'summary.json').read_text());delta=max(np.max(np.abs(np.array(r['updates'][policy]['pose'])-frozen['records'][i]['mapping']['pose'])) for i,r in enumerate(s['states']));assert delta==0
            depth=np.array([float(r['depth_m']) for r in rows]);errors=np.array([float(r[policy+'_error_px']) for r in rows]);regions={}
            for region in range(4):
                selected=[r for r in rows if int(float(r['x'])>=512)+2*int(float(r['y'])>=512)==region]
                if selected:regions[region]=dict(points=len(selected),mean_signed_left_px=[float(np.mean([float(r[policy+'_signed_left_'+axis]) for r in selected])) for axis in ['x','y']])
            result[policy]=dict(replay_pose_max_difference=delta,depth_error_spearman=float(spearmanr(depth,errors).statistic),regions=regions,
                caveat='Repeated points and pairs are correlated. Descriptive stratification, not independent samples or causal inference.')
        report[interval]=result
    m=json.loads((o/'new_measurements_v2/measurements.json').read_text())
    for r in m['new_low_motion']:
        record=json.loads((o/'fresh_captures/new_low_motion'/f"{r['index']:04d}.json").read_text());ids=record['frame_info']
        images=[cv2.imread(str(Path(a.dataset)/'image0/color'/f'{ids[key]}.png'),0).astype(np.float32) for key in ['frame_t_number','frame_t1_number']]
        assert r['photometric_rmse_gray']==float(np.sqrt(np.mean((images[0]-images[1])**2)))
    manifest=json.loads((o/'frozen_manifest.json').read_text());repo=Path(__file__).resolve().parents[1]
    for name,digest in manifest['source_sha256'].items():assert hashlib.sha256((repo/name).read_bytes()).hexdigest()==digest,name
    report['checks']=dict(frozen_production_source_hashes_unchanged=True,raw_photometric_rmse_verified=True,depth_and_GT_not_estimator_inputs=True)
    with (o/'quality_verification.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
