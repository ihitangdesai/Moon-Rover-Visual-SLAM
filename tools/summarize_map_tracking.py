"""Audit frozen controls, selection geometry and final Phase 4B evidence."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.analyze_frontend_capture import quantiles


def main():
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--previous',required=True);p.add_argument('--output',required=True)
    p.add_argument('--candidate',default='candidate_replay');p.add_argument('--images',default='image_integration')
    args=p.parse_args();root=Path(args.results);old=Path(args.previous);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    evidence={}
    for folder in sorted((root/args.candidate).iterdir()):
        if not (folder/'summary.json').exists():continue
        s=json.loads((folder/'summary.json').read_text());baseline=json.loads((old/'final_replay_v2'/folder.name/'summary.json').read_text())
        B=np.array([f['pose'] for m in baseline['maps'] for f in m['frames']]);R=np.array([f['pose'] for f in s['phase4a_frames']])
        difference=float(np.max(np.abs(B-R)));assert difference<1e-10
        first_file=sorted(Path(s['capture_source']).glob('[0-9]*.json'))[0]
        captured=json.loads(first_file.read_text())['mapping_tracks'];uv=np.array([t['source_pixels'] for t in captured]);points=np.array([t['source_point'] for t in captured])
        geometry={}
        for label,summary in [('phase4a',baseline),('candidate',s)]:
            observations=summary['maps'][0]['keyframes']['0']['observations'].values();selected=[];depth=[]
            for o in observations:
                selected.append(o['pixels'][0]);error=np.linalg.norm(uv-np.array(o['pixels']),axis=(1,2));j=int(np.argmin(error));assert error[j]<1e-6
                depth.append(points[j,2])
            cells,counts=np.unique(np.floor((np.array(selected)-512)/610.17784/.2),axis=0,return_counts=True)
            geometry[label]=dict(occupied_cells=len(cells),largest_cell_fraction=float(counts.max()/counts.sum()),source_depth_m=quantiles(depth))
        records=s['records'];support=[r['mapping']['tracked_landmarks']/max(1,r['mapping']['active_landmarks']) for r in records]
        reasons={};anchors=[];corrections=[];previous=np.eye(4)
        for r in records:
            for reason in r['mapping']['keyframe_decision'].get('reasons',[]):reasons[reason]=reasons.get(reason,0)+1
            anchors.append(r['mapping']['ba'].get('anchor_keyframe'))
            tracking=r['mapping']['map_tracking'];after=np.array(r['mapping']['pose'])
            before=np.array(tracking['pose']) if tracking['accepted'] else previous@np.array(r['vo_increment'])
            corrections.append(dict(index=r['index'],map_support=tracking['independent_candidates'],ba_status=r['mapping']['ba']['status'],
                ba_rotation_correction_deg=float(np.degrees(Rotation.from_matrix(before[:3,:3].T@after[:3,:3]).magnitude()))))
            previous=after
        evidence[folder.name]=dict(phase4a_control_max_pose_difference=difference,initial_seed_geometry=geometry,
            tracked_to_active_fraction=quantiles(support),keyframe_reason_counts=reasons,ba_anchors=anchors,
            final_tracked=records[-1]['mapping']['tracked_landmarks'],final_active=records[-1]['mapping']['active_landmarks'],ba_corrections=corrections)
    image=json.loads((root/args.images/'translation_smoke/summary.json').read_text())
    pure=json.loads((root/'pure_vo_check/translation_smoke/summary.json').read_text())
    frozen=json.loads((old/'frozen_vo/translation_smoke/summary.json').read_text())
    replay=json.loads((root/args.candidate/'translation_smoke/summary.json').read_text())
    checks={}
    for label,s in [('image_candidate',image),('pure_vo',pure)]:
        d=float(np.max(np.abs(np.array([r['vo_pose'] for r in s['records']])-np.array([r['pose'] for r in frozen['records']]))));assert d==0
        assert [r['image_sha256'] for r in s['records']]==[r['image_sha256'] for r in frozen['records']]
        checks[label]=dict(max_vo_difference=d,seconds=[r['seconds'] for r in s['records']],peak_working_set_bytes=max(r['process_peak_wset_bytes'] for r in s['records']),sampled_rss_bytes=s['max_sampled_rss_bytes'])
    d=float(np.max(np.abs(np.array([r['mapping']['pose'] for r in image['records']])-np.array([r['mapping']['pose'] for r in replay['records'][:2]]))));assert d<1e-10
    checks['image_vs_capture_map_pose_difference']=d
    (out/'evidence.json').write_text(json.dumps(dict(intervals=evidence,integration=checks),indent=2))
    print(json.dumps(dict(intervals=evidence,integration=checks),indent=2))


if __name__=='__main__':main()
