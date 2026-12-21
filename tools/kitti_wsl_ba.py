"""WSL 04 only. No reference poses. See KITTI_WSL_BA_PLAN.md."""
import csv
import resource
import sys
import time
from pathlib import Path
from dataclasses import asdict
import numpy as np
from tools.kitti_paired import measurements, atomic, seed, ImprovedVisualSLAM, KittiDataset, sha
from visual_slam.local_mapping import StereoMappingPipeline
from visual_slam.local_ba import LocalBundleAdjuster

clock = time.perf_counter
root = Path('/mnt/e/KITTI-Odometry/verified')


def verify(d):
    hashes = {}
    for name in ['data_odometry_gray', 'data_odometry_calib']:
        with (root/(name+'.zip.csv')).open() as f:
            entries = {r['name']: r['sha256'] for r in csv.DictReader(f)
                       if r['name'].startswith('dataset/sequences/04/')}
        folder = root/name/'dataset/sequences/04'
        files = [folder/'calib.txt',folder/'times.txt']
        if name.endswith('gray'):
            files += [p for i in range(41) for p in (d.frame(i).left,d.frame(i).right)]
        for p in files:
            h = sha(p)
            if h != entries[str(p.relative_to(root/name))].lower():
                raise ValueError(p)
            hashes[str(p)] = h
    return hashes


def step(vo, inputs, imgs, frame, pipe=None):
    seed()
    features, stereo, points, temporal = inputs
    keys, matches, cloud = iter(features), iter(stereo), iter(points)
    vo.extract_features = lambda *args: next(keys)
    vo.match_stereo_features = lambda *args: next(matches)
    vo.triangulate_stereo_points = lambda *args: next(cloud)
    vo.temporal_matcher.match_temporal_features_smart = lambda *args: temporal
    vo.visualization_system.save_stereo_matches = lambda *args: None
    vo.visualization_system.save_temporal_matches = lambda *args: None
    start = clock()
    result = (pipe or vo).process_frame_pair(*imgs,frame_info=frame)
    elapsed = clock()-start
    v = result['vo'] if pipe else result
    row = {k:v.get(k) for k in ('source_frame_id','target_frame_id','source_timestamp_ns',
           'target_timestamp_ns','success','status','chosen_method','current_pose',
           'transformation_matrix','recovery','segment_id','mapping_error','error')}
    row.update(seconds=elapsed,tracks=len(v.get('mapping_tracks',[])))
    if pipe and v['success']:
        m = pipe.current
        row['mapping'] = result['mapping']
        row['history'] = m.frame_poses()
        row['persistent'] = len(m.landmarks)
        row['keyframes'] = len(m.keyframes)
        row['window'] = list(m.window)
        row['associations'] = sum(l.last_seen_image_id != frame['frame_t1_number']
                                  for l in (m.landmarks[j] for j,uv in m.previous_tracks.values()))
        row['links'] = [int(j) for j,uv in m.previous_tracks.values()]
    return row


def main(out):
    start = clock()
    out.mkdir()
    seed()
    d = KittiDataset(root,'04')
    hashes = verify(d)
    def make():
        return ImprovedVisualSLAM(d.left_camera,d.right_camera,output_dir=out/'vo',
                                  triangulation_backend='manual',pnp_recovery=True)
    front,a,b = make(),make(),make()
    pipe = StereoMappingPipeline(b,backend=LocalBundleAdjuster())
    atomic(out/'config.json',dict(inputs=hashes,calibration=d.contract,times=d.times[:41],
        seed=42,threads=1,config=asdict(pipe.config),backend=vars(pipe.backend),
        sources={str(p):sha(p) for p in [*Path('visual_slam').rglob('*.py'),Path(__file__),
                                         Path('tools/kitti_paired.py'),Path('KITTI_WSL_BA_PLAN.md')]}))
    prev = None
    for s,t,imgs in d.pairs(range(41)):
        i = s.image_id
        frame = dict(frame_t_number=i,frame_t1_number=i+1,frame_t_timestamp_ns=s.timestamp_ns,
                     frame_t1_timestamp_ns=t.timestamp_ns)
        inputs,times = measurements(front,imgs,prev)
        prev = inputs[0][2:]
        A = step(a,inputs,imgs,frame)
        B = step(b,inputs,imgs,frame,pipe)
        equal = A['success']==B['success'] and A['recovery']==B['recovery'] and all(
            np.array_equal(A[k],B[k]) for k in ['transformation_matrix','current_pose'])
        ba = B.get('mapping',{}).get('ba',{})
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        arrays = {'kp'+str(j):np.array([k.pt for k in ks]) for j,(ks,_) in enumerate(inputs[0])}
        atomic(out/f'edge{i:02}.npz',dict(A=A,B=B,shared=times,equal=equal,rss_kib=rss,
               wall=clock()-start),arrays)
        print('EDGE',i,A['chosen_method'],B['tracks'],B.get('associations'),ba.get('status'),rss,flush=True)
        if not equal or not A['success']:
            raise RuntimeError('VO mismatch or loss')
        if pipe and (ba.get('status') not in ('success','not_requested') or B['mapping_error']
                     or not pipe.current.window):
            pipe = None
            b.export_mapping_data = False
        if rss>=2**21 or sum(p.stat().st_size for p in out.rglob('*'))>=2**30:
            raise RuntimeError('Resource limit')
    atomic(out/'seal.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()})


if __name__=='__main__':
    main(Path(sys.argv[1]))
