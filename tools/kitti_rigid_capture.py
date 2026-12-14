"""KITTI 04 descriptor-valid pairs. No pose reference loaded."""
import csv
import json
import platform
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from tools.kitti_dataset import KittiDataset, sha
from visual_slam.slam_core import ImprovedVisualSLAM

GROUPS = dict(unknown=[3,4,6,7], initial=[58,124,152,211,251],
              refit=[69,134,216,237,245], adjacent=[2,5,57,59],
              boundary=[60,150,37], strong=[182,187,183])
IDS = sorted(sum(GROUPS.values(), []))


def load(path):
    return json.loads(path.read_text())


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj,f,default=lambda x:x.tolist(),allow_nan=False,indent=2)


def setup(root,out):
    if (platform.python_version(),cv.__version__,Path(sys.prefix).name)!=('3.10.18','4.12.0','moon_slam'):
        raise RuntimeError('Wrong environment')
    cv.setNumThreads(1)
    cv.setRNGSeed(42)
    np.random.seed(42)
    d = KittiDataset(root,'04')
    vo = ImprovedVisualSLAM(d.left_camera,d.right_camera,output_dir=out,triangulation_backend='manual')
    return d,vo


def main(root,old,out):
    out.mkdir(exist_ok=False)
    d,vo = setup(root,out/'capture')
    prior = load(old/'provenance.json')
    if prior['calibration']!=d.contract or load(old/'effective_parameters.json')!=vo.adaptive_params.params:
        raise ValueError('Settings mismatch')
    for name,h in prior['source_hashes'].items():
        if name.startswith('visual_slam') and sha(Path(name))!=h:
            raise ValueError(name)
    with (old/'resume_057/accuracy.csv').open(newline='') as f:
        counts = {int(r['source']):int(r['descriptor']) for r in csv.DictReader(f)}
    manifest = dict(calibration=d.contract,settings=vo.adaptive_params.params,groups=GROUPS,
                    cv=cv.__version__,numpy=np.__version__,images={},pairs={},source=sha(Path(__file__)))
    finder = vo.correspondence_finder
    validate = finder._validate_correspondences_complete_3stage
    gate = finder._remove_statistical_outliers_by_indices
    state = {}

    def collect(points,info,*args):
        state['info'] = info
        return validate(points,info,*args)

    def observe(points,indices):
        state['xyz'] = np.array([points[j] for j in indices])
        state['selected'] = [state['info'][j] for j in indices]
        return gate(points,indices)

    finder._validate_correspondences_complete_3stage = collect
    finder._remove_statistical_outliers_by_indices = observe
    cache = {}
    for i in IDS:
        state.clear()
        if i==57:
            cv.setRNGSeed(42)
        for j in (i,i+1):
            if j in cache:
                continue
            frame = d.frame(j)
            feats = []
            for eye,path in enumerate([frame.left,frame.right]):
                item = prior['images'][2*j+eye]
                if sha(path)!=item['sha256'] or item['id']!=j or frame.timestamp_ns!=item['timestamp_ns']:
                    raise ValueError(path)
                manifest['images'][str(path)] = item
                feats.extend(vo.extract_features(cv.imread(str(path),cv.IMREAD_UNCHANGED)))
            cache[j] = feats
        cache = {j:cache[j] for j in (i,i+1)}
        a,b = cache.values()
        stereo = [vo.match_stereo_features(*k) for k in (a,b)]
        tri = [vo.triangulate_stereo_points(k[0],k[2],m) for k,m in zip((a,b),stereo)]
        temporal = vo.temporal_matcher.match_temporal_features_smart(*a[:2],*b[:2])
        x,y,info = finder.find_3d_correspondences(temporal,*a[:2],*b[:2],*tri[0],*tri[1])
        obs = state['selected']
        ids = np.array([[q['left_idx_t'],q['left_idx_t1']] for q in obs])
        maps = [dict(p[1]) for p in tri]
        right = np.column_stack([[mapping[n] for n in k] for mapping,k in zip(maps,ids.T)])
        uv = np.array([[a[0][l].pt,a[2][r].pt,b[0][m].pt,b[2][s].pt]
                       for (l,m),(r,s) in zip(ids,right)])
        np.testing.assert_array_equal(uv[:,2],[q['kp_t1_pt'] for q in obs])
        rigid = finder.last_rigid_summary
        mask = np.array(rigid.get('inlier_indices',[]),int)
        if len(mask)!=len(x):
            raise ValueError('Rigid output mismatch')
        if len(x):
            np.testing.assert_array_equal(state['xyz'][mask,0],x)
            np.testing.assert_array_equal(uv[mask,2],[q['kp_t1_pt'] for q in info])
        file = out/f'{i:03}.npz'
        with file.open('xb') as f:
            np.savez_compressed(f,xyz=state['xyz'],uv=uv,ids=ids,right=right,mask=mask,
                match=[q['match_idx'] for q in obs],descriptor_distance=[q['match_distance'] for q in obs])
        hist = load((old if i<57 else old/'resume_057')/f'pair_{i:02}.json')
        prior_counts = hist['feature_counts']+hist['stereo_matches']+[hist['temporal_matches'],counts[i],hist['correspondence_count']]
        now = [len(k) for k in (a[0],a[2],b[0],b[2])]+list(map(len,stereo))+[len(temporal),len(obs),len(mask)]
        manifest['pairs'][i] = dict(sha256=sha(file),prior=prior_counts,now=now,reason=rigid.get('reason'),
                                    prior_success=hist['success'],prior_transform=hist['transformation_matrix'])
        print('DONE',i,prior_counts,now,flush=True)
    save(out/'capture.json',manifest)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
