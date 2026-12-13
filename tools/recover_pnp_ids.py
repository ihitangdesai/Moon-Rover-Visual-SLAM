"""Bounded index recovery for archived Moon_1 OpenCV 4.12 controls only."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools import capture_frontend
from tools.lusnar_depth_validation import read, sha, WINDOWS
from visual_slam.slam_core import ImprovedVisualSLAM


def main(prior, out):
    if not __debug__:
        raise RuntimeError('Assertions required')
    base = prior/'lusnar_controls_412'
    plan = read(base/'plan.json')
    assert plan == [dict(name=k,start=i,count=8) for k,i in WINDOWS.items()]
    prov = read(base/'captures/provenance.json')
    frozen = {x['path']:x['sha256'] for x in read(prior/'artifact_manifest_final.json')}
    assert sha(base/'captures/provenance.json') == frozen[str(base/'captures/provenance.json')]
    assert prov['runner_sha256'] == sha(Path(capture_frontend.__file__))
    assert all(sha(Path(f))==h for f,h in prov['source_sha256'].items())
    dataset = Path(prov['arguments']['dataset'])
    tasks = [(k,i,base/'captures'/k/f'{i:04d}.npz') for k,s in WINDOWS.items() for i in range(s,s+8)]
    for _,_,path in tasks:
        for f in [path,path.with_suffix('.json')]:
            assert sha(f)==frozen[str(f)]
        for rel,h in read(path.with_suffix('.json'))['image_sha256'].items():
            assert sha(dataset/rel)==h
    original = ImprovedVisualSLAM.estimate_pose_change_pnp
    calls = []
    out.mkdir(exist_ok=False)
    def record(self, points, info, kp):
        _,i,path = tasks[len(calls)]
        ids = np.array([[x['left_idx_t'],x['left_idx_t1'],x['match_idx']] for x in info])
        with np.load(path) as d:
            np.testing.assert_array_equal(points,d['corr_xyz0_mm'])
            for k,key in enumerate(['kp_t_pt','kp_t1_pt']):
                np.testing.assert_array_equal([x[key] for x in info],d[f'corr_uv{k}'])
                np.testing.assert_array_equal(d[f'features_{2*k}_uv'][ids[:,k]],d[f'corr_uv{k}'])
        result = original(self,points,info,kp)
        old = read(path.with_suffix('.json'))['comparison']['pnp']
        np.testing.assert_array_equal(result[0],old['translation'])
        np.testing.assert_array_equal(result[1],old['rotation'])
        assert result[2]['inlier_indices']==old['summary']['inlier_indices']
        np.save(out/f'{i:04d}.npy',ids)
        calls.append(i)
        return result
    argv = ['capture','--feature-cache','--plan',str(base/'plan.json'),'--dataset',str(dataset),
            '--source',str(Path.cwd()),'--output',str(out/'check')]
    with patch.object(ImprovedVisualSLAM,'estimate_pose_change_pnp',record),patch.object(sys,'argv',argv):
        capture_frontend.main()
    assert calls == [i for _,i,_ in tasks]
    for k,i,path in tasks:
        with np.load(path) as a,np.load(out/'check'/k/path.name) as b:
            for field in a.files:
                np.testing.assert_array_equal(a[field],b[field])
    assert read(out/'check/provenance.json')['runtime']==prov['runtime']
    (out/'verified.txt').write_text('All 16 call inputs, archived arrays, PnP poses and final inlier indices exactly reproduced.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
