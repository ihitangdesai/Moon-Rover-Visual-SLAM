"""Read-only 04 integrity audit. No estimation, pose scoring or image extraction."""
import csv
import hashlib
import json
from pathlib import Path
import sys


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(root,mirror,out):
    verified = root/'verified'
    experiments = root/'experiments'
    five = experiments/'seq04_paired_phase5_v1'
    six = experiments/'seq04_rotation_phase6_v1'
    seven = experiments/'seq04_bearing_phase7_v1'
    checks = []
    failures = []

    def check(p,expected):
        try:
            h = sha(p)
        except OSError as exc:
            h = str(exc)
        checks.append(dict(file=str(p),expected=expected,observed=h))
        if h.lower()!=expected.lower():
            failures.append(str(p))

    def manifest(path,expected=None):
        if expected:
            check(path/'SHA256SUMS.txt',expected)
        entries = {}
        for row in (path/'SHA256SUMS.txt').read_text().splitlines():
            h,name = row.split('  ',1)
            entries[name] = h
            check(path/name,h)
        return entries

    def read(path):
        return json.loads(path.read_text())

    counts = {}
    for f in ('data_odometry_calib','data_odometry_poses','data_odometry_gray'):
        with (verified/(f+'.zip.csv')).open(newline='') as file:
            items = [r for r in csv.DictReader(file) if r['name'].startswith('dataset/sequences/04/')
                     or r['name']=='dataset/poses/04.txt']
        counts[f] = len(items)
        for r in items:
            check(verified/f/r['name'],r['sha256'])
    counts['phase5'] = len(manifest(five,'84f2dbcddc18b28cd61524b110b3965e3a1431e7c63386fefc4a8e73fa1b1820'))
    counts['phase6'] = len(manifest(six,'0cef890d098acda509c1b62b5d5d98d477a7a6e296aa86387b16e264157d15b7'))
    saved = manifest(mirror,'04bbe768b55d8691772e9b110b984d88703161221e2635535fb05f239422ecf2')
    counts['mirror'] = len(saved)
    files = ['A.json','B.json','A_seal.json','B_seal.json','edges.csv','prediction.csv',
             'trajectories.csv','groups.csv','windows.csv','summary.json']
    for name in files:
        check(seven/name,saved[name])
    counts['phase7'] = len(files)
    result = dict(counts=counts,failures=failures,checks=checks)
    try:
        if failures:
            raise ValueError('Hash failures')
        from tools.kitti04_check import verify
        from tools.kitti_paired_score import verify_run
        audit = verify(verified)
        result['geometry'] = audit
        assert audit==read(five/'audit.json')
        rows,cfg = verify_run(five)
        assert len(rows)==270 and cfg['flags']==[False,True]
        for i,r in enumerate(rows):
            assert r['B']['success'] and r['B']['source_id']==i and r['B']['target_id']==i+1
        result['phase5_trajectory_verified_edges'] = len(rows)
        result['archived_recovery_sources_first40'] = [i for i,r in enumerate(rows[:40]) if r['B']['recovery']['accepted']]
        for k in 'AB':
            assert sha(seven/(k+'.json'))==read(seven/(k+'_seal.json'))['hash']
        result['verified'] = True
    finally:
        with out.open('x') as f:
            json.dump(result,f,indent=2)
        print({k:v for k,v in result.items() if k!='checks'})


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
