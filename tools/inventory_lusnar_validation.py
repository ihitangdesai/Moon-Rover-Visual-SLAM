"""Read-only local LuSNAR inventory and preregistered evaluation selection."""
import argparse, collections, csv, hashlib, json, platform, shutil, struct, sys
from pathlib import Path
import cv2
import numpy as np
import scipy
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.evaluation import load_ground_truth, associate_timestamps
from tools.compare_local_stability import policy_config
from dataclasses import asdict


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--historical',required=True);p.add_argument('--artifacts',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();root=Path(args.dataset);out=Path(args.output);out.mkdir(exist_ok=False,parents=True)
    files=sorted(f for f in root.rglob('*') if f.is_file());groups=collections.defaultdict(list)
    for f in files:groups[(str(f.parent.relative_to(root)),f.suffix)].append(f)
    inventory={}
    for (folder,ext),items in groups.items():
        d=dict(count=len(items),bytes=sum(f.stat().st_size for f in items),first=items[0].name,last=items[-1].name)
        if ext=='.png':
            headers=collections.Counter();invalid=[]
            for f in items:
                with f.open('rb') as stream:b=stream.read(29)
                if b[:8]!=b'\x89PNG\r\n\x1a\n' or len(b)<29:invalid.append(str(f));continue
                headers[str(struct.unpack('>IIBB',b[16:26]))]+=1
            d.update(png_header_counts=dict(headers),invalid_headers=invalid)
            im=cv2.imread(str(items[0]),cv2.IMREAD_UNCHANGED)
            d['sample_decode']=None if im is None else dict(shape=list(im.shape),dtype=str(im.dtype),min=float(im.min()),max=float(im.max()))
        inventory[folder+'|'+ext]=d
    m=root/'Moon_1';left=sorted((m/'image0/color').glob('*.png'),key=lambda f:int(f.stem));right=list((m/'image1/color').glob('*.png'))
    ids=[int(f.stem) for f in left];gt,ts=load_ground_truth(m/'gt.txt','tracked_to_reference');association=associate_timestamps(ids,ts)
    raw=np.loadtxt(m/'gt.txt',delimiter=',');imu=np.loadtxt(m/'imu.txt',delimiter=',')
    G=np.array([gt[i] for i in association]);angles=np.degrees(Rotation.from_matrix(np.transpose(G[:-1,:3,:3],(0,2,1))@G[1:,:3,:3]).magnitude());steps=np.linalg.norm(np.diff(G[:,:3,3],axis=0),axis=1)
    timestamps={}
    for f in m.glob('image*/*timestamp.txt'):
        lines=f.read_text().splitlines();timestamps[str(f.relative_to(m))]=dict(lines=len(lines),first=lines[:2],last=lines[-2:])
    metadata=[str(f) for f in files if f.suffix.lower() in ('.yaml','.yml','.json','.xml','.ini','.cahv','.cahvor')]
    report=dict(root=str(root),sequences=[f.name for f in root.iterdir() if f.is_dir() and not f.name.startswith('.')],groups=inventory,calibration_metadata_files=metadata,
        left_count=len(left),right_count=len(right),stereo_names_identical={f.name for f in left}=={f.name for f in right},gt_rows=len(ts),imu_rows=len(imu),
        gt_sha256=hashlib.sha256((m/'gt.txt').read_bytes()).hexdigest(),quaternion_norm_minmax=[float(np.linalg.norm(raw[:,4:8],axis=1).min()),float(np.linalg.norm(raw[:,4:8],axis=1).max())],
        all_gt_finite=bool(np.isfinite(raw).all()),all_imu_finite=bool(np.isfinite(imu).all()),gt_unique_sorted=ts==sorted(set(ts)),
        image_gt_max_offset_ns=max(abs(ids[j]-ts[k]) for j,k in enumerate(association)),image_step_seconds_quantiles=np.quantile(np.diff(ids)/1e9,[0,.5,1]).tolist(),
        timestamp_files=timestamps,historical={f.name:dict(files=sum(x.is_file() for x in f.rglob('*'))) for f in Path(args.historical).iterdir() if f.is_dir()},
        integrity_scope='All file sizes and PNG signatures/IHDR; first image per group decoded. Not full payload CRC/checksum verification.')
    (out/'inventory.json').write_text(json.dumps(report,indent=2))
    used=set();prior=[]
    def scan(x):
        if isinstance(x,dict):
            if isinstance(x.get('start'),int) and isinstance(x.get('count'),int):used.update(range(x['start'],x['start']+x['count']+1));prior.append([x['start'],x['count']])
            for v in x.values():scan(v)
        elif isinstance(x,list):
            for v in x:scan(v)
    for f in Path(args.artifacts).glob('phase*/*plan*.json'):scan(json.loads(f.read_text()))
    def available(n):return [i for i in range(len(ids)-n) if not(set(range(i,i+n+1))&used)]
    plans=[]
    for name,n,score in [('new_low_motion',8,lambda i,n:-float(steps[i:i+n].sum()+angles[i:i+n].sum()/100)),('new_strong_turn',8,lambda i,n:float(angles[i:i+n].sum())),('new_sustained',32,lambda i,n:float(steps[i:i+n].sum()))]:
        start=max(available(n),key=lambda i:score(i,n));used.update(range(start,start+n+1));plans.append(dict(name=name,start=start,count=n))
    (out/'plan.json').write_text(json.dumps(plans,indent=2))
    (out/'preselection.json').write_text(json.dumps(dict(prior_intervals=sorted(set(map(tuple,prior))),rule='Unused images only. Min GT path+angle/100 for low motion; max accumulated GT angle for turn; max GT path for 32-pair sustained. Selected before estimator runs; GT never input online.',selected=[dict(**p,gt_body_path_m=float(steps[p['start']:p['start']+p['count']].sum()),gt_accumulated_angle_deg=float(angles[p['start']:p['start']+p['count']].sum())) for p in plans],budget='48 new pairs; prior 8-15s/image pair plus roughly 6s/pair combined map replay; expected <25min, source/captures <300MB, process working set expected <0.5GB. Bounded extraction; no full-sequence job.'),indent=2))
    source=Path(__file__).resolve().parents[1];shutil.copytree(source/'visual_slam',out/'frozen_source/visual_slam',ignore=shutil.ignore_patterns('__pycache__'))
    import importlib.metadata
    (out/'frozen_manifest.json').write_text(json.dumps(dict(checkpoint='fc1252abbe60797074d00af2f2b17ac9c1d220c8',python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,scipy=scipy.__version__,gtsam=importlib.metadata.version('gtsam'),
        source_sha256={str(f.relative_to(source)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (source/'visual_slam').glob('*.py')},
        configs={k:asdict(policy_config(k)) for k in ['phase4a','tracking','phase4c']},A='Original modular VO, left optical pose, manual triangulation',seed=42,opencv_threads=1,loop_closure=False,global_optimization=False),indent=2))
    print(json.dumps(dict(left=len(left),gt=len(ts),max_association_ns=report['image_gt_max_offset_ns'],plans=plans),indent=2))


if __name__=='__main__':main()
