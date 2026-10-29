"""End-of-investigation verification without rerunning extraction or estimators."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-root',required=True);p.add_argument('--dataset',required=True);a=p.parse_args();o=Path(a.output_root);root=Path(__file__).resolve().parents[1];dataset=Path(a.dataset)
    manifest=json.loads((o/'frozen_manifest.json').read_text())
    for name,h in manifest['source_sha256'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
    checks=[];images={}
    for group in ['extended_short','extended_long']:
        prov=json.loads((o/group/'provenance.json').read_text());assert prov['source_sha256']==manifest['source_sha256']
        for folder in (o/group/'phase4a').iterdir():
            s=json.loads((folder/'summary.json').read_text());raw=json.loads((o/'fresh_captures'/folder.name/'summary.json').read_text());count=s['plan']['count'];assert len(s['records'])==len(raw['records'])==count
            for x,y in zip(s['maps'],raw['maps']):
                assert [f['image_id'] for f in x['frames']]==[f['image_id'] for f in y['frames']]
                np.testing.assert_array_equal([f['pose'] for f in x['frames']],[f['pose'] for f in y['frames']])
            for policy in ['tracking','phase4c']:
                t=json.loads((o/group/policy/folder.name/'summary.json').read_text());assert len(t['records'])==count
                for x,y in zip(t['records'],s['records']):assert x['frame_info']==y['frame_info'];np.testing.assert_array_equal(x['vo_increment'],y['vo_increment'])
            for r in raw['records']:
                for name,h in r['image_sha256'].items():
                    if name in images:assert images[name]==h
                    images[name]=h
            checks.append(dict(interval=folder.name,pairs=count,phase4a_image_replay_exact=True,policies_share_raw_vo_increments=True))
    for name,h in images.items():assert hashlib.sha256((dataset/name).read_bytes()).hexdigest()==h
    inventory=json.loads((o/'inventory.json').read_text());assert hashlib.sha256((dataset/'gt.txt').read_bytes()).hexdigest()==inventory['gt_sha256']
    before=json.loads((o.parent/'phase4c_20261029/report_final_saved_metadata/summary.json').read_text());restored=json.loads((o/'restored_phase4c/summary.json').read_text());assert before==restored
    result=dict(frozen_sources_unchanged=True,checks=checks,unique_new_stereo_images_hash_verified=len(images),gt_hash_unchanged=True,phase4c_restoration_exact=True,
        output_bytes_before_checkpoint=sum(f.stat().st_size for f in o.rglob('*') if f.is_file()))
    with (o/'final_verification.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
