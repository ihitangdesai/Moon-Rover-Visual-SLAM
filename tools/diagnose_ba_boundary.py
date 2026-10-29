"""Counterfactual windows from the SAME saved pre-207 state. No GT."""
import argparse,copy,json,sys
from collections import deque
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visual_slam.local_mapping import LocalMap,MapConfig,StereoRig,StereoTrack
from visual_slam.local_ba import LocalBundleAdjuster
from visual_slam.ba_information import reduced_pose_information
from tools.run_local_mapping import encode


def main():
    p=argparse.ArgumentParser();p.add_argument('--capture',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    K=np.array([[610.17784,0,512],[0,610.17784,512],[0,0,1.]])
    E=np.eye(4);E[0,3]=.31;m=LocalMap(StereoRig(K,K.copy(),E),0,MapConfig(map_tracking=True,balanced_seeding=True,geometric_keyframes=True))
    rows={}
    class Probe(LocalBundleAdjuster):
        def __init__(self,anchor_one=False,**kwargs):super().__init__(**kwargs);self.anchor_one=anchor_one
        def optimize(self,m):
            if self.anchor_one:m.window=deque([1]+[i for i in m.window if i!=1])
            keys=list(m.window);initial={k:m.keyframes[k].pose.copy() for k in keys};tracking=m.current_pose.copy()
            r=super().optimize(m)
            poses={k:m.keyframes[k].pose for k in keys};obs=[o for k in keys for o in m.keyframes[k].observations.values() if o.active and m.landmarks[o.landmark_id].state=='active']
            points={o.landmark_id:m.landmarks[o.landmark_id].position for o in obs}
            info=reduced_pose_information(m.rig,poses,points,obs,keys[0])
            r.update(window=keys,information=info,anchor_change=float(np.max(np.abs(poses[keys[0]]-initial[keys[0]]))),
                newest_rotation_correction_deg=float(np.degrees(Rotation.from_matrix(tracking[:3,:3].T@m.current_pose[:3,:3]).magnitude())))
            return r
    for f in sorted(Path(args.capture).glob('[0-9]*.json')):
        r=json.loads(f.read_text());tracks=[StereoTrack(**{k:np.array(v) if isinstance(v,list) else v for k,v in t.items()}) for t in r['mapping_tracks']];i=r['frame_info']
        call=(i['frame_t_number'],i['frame_t1_number'],i['frame_t_timestamp_ns'],i['frame_t1_timestamp_ns'],np.array(r['vo_increment']),tracks)
        if r['index']<207:m.consume(*call,backend=LocalBundleAdjuster());continue
        for label,size,anchor_one,guard in [('rolling5_anchor1',5,False,False),('retained6_anchor0',6,False,False),('retained6_anchor1',6,True,False),('guarded5_anchor1',5,False,True)]:
            c=copy.deepcopy(m);c.config.window_size=size;c.config.information_guard=guard;result=c.consume(*call,backend=Probe(anchor_one))
            rows[label]=result;print(label,result['ba']['newest_rotation_correction_deg'],result['ba']['information'].get('max_pixel_equivalent_std'),flush=True)
        break
    (out/'boundary.json').write_text(json.dumps(rows,default=encode,indent=2,allow_nan=False))


if __name__=='__main__':main()
