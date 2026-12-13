"""Offline Trajectory F IDs 0..20. Reads only the completed MCAP extraction and saved observations."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tools.conditional_rotation import interpolate, angle, metrics
from tools.gyro_diagnostics import integrate


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    return dict(zip(("min", "median", "max"), np.percentile(values, [0, 50, 100]).tolist()))


def audit(records, start, stop):
    t = [x["header_ns"] for x in records]
    dt = np.diff(t)
    if min(dt) <= 0:
        raise ValueError("Unexpected duplicate or reversed time in frozen recording")
    inside = [r for r in records if start <= r["header_ns"] <= stop]
    gaps = np.diff([r["header_ns"] for r in inside])
    return dict(count=len(t), frames=sorted({x["frame_id"] for x in records}),
                duplicates=len(t)-len(set(t)), reversed=int(sum(dt < 0)),
                full_dt_ms=stats(dt/1e6), full_over50=int(sum(dt > 50e6)),
                inside=len(inside), dt_ms=stats(gaps/1e6),
                effective_hz=float(1e9/gaps.mean()),
                log_minus_header_ms=stats([(x["log_ns"]-x["header_ns"])/1e6 for x in inside]))


def gyro(records, start, stop, summary):
    summary.update(audit(records, start, stop))
    for name in ("orientation_covariance", "angular_velocity_covariance", "linear_acceleration_covariance"):
        unique = {tuple(r[name]) for r in records}
        summary[name] = dict(distinct=len(unique), first=records[0][name],
                             unknown=sum(not any(r[name]) for r in records),
                             unavailable=sum(r[name][0] == -1 for r in records))
    values = {r["header_ns"]: r["angular_velocity_rad_s"] for r in records}
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Nonfinite gyro")
    summary["identity_orientation_count"] = sum(r["orientation_xyzw"] == [0,0,0,1] for r in records)
    summary["speed_deg_s"] = stats([np.degrees(np.linalg.norm(w)) for t,w in values.items() if start <= t <= stop])
    return values


def measure(values, a, b):
    t = list(values)
    i, j = np.searchsorted(t, [a,b])
    times = t[max(0,i-1):j+1]
    w = [values[x] for x in times]
    rot, info = integrate(times, w, a, b)
    if rot is None:
        return None, dict(info, deg=None)
    refined, _ = integrate(times, w, a, b, subdivisions=4)
    # Convexity bounds the piecewise-linear angular path even if directions cancel.
    knots = [a]+[x for x in times if a < x < b]+[b]
    rates = np.array([np.interp(np.subtract(knots,a),np.subtract(times,a),u) for u in np.array(w).T])
    speed = np.degrees(np.linalg.norm(rates,axis=0))
    return rot, dict(info, deg=float(np.degrees(rot.magnitude())),
                     refinement_delta_deg=angle(rot, refined), peak_deg_s=float(max(speed)),
                     path_upper_deg=float(np.dot(speed[1:]+speed[:-1], np.diff(knots)/2e9)))


def main(dataset, research, raw, output):
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    prior = research/"cross_dataset_rotation_20261207"
    verified = dataset/"manifests/final_audit_20261030"
    inputs = [raw/n for n in ("extraction.json","raw_marker.json","raw_imu.json","interval_transforms.json")]
    inputs += [verified/"verified_raw_gt.csv", verified/"verified_stereo_gt_associations.csv",
               dataset/"experiments/pure_vo_smoke/20261204_moon_slam_opencv412/results.json",
               prior/"spice_offline/rotation_pairs_nominal.csv", prior/"spice_offline/image_diagnostics.json",
               dataset/"calibration/sensor_extrinsics.json"]
    hashes = {str(p):digest(p) for p in inputs}
    frozen = {r["path"]:r["sha256"] for r in read(prior/"artifact_manifest_final.json")}
    for f in inputs[7:9]:
        assert hashes[str(f)] == frozen[str(f)]
    extraction, marker, imu = map(read,inputs[:3])
    gt, cameras = rows(inputs[4]), rows(inputs[5])[:21]
    vo, old, visual = read(inputs[6]), rows(inputs[7]), read(inputs[8])
    assert len(marker) == len(gt) == 7200 and len(vo) == len(old) == len(visual) == 20
    for i,(m,g) in enumerate(zip(marker,gt)):
        assert m["raw_topic_record"] == int(g["raw_record"]) == i
        assert m["frame_id"] == g["frame_id"] == "world"
        assert m["topic"] == "/vrpn_mocap/ZED2_camera_marker/pose"
        assert all(m[k] == int(g[k]) for k in ("header_ns","log_ns","publish_ns"))
        assert m["position_m"]+m["quaternion_xyzw"] == [float(g[k]) for k in "px_m py_m pz_m qx qy qz qw".split()]
    times = [m["header_ns"] for m in marker]
    q = np.array([m["quaternion_xyzw"] for m in marker])
    assert np.max(abs(np.linalg.norm(q,axis=1)-1)) < 1e-5
    cam = [int(c["raw_camera_header_ns"]) for c in cameras]
    start, stop = cam[0], cam[-1]
    report = dict(inputs=hashes, python=sys.version, mcap_sha256=extraction["mcap_sha256"],
                  camera_log_minus_header_ms=stats([(int(c["left_log_ns"])-t)/1e6 for c,t in zip(cameras,cam)]),
                  marker=audit(marker,start,stop), q_norm=stats(np.linalg.norm(q,axis=1)))
    sensors = {}
    for key, suffix in [("raw","data_raw"),("processed","data")]:
        topic = "/leo01/zed2/zed_node/imu/"+suffix
        report[key] = dict(topic=topic)
        sensors[key] = gyro(imu[topic],start,stop,report[key])
    common = sensors["raw"].keys() & sensors["processed"].keys()
    report["same_stamps"] = len(common)
    report["same_rates"] = sum(sensors["raw"][t]==sensors["processed"][t] for t in common)
    report["common_inside"] = sum(start <= t <= stop for t in common)
    poses, brackets = [], []
    for i,(t,c) in enumerate(zip(cam,cameras)):
        rot, meta = interpolate(times,q,t)
        assert int(c["frame_id"]) == i and rot is not None
        for key in ("lower","upper"):
            assert int(c[f"gt_{key}_raw_record"]) == meta[key]
            assert int(c[f"gt_{key}_header_ns"]) == times[meta[key]]
        poses.append(rot)
        brackets.append(meta)
    edges = []
    prev = None
    for i in range(brackets[0]["lower"],brackets[-1]["upper"]):
        a,b = times[i:i+2]
        u,v = Rotation.from_quat(q[i:i+2])
        vec = np.degrees((v*u.inv()).as_rotvec())
        deg = float(np.linalg.norm(vec))
        mm = float(np.linalg.norm(np.subtract(marker[i+1]["position_m"],marker[i]["position_m"]))*1000)
        _, g = measure(sensors["raw"],a,b)
        edges.append(dict(source_record=i,target_record=i+1,a_ns=a,b_ns=b,dt_ms=(b-a)/1e6,
                          marker_deg=deg,deg_s=deg*1e9/(b-a),large=deg>1,
                          reversal=None if prev is None else bool(prev@vec<0),
                          mm=mm,mm_s=mm*1e9/(b-a),**{"gyro_"+k:v for k,v in g.items()}))
        prev = vec
    pairs = []
    nets = dict.fromkeys(["vo","marker",*sensors], Rotation.identity())
    for i,(v,o,f) in enumerate(zip(vo,old,visual)):
        a,b = cam[i:i+2]
        assert all((int(x["source_id"]),int(x["target_id"]))==(i,i+1) for x in (v,o,f))
        assert v["success"] and a == v["source_timestamp_ns"] == int(o["source_camera_ns"])
        assert b == v["target_timestamp_ns"] == int(o["target_camera_ns"]) and f["dt_ns"] == b-a
        steps = dict(vo=Rotation.from_matrix(v["rotation"]), marker=poses[i].inv()*poses[i+1])
        row = dict(source_id=i,target_id=i+1,source_camera_ns=a,target_camera_ns=b,dt_ns=b-a,
                   start_marker_gap_ns=brackets[i]["gap_ns"],end_marker_gap_ns=brackets[i+1]["gap_ns"],
                   marker_first=brackets[i]["lower"],marker_last=brackets[i+1]["upper"])
        for key,r in steps.items():
            row[key+"_deg"] = float(np.degrees(r.magnitude()))
            assert abs(row[key+"_deg"]-float(o[key+"_angle_deg"])) < 1e-8
        for name,values in sensors.items():
            steps[name],meta = measure(values,a,b)
            row.update({name+"_"+k:x for k,x in meta.items()})
        row["common_valid"] = all(r is not None for r in steps.values())
        for name,r in steps.items():
            nets[name] = nets[name]*r if nets[name] is not None and r is not None else None
        for k in ("lk_median_magnitude_px","image_mean_abs_difference","lk_accepted","rigid_support","kabsch_rotation_deg"):
            row[k] = f[k]
        pairs.append(row)
    valid = [x for x in pairs if x["common_valid"]]
    report["net_deg"] = {k:float(np.degrees(r.magnitude())) if r is not None else None for k,r in nets.items()}
    report["common_ids"] = [x["source_id"] for x in valid]
    report["sum_deg"] = {k:sum(x[k+"_deg"] for x in valid) if valid else None for k in nets}
    for k,l in [("vo","marker"),("raw","vo"),("raw","marker"),("raw","processed")]:
        s = metrics([x[k+"_deg"] for x in valid],[x[l+"_deg"] for x in valid])
        report[k+"_minus_"+l] = {a:b for a,b in s.items() if "accumulated" not in a}
    output.mkdir(parents=True,exist_ok=False)
    for name,data in [("marker_steps",edges),("pairs",pairs)]:
        with (output/(name+".csv")).open("x",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in data for k in x)))
            writer.writeheader()
            writer.writerows(data)
    (output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report["net_deg"],report["sum_deg"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("dataset","research","raw","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    main(**vars(parser.parse_args()))
