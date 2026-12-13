"""Read-only Moon_1 PFM diagnostics on archived pure-VO captures. No estimator imports."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R

F, B = 610.17784, 0.310
WINDOWS = {"static": 13, "moving": 797}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mask_depth(z, sky):
    return np.where(np.isfinite(z) & (z > 0) & (z < 65504) & ~sky, z, np.nan)


def sample(z, uv):
    x, y = np.rint(uv).astype(int).T
    ok = (x >= 0) & (x < z.shape[1]) & (y >= 0) & (y < z.shape[0])
    out = np.full(len(x), np.nan)
    out[ok] = z[y[ok], x[ok]]
    return out


def lift(uv, z):
    return np.column_stack(((uv-512)/F, np.ones(len(uv)))) * z[:, None]


def fit(x, y):
    """Target x to source y. Robust metric alignment without scale."""
    if len(x) < 6 or x.shape != y.shape or not np.isfinite([x,y]).all():
        raise ValueError("Invalid support")
    w = np.ones(len(x))
    for _ in range(11):
        w /= w.sum()
        u, s, vt = np.linalg.svd(((x-w@x)*w[:,None]).T @ (y-w@y))
        if s[1] <= 1e-12*s[0]:
            raise ValueError("Collinear support")
        rot = vt.T @ np.diag([1,1,np.linalg.det(vt.T@u.T)]) @ u.T
        t = w@y - rot@(w@x)
        err = np.linalg.norm(x@rot.T+t-y, axis=1)
        w = 1/(1+(err/max(1e-9,np.median(err)))**2)
    return R.from_matrix(rot), t, np.median(err)


def support_indices(a,b,za,zb):
    seen_a, seen_b, idx = set(), set(), []
    for i in np.flatnonzero(np.isfinite(za+zb)):
        l, r = tuple(np.rint(a[i])), tuple(np.rint(b[i]))
        if l not in seen_a and r not in seen_b:
            seen_a.add(l)
            seen_b.add(r)
            idx.append(i)
    return idx


def temporal(data, z0, z1):
    a, b = data["stage2_uv0"], data["stage2_uv1"]
    za, zb = sample(z0,a), sample(z1,b)
    good = np.isfinite(za+zb)
    idx = support_indices(a,b,za,zb)
    y, x = lift(a[idx],za[idx]), lift(b[idx],zb[idx])
    parity = (a[idx]//64).sum(axis=1)%2
    rot,t,res = fit(x,y)
    parts = [fit(x[parity==j],y[parity==j]) for j in (0,1)]
    return rot, t, dict(temporal=len(a), dual_valid=int(good.sum()), unique=len(idx),
                        fit_med_m=res, split_deg=angle(parts[0][0].inv()*parts[1][0]),
                        split_m=np.linalg.norm(parts[0][1]-parts[1][1]))


def angle(rot):
    return np.degrees(rot.magnitude())


def alignment(data, z, left, right):
    a,b = data["stereo_0_uv_left"], data["stereo_0_uv_right"]
    dz = sample(z,a)
    models = [dz, dz/np.linalg.norm(lift(a,np.ones(len(a))),axis=1), sample(z[::-1],a), sample(z,b)]
    errors = abs(F*B/np.array(models).T-(a-b)[:,0,None])
    errors = errors[np.isfinite(errors).all(axis=1)]
    y,x = np.mgrid[0:1024:4,0:1024:4]
    d = F*B/z[::4,::4]
    ratio = np.sqrt(1+((x-512)**2+(y-512)**2)/F**2)
    ok = np.isfinite(d) & (x >= d*ratio)
    shifts = [d[ok],(d*ratio)[ok],np.zeros(ok.sum())]
    samples = []
    for shift in shifts:
        u = x[ok]-shift
        i = np.floor(u).astype(int)
        samples.append((1-(u-i))*right[y[ok],i]+(u-i)*right[y[ok],i+1])
    common = np.isfinite(d) & (x>=d) & (x+d<1023)
    u,v = x[common],y[common]
    side = []
    for sign,src,dst in [(-1,left,right),(1,right,left)]:
        sub = u+sign*d[common]
        i = np.floor(sub).astype(int)
        interp = (1-(sub-i))*dst[v,i]+(sub-i)*dst[v,i+1]
        side.append(abs(src[v,u]-interp))
    side.append(abs(np.gradient(d,axis=1)[common]))
    return errors, abs(np.array(samples).T-left[y[ok],x[ok],None].astype(float)), np.array(side).T


def geometry(data,z):
    xyz = data["tri_0_xyz_mm"]/1000
    a,b = data["tri_0_uv_left"], data["tri_0_uv_right"]
    depth = sample(z,a)
    positive = np.isfinite(xyz).all(axis=1) & (xyz[:,2]>0)
    uv = F*xyz[:,:2]/xyz[:,2,None]+512
    uv_r = uv-np.column_stack((F*B/xyz[:,2],np.zeros(len(a))))
    l,r = [np.linalg.norm(e,axis=1) for e in (uv-a,uv_r-b)]
    valid = positive & np.isfinite(l+r)
    bounded = valid & (np.column_stack((uv,uv_r))>=0).all(axis=1) & (np.column_stack((uv,uv_r))<1024).all(axis=1)
    both = valid & np.isfinite(depth)
    disp = (a-b)[:,0]
    out = dict(stereo=len(data["stereo_0_uv_left"]),tri=len(a),positive=int(positive.sum()),
               finite_reprojection=int(valid.sum()),inside=int(bounded.sum()),compared=int(both.sum()),
               left_med_px=np.median(l[valid]),right_med_px=np.median(r[valid]),
               med_abs_m=np.median(abs(xyz[both,2]-depth[both])))
    return out, np.column_stack((a,depth,xyz[:,2],disp,l,r))[both]


def score(points):
    if not len(points):
        return {"n":0}
    _,_,z,p,d,l,r = points.T
    e = abs(p-z)
    return dict(n=len(z),med_m=np.median(e),mae_m=e.mean(),p95_m=np.percentile(e,95),
                signed_m=np.median(p-z),med_pct=np.median(e/z)*100,mean_pct=np.mean(e/z)*100,
                p95_pct=np.percentile(e/z,95)*100,baseline_m=np.median(z*d/F),
                med_disp_px=np.median(d),nonpositive_disp=int(sum(d<=0)),
                med_m_per_px=np.median(z*z/(F*B)),left_px=np.percentile(l,[50,95]).tolist(),
                right_px=np.percentile(r,[50,95]).tolist())


def motion(rotations, translations, gt):
    net = R.identity()
    path = np.zeros(3)
    vec = []
    for r,t in zip(rotations,translations):
        vec.append(net.apply(r.as_rotvec()))
        path += net.apply(t)
        net = net*r
    ang = np.array([angle(r) for r in rotations])
    return dict(sum_deg=ang.sum(),net_deg=angle(net),
                path_m=np.linalg.norm(translations,axis=1).sum(),displacement_m=np.linalg.norm(path),
                opposing=int(sum(u@v<0 for u,v in zip(vec,vec[1:]))),
                median_deg=np.median(ang),rms_deg=np.sqrt(np.mean(ang**2)),
                scalar_mae=np.mean(abs(ang-gt)),scalar_rmse=np.sqrt(np.mean((ang-gt)**2)))


def load_depth(d,t,hashes):
    pfm = d/f"image0/depth/{t}.pfm"
    label = d/f"image0/label/{t}.png"
    for f in [pfm,label]:
        hashes[str(f)] = sha(f)
    with pfm.open("rb") as f:
        assert [f.readline().strip() for _ in range(3)] == [b"Pf",b"1024 1024",b"-1"]
        raw = np.fromfile(f,"<f4").reshape(1024,1024)
    with Image.open(label) as im:
        assert im.mode=="P" and im.getpalette()[12:15]==[34,201,248]
        sky = np.asarray(im)==4
    z = mask_depth(raw,sky)
    return z,dict(timestamp=t,sky=int(sky.sum()),saturated=int((raw>=65504).sum()),
                  saturated_sky=int(((raw>=65504)&sky).sum()),valid=int(np.isfinite(z).sum()),
                  nonfinite=int((~np.isfinite(raw)).sum()),nonpositive=int((raw<=0).sum()))


def main(d,prior,out):
    if not __debug__:
        raise RuntimeError("Enable integrity checks")
    cv2.setNumThreads(1)
    root = prior/"lusnar_controls_412/captures"
    prov = read(root/"provenance.json")
    frozen = {x["path"]:x["sha256"] for x in read(prior/"artifact_manifest_final.json")}
    hashes = {}
    def check(path,expected=None):
        h = sha(path)
        hashes[str(path)] = h
        assert h == (expected or frozen[str(path)]), path
    check(root/"provenance.json")
    for path,h in prov["source_sha256"].items():
        check(Path(path),h)
    files = sorted((d/"image0/color").glob("*.png"),key=lambda f:int(f.stem))
    gtfile = d/"gt.txt"
    hashes[str(gtfile)] = sha(gtfile)
    g = list(csv.reader(gtfile.read_text().splitlines()))
    assert "q_RS_w" in g[0][4]
    times = np.array([int(r[0]) for r in g[1:]])
    qs = np.array([r[4:8] for r in g[1:]],float)
    assert np.all(np.diff(times)>0) and np.max(abs(np.linalg.norm(qs,axis=1)-1))<1e-5
    gt = R.from_quat(qs[:,[1,2,3,0]])
    prev = prior/"lusnar_comparison/pairs.csv"
    check(prev)
    archived = {int(x["index"]):x for x in csv.DictReader(prev.read_text().splitlines())}
    results,rows,masks = {},[],[]
    for label,start in WINDOWS.items():
        stamps = [int(f.stem) for f in files[start:start+9]]
        gi = [int(np.argmin(abs(times-t))) for t in stamps]
        assert np.all(np.diff(gi)==1) and max(abs(times[gi]-stamps))<1000
        zs = []
        for t in stamps:
            z,meta = load_depth(d,t,hashes)
            zs.append(z)
            masks.append(meta)
        captures,errors,photo,sides = [],[],[],[]
        for j,i in enumerate(range(start,start+8)):
            f = root/label/f"{i:04d}.json"
            check(f)
            check(f.with_suffix(".npz"))
            info = read(f)
            a,b = stamps[j:j+2]
            assert info["index"]==i and [info["frame_info"][k] for k in ("frame_t_number","frame_t1_number")]==[a,b]
            for path,h in info["image_sha256"].items():
                check(d/path,h)
            with np.load(f.with_suffix(".npz")) as data:
                imgs = [cv2.imread(str(d/f"image{k}/color/{a}.png"),0) for k in (0,1)]
                assert all(im.shape==zs[j].shape for im in imgs)
                err,imerr,side = alignment(data,zs[j],*imgs)
                sides.append(side)
                errors.append(err)
                photo.append(imerr)
            captures.append((info,f.with_suffix(".npz")))
        e,p = np.vstack(errors),np.vstack(photo)
        ed,ep = np.median(e,axis=0),p.mean(axis=0)
        print(label,len(e),ed,len(p),ep,flush=True)
        side = np.vstack(sides)
        mean = side[:,:2].mean(axis=0)
        steep = side[side[:,2]>=np.nanpercentile(side[:,2],75),:2].mean(axis=0)
        print("side",mean,steep,flush=True)
        assert ed[0]<min(ed[1:3]) and ep[0]<min(ep[1:]) and mean[0]<mean[1]
        points,vr,vt,dr,dt,ga = [],[],[],[],[],[]
        T = np.eye(4)
        for j,(info,file) in enumerate(captures):
            i = start+j
            assert info["success"] and info["chosen_method"]=="PnP+RANSAC"
            v = info["comparison"]["pnp"]
            rot,t = R.from_matrix(v["rotation"]),np.array(v["translation"])
            inc = np.eye(4)
            inc[:3,:3],inc[:3,3] = rot.as_matrix(),t
            T = T@inc
            np.testing.assert_allclose(T,info["pose"],atol=1e-9)
            ref = angle(gt[gi[j]].inv()*gt[gi[j+1]])
            assert abs(ref-float(archived[i]["gt_angle_deg"]))<1e-8
            assert abs(angle(rot)-float(archived[i]["new_angle_deg"]))<1e-8
            with np.load(file) as data:
                geom,pts = geometry(data,zs[j])
                rd,td,support = temporal(data,*zs[j:j+2])
            points.append(pts)
            vr.append(rot)
            vt.append(t)
            dr.append(rd)
            dt.append(td)
            ga.append(ref)
            rows.append(dict(interval=label,source=i,target=i+1,a_ns=stamps[j],b_ns=stamps[j+1],
                gt_a_delta_ns=times[gi[j]]-stamps[j],gt_b_delta_ns=times[gi[j+1]]-stamps[j+1],
                status=info["status"],segment=info["segment_id"],method=info["chosen_method"],
                vo_deg=angle(rot),gt_deg=ref,delta_deg=angle(rot)-ref,vo_m=np.linalg.norm(t),
                vo_t=t.tolist(),vo_rv_deg=np.degrees(rot.as_rotvec()).tolist(),pose=T.tolist(),
                depth_deg=angle(rd),depth_m=np.linalg.norm(td),depth_t=td.tolist(),
                depth_rv_deg=np.degrees(rd.as_rotvec()).tolist(),disagreement_deg=angle(rd.inv()*rot),
                disagreement_m=np.linalg.norm(t-td),wall_s=info["frontend_wall_s"],**support,**geom))
        pts = np.vstack(points)
        bins = np.digitize(pts[:,2],[5,10,20])
        grid = (pts[:,0]*3//1024)+3*(pts[:,1]*3//1024)
        results[label] = dict(disparity_med_px=ed.tolist(),photo_mae=ep.tolist(),photo_n=len(p),disp_n=len(e),
            original_gate=bool(ed[0]<min(ed[1:]) and ep[0]<min(ep[1:])),
            side_n=len(side),side_mae=mean.tolist(),steep_mae=steep.tolist(),
            vo=motion(vr,vt,ga),depth=motion(dr,dt,ga),gt_sum=sum(ga),gt_net=angle(gt[gi[0]].inv()*gt[gi[-1]]),
            geometry=score(pts),distance=[score(pts[bins==k]) for k in range(4)],
            grid=[score(pts[grid==k]) for k in range(9)])
    out.mkdir(parents=True,exist_ok=False)
    save_csv(out/"pairs.csv",rows)
    save_csv(out/"masks.csv",masks)
    for name,value in [("results",results),("provenance",dict(hashes=hashes,capture=prov))]:
        (out/(name+".json")).write_text(json.dumps(value,indent=2,allow_nan=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for key in ("dataset","prior","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    main(args.dataset,args.prior,args.output)
