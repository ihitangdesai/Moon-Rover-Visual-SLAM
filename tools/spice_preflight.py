"""Dependency-free identity checks; does not run VO or replace its image decoder."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import zlib


def mono8_png(path):
    data=path.read_bytes()
    if data[:8]!=b'\x89PNG\r\n\x1a\n':raise ValueError('Not PNG')
    offset=8;compressed=[];width=height=None
    while offset<len(data):
        n=struct.unpack('>I',data[offset:offset+4])[0]
        tag=data[offset+4:offset+8];body=data[offset+8:offset+8+n]
        crc=struct.unpack('>I',data[offset+8+n:offset+12+n])[0]
        if zlib.crc32(tag+body)!=crc:raise ValueError('PNG CRC mismatch')
        if tag==b'IHDR':
            width,height,depth,color,compression,filter_method,interlace=struct.unpack('>IIBBBBB',body)
            if (depth,color,compression,filter_method,interlace)!=(8,0,0,0,0):
                raise ValueError('Expected noninterlaced mono8 PNG')
        elif tag==b'IDAT':compressed.append(body)
        elif tag==b'IEND':break
        offset+=12+n
    raw=zlib.decompress(b''.join(compressed))
    if (width,height)!=(640,360) or len(raw)!=(width+1)*height:raise ValueError('Invalid dimensions')
    previous=bytearray(width);pixels=bytearray()
    for y in range(height):
        start=y*(width+1);kind=raw[start];row=bytearray(raw[start+1:start+1+width])
        for x in range(width):
            a=row[x-1] if x else 0;b=previous[x];c=previous[x-1] if x else 0
            if kind==0:predictor=0
            elif kind==1:predictor=a
            elif kind==2:predictor=b
            elif kind==3:predictor=(a+b)//2
            elif kind==4:
                p=a+b-c;da,db,dc=abs(p-a),abs(p-b),abs(p-c)
                predictor=a if da<=db and da<=dc else b if db<=dc else c
            else:raise ValueError('Invalid PNG filter')
            row[x]=(row[x]+predictor)&255
        pixels.extend(row);previous=row
    return bytes(pixels)


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();root=Path(args.dataset);out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    manifest=json.loads((root/'manifests/final_manifest.json').read_text())
    checks=[]
    for item in manifest['files']:
        path=Path(item['path']);actual=hashlib.sha256(path.read_bytes()).hexdigest()
        checks.append(dict(path=str(path),sha256=actual,match=actual==item['sha256']))
    if not all(x['match'] for x in checks):raise ValueError('Saved audit provenance changed')
    with (root/'manifests/final_audit_20261030/verified_stereo_gt_associations.csv').open(newline='') as f:
        rows={int(r['frame_id']):r for r in csv.DictReader(f)}
    selected=[]
    for i in range(21):
        r=rows[i];record=dict(image_id=i,timestamp_ns=int(r['raw_camera_header_ns']),images=[])
        for side in ('left','right'):
            path=(root/r[side]).resolve()
            if not path.is_relative_to(root.resolve()):raise ValueError('Path escapes dataset')
            decoded=mono8_png(path);actual=hashlib.sha256(decoded).hexdigest()
            if actual!=r[side+'_pixel_sha256']:raise ValueError('Image pixel provenance changed')
            record['images'].append(dict(path=str(path),pixel_sha256=actual,
                file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size))
        selected.append(record)
    times=[r['timestamp_ns'] for r in selected]
    if any(b<=a for a,b in zip(times,times[1:])):raise ValueError('Non-increasing camera times')
    out.write_text(json.dumps(dict(audit_checks=checks,frames=selected,stereo_frames=21,pairs=20,
        elapsed_camera_seconds=(times[-1]-times[0])/1e9,
        note='Independent PNG integrity only; OpenCV pipeline and VO not executed'),indent=2))


if __name__=='__main__':main()
