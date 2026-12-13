"""Exclusive, CRC-checked extraction of four user-provided KITTI Odometry ZIPs."""
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import stat
import struct
import sys
import zipfile

FILES = {
    "devkit_odometry.zip": r"devkit/(?:readme.txt|cpp/(?:matrix.cpp|matrix.h|mail.h|evaluate_odometry.cpp))",
    "data_odometry_calib.zip": r"dataset/sequences/\d\d/(?:calib|times)\.txt",
    "data_odometry_poses.zip": r"dataset/poses/\d\d\.txt",
    "data_odometry_gray.zip": r"dataset/sequences/\d\d/(?:(?:calib|times)\.txt|image_[01]/\d{6}\.png)",
}


def names(z, name):
    seen = set()
    for e in z.infolist():
        n = e.filename
        if (n != e.orig_filename or stat.S_ISLNK(e.external_attr >> 16) or e.flag_bits & 1
                or n.casefold() in seen or e.file_size > 16*1024**2
                or any(c in ('','.','..') for c in n.rstrip('/').split('/'))):
            raise ValueError(n)
        seen.add(n.casefold())
        if e.is_dir():
            if not re.fullmatch(r'(?:devkit|dataset)(?:/[A-Za-z0-9_]+)*/',n) or e.file_size:
                raise ValueError(n)
        elif not re.fullmatch(FILES[name],n):
            raise ValueError(n)
        yield e


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):
            h.update(block)
    return h.hexdigest()


def main(base):
    src = base/'archives'
    dest = base/'verified'
    total = 0
    records = {}
    for name in FILES:
        path = src/name
        with zipfile.ZipFile(path) as z:
            entries = list(names(z,name))
            size = sum(e.file_size for e in entries)
            total += size
            records[name] = dict(path=str(path),bytes=path.stat().st_size,expanded=size,
                                 files=sum(not e.is_dir() for e in entries))
    if shutil.disk_usage(base).free < total+5*1024**3:
        raise OSError("Insufficient space")
    dest.mkdir(exist_ok=False)
    for name,item in records.items():
        root = dest/Path(name).stem
        root.mkdir()
        path = src/name
        print("Extracting",name,flush=True)
        with zipfile.ZipFile(path) as z, (dest/(name+'.csv')).open('x',newline='') as f:
            w = csv.writer(f)
            w.writerow(['name','size','crc32','sha256','width','height'])
            for i,e in enumerate(z.infolist()):
                if e.is_dir():
                    continue
                data = z.read(e)  # Reads to EOF and checks central-directory CRC.
                width = height = None
                if len(data)!=e.file_size:
                    raise ValueError(e.filename)
                if e.filename.endswith('.png'):
                    if data[:8]!=b'\x89PNG\r\n\x1a\n' or data[12:16]!=b'IHDR' or data[24:26]!=b'\x08\x00':
                        raise ValueError(e.filename)
                    width,height = struct.unpack('>II',data[16:24])
                p = root/e.filename
                if not p.parent.exists():
                    p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as g:
                    g.write(data)
                w.writerow([e.filename,len(data),f'{e.CRC:08x}',hashlib.sha256(data).hexdigest(),width,height])
                if i%5000==0:
                    print(i,e.filename,flush=True)
        print("CRC complete, hashing",name,flush=True)
        item.update(crc="passed",sha256=checksum(path),directory=str(root))
        (dest/(name+'.json')).write_text(json.dumps(item,indent=2))
    (dest/'manifest.json').write_text(json.dumps(dict(archives=records,
        source='https://www.cvlibs.net/datasets/kitti/eval_odometry.php',
        acquisition='User browser, authenticated per user. Local hashes, no publisher hash assumed.',
        expanded_bytes=total),indent=2))
    print("Verified",total)


if __name__=='__main__':
    main(Path(sys.argv[1]))
