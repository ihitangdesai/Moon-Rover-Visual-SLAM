"""Dependency-free PNG verification witnesses, not frontend execution tests."""
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from tools.spice_preflight import mono8_png


def chunk(kind,body):
    return struct.pack('>I',len(body))+kind+body+struct.pack('>I',zlib.crc32(kind+body))


class PngVerification(unittest.TestCase):
    def test_all_filter_types_have_known_pixel_truth(self):
        truth=bytes((x*7+y*11)%256 for y in range(360) for x in range(640))
        for kind in range(5):
            raw=bytearray()
            for y in range(360):
                raw.append(kind)
                for x in range(640):
                    value=truth[y*640+x];a=truth[y*640+x-1] if x else 0
                    b=truth[(y-1)*640+x] if y else 0;c=truth[(y-1)*640+x-1] if x and y else 0
                    predictors=[0,a,b,(a+b)//2]
                    p=a+b-c;dist=[abs(p-v) for v in (a,b,c)]
                    predictors.append((a,b,c)[dist.index(min(dist))])
                    raw.append((value-predictors[kind])%256)
            png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',640,360,8,0,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'test.png';path.write_bytes(png)
                self.assertEqual(mono8_png(path),truth)
                broken=bytearray(png);broken[20]^=1;path.write_bytes(broken)
                with self.assertRaisesRegex(ValueError,'CRC'):mono8_png(path)


if __name__=='__main__':unittest.main()
