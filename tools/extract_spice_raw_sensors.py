"""Read-only uncompressed MCAP/CDR extraction; excludes image pixel decoding."""
import argparse,collections,hashlib,io,json,struct,time,zlib
from pathlib import Path


class CDR:
    def __init__(self,b):
        if b[:4]!=b'\x00\x01\x00\x00':raise ValueError('Expected little-endian CDR')
        self.b=b;self.p=4
    def num(self,fmt,n=1):
        size=struct.calcsize(fmt);self.p+=(-(self.p-4))%size
        v=struct.unpack_from('<'+fmt*n,self.b,self.p);self.p+=size*n
        return v[0] if n==1 else list(v)
    def string(self):
        n=self.num('I');v=self.b[self.p:self.p+n];self.p+=n
        if v[-1:]!=b'\0':raise ValueError('Invalid CDR string')
        return v[:-1].decode()
    def header(self):
        sec=self.num('i');ns=self.num('I')
        if ns>=10**9:raise ValueError('Invalid nanosecond field')
        return dict(header_ns=sec*10**9+ns,frame_id=self.string())
    def finish(self):
        if len(self.b)-self.p>7 or any(self.b[self.p:]):raise ValueError('Unexpected CDR trailing bytes')


def imu_message(data):
    c=CDR(data);row=c.header()
    for key,n in [('orientation_xyzw',4),('orientation_covariance',9),('angular_velocity_rad_s',3),
                  ('angular_velocity_covariance',9),('linear_acceleration_m_s2',3),('linear_acceleration_covariance',9)]:row[key]=c.num('d',n)
    c.finish();return row


class Cursor:
    def __init__(self,b):self.b=b;self.p=0
    def num(self,fmt):
        v=struct.unpack_from('<'+fmt,self.b,self.p)[0];self.p+=struct.calcsize(fmt);return v
    def string(self):
        n=self.num('I');v=self.b[self.p:self.p+n];self.p+=n;return v.decode()


def main():
    p=argparse.ArgumentParser()
    for k in ('mcap','camera_manifest','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    import csv
    camera=list(csv.DictReader(Path(a.camera_manifest).open()));ts=[int(r['raw_camera_header_ns']) for r in camera if int(r['frame_id'])<=20]
    begin,end=min(ts)-100000000,max(ts)+100000000
    channels={};schemas={};counts=collections.Counter();imu=collections.defaultdict(list);poses=[];transforms=[];tf_edges={};chunks=0
    def records(f):
        nonlocal chunks
        while True:
            h=f.read(9)
            if not h or h[:8]==b'\x89MCAP0\r\n':return
            if len(h)!=9:raise ValueError('Truncated MCAP header')
            op,n=struct.unpack('<BQ',h)
            if n>=512*1024**2:raise ValueError('Unexpected record allocation')
            b=f.read(n)
            if len(b)!=n:raise ValueError('Truncated MCAP record')
            q=Cursor(b)
            if op==3:
                sid=q.num('H');name=q.string();encoding=q.string();size=q.num('I')
                schemas[sid]=dict(name=name,encoding=encoding,definition=b[q.p:q.p+size].decode())
            elif op==4:
                cid=q.num('H');sid=q.num('H');topic=q.string();encoding=q.string()
                channels[cid]=dict(schema=sid,topic=topic,encoding=encoding)
            elif op==6:
                q.num('Q');q.num('Q');size=q.num('Q');crc=q.num('I');compression=q.string();length=q.num('Q');raw=b[q.p:q.p+length]
                if compression or len(raw)!=size:raise ValueError('Unexpected compressed chunk')
                if crc and zlib.crc32(raw)!=crc:raise ValueError('Chunk CRC mismatch')
                chunks+=1;records(io.BytesIO(raw))
            elif op==5:
                cid=q.num('H');sequence=q.num('I');log=q.num('Q');pub=q.num('Q');ch=channels[cid]
                topic=ch['topic'];kind=schemas[ch['schema']]['name'];counts[topic]+=1;data=b[q.p:]
                metadata=dict(topic=topic,sequence=sequence,log_ns=log,publish_ns=pub,raw_topic_record=counts[topic]-1)
                if kind.endswith('/Imu'):imu[topic].append(dict(imu_message(data),**metadata))
                elif kind.endswith('/PoseStamped'):
                    c=CDR(data);row=c.header();row.update(position_m=c.num('d',3),quaternion_xyzw=c.num('d',4));c.finish();poses.append(dict(row,**metadata))
                elif kind.endswith('/TFMessage') or kind.endswith('/TransformStamped'):
                    c=CDR(data);count=c.num('I') if kind.endswith('/TFMessage') else 1
                    for _ in range(count):
                        row=c.header();row.update(child_frame_id=c.string(),translation_m=c.num('d',3),quaternion_xyzw=c.num('d',4))
                        key=topic+'|'+row['frame_id']+'|'+row['child_frame_id']
                        if key not in tf_edges:tf_edges[key]=dict(count=0,first=row,last=row)
                        tf_edges[key]['count']+=1;tf_edges[key]['last']=row
                        if begin<=row['header_ns']<=end or topic=='/tf_static':transforms.append(dict(row,**metadata))
                    c.finish()
    started=time.perf_counter();digest=hashlib.sha256()
    class Hashed:
        def __init__(self,f):self.f=f
        def read(self,n):
            b=self.f.read(n);digest.update(b);return b
    with Path(a.mcap).open('rb') as f:
        stream=Hashed(f)
        if stream.read(8)!=b'\x89MCAP0\r\n':raise ValueError('Not MCAP')
        records(stream)
        if f.read(1):raise ValueError('Unread file suffix')
    (out/'raw_marker.json').write_text(json.dumps(poses))
    (out/'raw_imu.json').write_text(json.dumps(imu))
    (out/'interval_transforms.json').write_text(json.dumps(transforms,indent=2))
    report=dict(mcap=str(Path(a.mcap)),mcap_bytes=Path(a.mcap).stat().st_size,mcap_sha256=digest.hexdigest(),
        chunks_crc_checked=chunks,counts=counts,channels=channels,schemas=schemas,tf_edges=tf_edges,
        seconds=time.perf_counter()-started,extraction_only=True)
    (out/'extraction.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(seconds=report['seconds'],counts=counts)))


if __name__=='__main__':main()
