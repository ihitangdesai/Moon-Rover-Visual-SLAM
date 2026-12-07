"""Supervise ONLY the two authorized eight-pair controls, with frozen capture code."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.run_spice_smoke import process_memory,budget_reason
from tools.run_local_mapping import windows_memory_info


def main():
    p=argparse.ArgumentParser()
    for key in ('dataset','historical','output'):p.add_argument('--'+key,required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    repo=Path(__file__).resolve().parents[1]
    plan=[dict(name='static',start=13,count=8),dict(name='moving',start=797,count=8)]
    files=sorted((Path(a.dataset)/'image0/color').glob('*.png'),key=lambda f:int(f.stem));checks=[]
    for item,old in zip(plan,('new_low_motion','new_strong_turn')):
        for i in range(item['start'],item['start']+8):
            r=json.loads((Path(a.historical)/old/f'{i:04d}.json').read_text())
            assert int(files[i].stem)==r['frame_info']['frame_t_number']
            assert int(files[i+1].stem)==r['frame_info']['frame_t1_number']
            for rel,expected in r['image_sha256'].items():
                actual=hashlib.sha256((Path(a.dataset)/rel).read_bytes()).hexdigest()
                if actual!=expected:raise ValueError(f'Historical image mismatch: {rel}')
                checks.append(dict(path=rel,sha256=actual))
    (out/'input_hash_checks.json').write_text(json.dumps(checks,indent=2))
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    command=[sys.executable,str(repo/'tools/capture_frontend.py'),'--source',str(repo),
        '--dataset',a.dataset,'--plan',str(out/'plan.json'),'--output',str(out/'captures'),'--feature-cache']
    start=time.perf_counter();peak=combined=0;reason=None
    with (out/'execution.log').open('w') as log:
        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                time.sleep(.25)
                if child.poll() is not None:break
                try:w,pw=process_memory(child.pid)
                except OSError:
                    if child.poll() is not None:break
                    raise
                peak=max(peak,pw);combined=max(combined,peak+windows_memory_info()[0])
                size=sum(f.stat().st_size for f in out.rglob('*') if f.is_file())
                reason=budget_reason(time.perf_counter()-start,combined,size)
                if reason:child.terminate();break
        finally:
            if child.poll() is None and reason is None:child.terminate();reason='supervisor interrupted'
            child.wait()
            (out/'resources.json').write_text(json.dumps(dict(command=command,elapsed_s=time.perf_counter()-start,
                peak_worker_bytes=peak,conservative_combined_bytes=combined,stop_reason=reason,returncode=child.returncode,
                executable=sys.executable,conda_prefix=os.environ.get('CONDA_PREFIX'),path=os.environ.get('PATH')),indent=2))
    if child.returncode:raise SystemExit(child.returncode)


if __name__=='__main__':main()
