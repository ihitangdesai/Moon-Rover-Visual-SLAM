"""Run resumable commands side by side without using up the computer's memory.

  python -m tools.run_parts GB_PER_PART MAX_PARTS LOG_FOLDER < commands.txt      one command per line

A part starts only if its memory fits and 3 GB stay free. If free memory still drops below 2 GB, the newest part is
stopped and run again later, so commands must be able to resume.
"""
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

KEEP, DANGER = 3., 2.  # GB


def free_gb():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable'):
            return int(line.split()[1])/2**20
    raise RuntimeError('No MemAvailable')


def run(commands, need, most, logs, free=free_gb, pause=1., settle=20., patience=600.):
    """Returns (failed commands, number of stops). settle: seconds for a new part to reach its full size."""
    if free() < need+KEEP:
        raise MemoryError(f'{free():.1f} GB free, {need+KEEP:.1f} GB needed to start')
    logs = Path(logs)
    logs.mkdir(parents=True, exist_ok=True)
    waiting, active, failed, stops, idle = list(enumerate(commands)), [], [], 0, None
    try:
        while waiting or active:
            for part in active[:]:
                (k, command), process, _ = part
                if process.poll() is not None:
                    active.remove(part)
                    if process.returncode:
                        failed.append(command)
            left = free()
            if left < DANGER and active:
                job, process, _ = active.pop()
                process.terminate()
                try:
                    process.wait(10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                waiting.insert(0, job)
                stops += 1
                most = max(1, len(active))  # that many did not fit, so do not try it again
                print(f'{left:.1f} GB free: stopped part {job[0]}, now at most {most} at once', flush=True)
                if stops > 2*len(commands)+3:
                    raise MemoryError('Memory stays too low, giving up. Finished work is kept')
            # Young parts are still growing, so count their full size as already taken.
            growing = sum(time.monotonic()-t < settle for _, _, t in active)
            if waiting and len(active) < most and left-growing*need >= need+KEEP:
                job = waiting.pop(0)
                with (logs/f'part{job[0]}.txt').open('a') as log:
                    try:
                        active.append((job, subprocess.Popen(shlex.split(job[1]), stdout=log, stderr=log), time.monotonic()))
                    except (OSError, ValueError) as error:
                        print(f'Could not start part {job[0]}: {error}', flush=True)
                        failed.append(job[1])
                continue
            if active or not waiting:
                idle = None
            elif idle is None:
                idle = time.monotonic()
                print(f'{left:.1f} GB free: waiting for memory', flush=True)
            elif time.monotonic()-idle > patience:
                raise MemoryError('Memory did not come back, giving up. Finished work is kept')
            time.sleep(pause)
    finally:
        for _, process, _ in active:
            process.terminate()
        for _, process, _ in active:
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill()
    return failed, stops


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that parts are stopped too
    lines = [x.strip() for x in sys.stdin if x.strip()]
    bad, stopped = run(lines, float(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
    print(f'{len(lines)-len(bad)} of {len(lines)} parts finished, {stopped} stopped for memory')
    for command in bad:
        print('FAILED', command)
    sys.exit(bool(bad))
