"""Draw the estimated paths beside the true path for the README. python -m tools.readme_figure BASELINE RECORDING OUT.svg"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from tools.live_view import true_path
from tools.lunar_score import load
from tools.recordings import require
from tools.rotation_sources import chain
from tools.tilt_score import SEEDS, motions


def main(run, new, out):
    require(new, 'Moon_1', 'precise')
    rows = load(Path(run))
    if any(r['T'] is None for r in rows):
        raise SystemExit('The run has lost steps')
    _, truth = true_path('Moon_1')
    # The current method, seed 42, at every 5th frame. A missing file stops this.
    jobs = [(Path(new)/'step5', i, dict.fromkeys(SEEDS), ['BC']) for i in range(5, len(truth), 5)]
    with ProcessPoolExecutor(14) as pool:
        latest = [m[42]['BC'][0] for m in pool.map(motions, jobs, chunksize=2)]
    # Aligned at the first frame only, never fitted.
    old, ours = (truth[0] @ chain(np.array(x)) for x in ([r['T'] for r in rows], latest))
    last = 5*len(latest)
    truth, old = truth[:last+1], old[:last+1]
    end = np.linalg.norm(ours[-1][:3, 3]-truth[-1][:3, 3])
    length = np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1).sum()
    print(f'end error {end:.2f} m over {length:.0f} m')
    plt.rcParams.update({'font.family': 'serif', 'font.size': 11, 'svg.hashsalt': 'readme', 'svg.fonttype': 'path'})
    fig, (top, side) = plt.subplots(2, 1, figsize=(8, 5.6), facecolor='#fcfcfb', sharex=True, height_ratios=(1, 1.25))
    # World axes are forward, right, down, so height is minus z.
    a, o, b = ((p[:, :3, 3]-truth[0, :3, 3])*[1, 1, -1] for p in (truth, old, ours))
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    for ax, axis, title in ((top, 1, 'Seen from above: sideways position (m)'), (side, 2, 'Seen from the side: height (m)')):
        for path, color, name in ((a, '#8a8880', 'True path'), (o, '#eb6834', 'First version'), (b, '#2a78d6', 'Now, from cameras only')):
            ax.plot(along[::(len(along)-1)//(len(path)-1)], path[:, axis], color=color, lw=2, label=name)
            ax.plot(along[-1], path[-1, axis], 'o', color=color, ms=7)
        ax.set_facecolor('#fcfcfb')
        ax.set_title(title, loc='left', color='#0b0b0b', fontsize=11)
        ax.grid(color='#e6e5e0', lw=.7)
        ax.tick_params(length=0, colors='#52514e')
        for s in ax.spines.values():
            s.set_visible(False)
    side.set_xlabel('Distance driven (m)', color='#52514e')
    fig.suptitle(f'{length:.0f} m driven, {end:.2f} m off at the end', x=.02, ha='left', color='#0b0b0b', fontsize=14)
    fig.legend(*top.get_legend_handles_labels(), frameon=False, loc='upper right', ncols=1, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, metadata={'Date': None} if out.endswith('.svg') else None, dpi=130)


if __name__ == '__main__':
    main(*sys.argv[1:])
