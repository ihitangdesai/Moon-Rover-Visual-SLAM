"""Render the bounded offline comparison from its saved tables."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(directory):
    with (directory/"pairs.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20 and all(x["common_valid"] == "True" for x in rows)
    ids = [int(x["source_id"]) for x in rows]
    fig, (a,b,c) = plt.subplots(3,1,figsize=(11,7),sharex=True,layout="constrained",
                                 height_ratios=(2,1,1))
    for ax in (a,b,c):
        ax.grid(axis="y",alpha=.25)
        ax.set_xticks(ids)
        ax.set_xlim(-.5,19.5)
        for i in (0,3,4,14,16,17):
            ax.axvspan(i-.45,i+.45,color="#8894a5",alpha=.12)
    for key,label,color in [("marker_deg","Marker","#ba4028"),("vo_deg","VO","#12579b"),
                            ("raw_deg","Gyro","#008164"),("processed_deg","Same IMU · data","#704899")]:
        a.plot(ids,[float(x[key]) for x in rows],".-" if key!="processed_deg" else "x--",
               label=label,color=color,linewidth=1.6 if key!="processed_deg" else .9)
    a.set_yscale("log")
    a.set_ylabel("Angle (degrees, log)")
    a.legend(ncol=4,loc="lower right",fontsize=9)
    a.set_title("Trajectory F    |    Rotation per camera interval    ·    20/20 bracketed",loc="left")
    b.bar(ids,[float(x["lk_median_magnitude_px"]) for x in rows],color="#435f7a")
    b.set_ylabel("Median LK (px)")
    c.bar(ids,[int(x["dt_ns"])/1e6 for x in rows],color="#9caeb8")
    c.set_ylabel("Duration (ms)")
    c.set_xlabel("Published source image ID → next image     ·     shading marks the six requested comparisons")
    with (directory/"comparison.png").open("xb") as out:
        fig.savefig(out,format="png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
