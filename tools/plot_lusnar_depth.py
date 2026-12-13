"""Render only saved Moon_1 diagnostics."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.lusnar_depth_validation import read


def plot(folder):
    results = read(folder/"results.json")
    pairs = list(csv.DictReader((folder/"pairs.csv").read_text().splitlines()))
    fig, axes = plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for j,(key,title) in enumerate([("static","Near-stationary"),("moving","Moving")]):
        rows = [r for r in pairs if r["interval"]==key]
        ax = axes[0,j]
        for field,name,color in [("vo_deg","VO","#193d7d"),("depth_deg","Depth fit","#00866e"),
                                 ("gt_deg","Body · conditional","#c24b23")]:
            ax.plot([r["source"] for r in rows],[float(r[field]) for r in rows],
                    ".-",label=name,color=color)
        ax.set_title(title+"   |   rotation magnitude",loc="left")
        ax.set_xlabel("Source index → next frame")
        ax.set_ylabel("Degrees")
        ax.legend(fontsize=8)
        ax.grid(axis="y",alpha=.25)
        ax = axes[1,j]
        bins = results[key]["distance"]
        x = np.arange(4)
        for k,(field,name,color) in enumerate([("med_m","Median","#225f87"),("p95_m","95th percentile","#9c4925")]):
            y = [b[field] for b in bins]
            ax.plot(x,y,"o-",label=name,color=color)
            for i,v in enumerate(y):
                ax.annotate(f"{v:.3g}",(i,v),xytext=(0,6),textcoords="offset points",ha="center")
        ax.set_yscale("log")
        ax.set_ylim(.004,300)
        ax.set_xticks(x,["<5","5–10","10–20","≥20"])
        ax.set_ylabel("Absolute depth error (m, log scale)")
        ax.set_xlabel("Rendered axial depth (m)")
        ax.grid(axis="y",alpha=.25)
        ax.legend(fontsize=8,loc="upper left")
    with (folder/"depth_rotation.png").open("xb") as f:
        fig.savefig(f,format="png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    plot(Path(sys.argv[1]))
