"""Render the image-equal depth-bin diagnostic from its CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    with (args.run/"distance_summary.csv").open(newline="",encoding="utf8") as stream:
        summary={(r["grouping"],r["band"],r["method"]):r for r in csv.DictReader(stream) if r["scope"]=="all"}
    arms=[("raw","Raw (1.00)","#77838d"),("fixed094","Fixed 0.94","#356ab0"),
          ("affine","Prior affine","#db8350"),("curve","Monotone curve","#178571")]
    arms=[a for a in arms if ("gt","near",a[0]) in summary]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.labelcolor":"#202b34","text.color":"#202b34"})
    fig, axes = plt.subplots(2,2,figsize=(10.5,7.3),sharex="col",sharey="row")
    fig.patch.set_facecolor("#ffffff")
    bands=("near","middle","far")
    for j,group in enumerate(("gt","prediction")):
        for i,(key,ylabel,mul) in enumerate((("signed_rel","Signed relative error (%)",100),("absrel","AbsRel",1))):
            ax=axes[i,j]
            for k,(method,label,color) in enumerate(arms):
                values=[mul*float(summary[group,b,method][key]) for b in bands]
                offset=(k-(len(arms)-1)/2)*.19
                ax.bar(np.arange(3)+offset,values,width=.17,color=color,label=label,zorder=3)
            ax.set_axisbelow(True)
            ax.yaxis.grid(color="#dce3e8",linewidth=.8)
            ax.axhline(0,color="#53606b",linewidth=.85,zorder=2)
            if j==0:
                ax.set_ylabel(ylabel)
            if i==0:
                ax.set_title("Bins from filled ground truth" if group=="gt" else "Bins from raw predictions",
                             loc="left",fontsize=12,fontweight="bold",pad=12)
            else:
                counts=[summary[group,b,"raw"]["images"] for b in bands]
                ax.set_xticks(np.arange(3), [f"{q}\n{n} images" for q,n in zip(("<2 m","2–<4 m","≥4 m"),counts,strict=True)])
    handles, labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper left",bbox_to_anchor=(.085,.905),ncol=len(arms),frameon=False)
    fig.suptitle("Depth-dependent calibration on NYU development folds",x=.09,y=.978,ha="left",
                 fontsize=16,fontweight="bold")
    fig.text(.09,.025,"Images are equally weighted within each bin. Positive signed error means the prediction is too far.",
             fontsize=9,color="#53606b")
    fig.subplots_adjust(left=.09,right=.975,bottom=.125,top=.81,wspace=.15,hspace=.24)
    fig.savefig(args.run/"distance_bias.png",dpi=170,facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=="__main__":
    main()

