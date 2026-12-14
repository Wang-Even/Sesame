import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
run=Path(__file__).resolve().parent
rows=[json.loads(s) for s in (run/"curve.jsonl").read_text().splitlines() if s.strip()]
plt.rcParams.update({"font.family":"serif","font.size":12,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
fig,axs=plt.subplots(1,2,figsize=(10.6,3.7),layout="constrained")
for ax,key,label,title in zip(axs,["gpu_hours","imagined_steps"],["GPU-hours","Imagined steps"],["(a) Normalized return","(b) Normalized return"]):
    data=[r for r in rows if r[key]>0]
    ax.plot([r[key] for r in data],[r["normalized_return"] for r in data],color="#1055ad",lw=2,marker="o",markersize=4,label="SuperMimic, seed 42")
    ax.axhline(rows[0]["normalized_return"],color="gray",lw=1,ls="--",label="Before training")
    ax.set(xlabel=label,ylabel="Normalized return",title=title,ylim=(.35,.86),xscale="log")
    ax.legend(frameon=False,fontsize=9)
    ax.grid(alpha=.15)
for ax,ticks,labels in [(axs[0],[.04,.06,.08],["0.04","0.06","0.08"]),(axs[1],[1e7,3e7,5e7],[r"$10^7$",r"$3\times10^7$",r"$5\times10^7$"])]:
    ax.set_xticks(ticks,labels)
    ax.xaxis.set_minor_formatter(NullFormatter())
fig.supxlabel("Held-out validation: 4 clips. GPU-hours include compilation, exclude setup/evaluation.",fontsize=9)
for suffix in ["png","pdf"]:fig.savefig(run/("validation_curves."+suffix),dpi=220)
