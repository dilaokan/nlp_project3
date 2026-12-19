"""Rebuild English PNG/SVG figures from measured scores and reviewed annotations."""
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".venv/mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from main import PRIMARY_SIZE
from pipeline import count

BASE = ROOT/"results/revised"
OUT = ROOT/"figures"
OUT.mkdir(exist_ok=True)
INK, MUTED, TEAL = "#142B43", "#50677D", "#00766C"
BLUE = "#597FB5"
plt.rcParams.update({"text.color": INK, "font.size": 11, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False})


def canvas(title, sub):
    fig = plt.figure(figsize=(12, 6.6))
    fig.text(.05, .93, "BOOKSUM    /    THE PRINCE     •     XX–XXVI", color=TEAL, weight="bold", fontsize=10)
    fig.text(.05, .85, title, fontsize=22, weight="bold")
    fig.text(.05, .795, sub, color=MUTED)
    return fig


def save(fig, name, note):
    fig.text(.05, .045, note, color=MUTED, fontsize=10)
    for ext in ("png", "svg"):
        fig.savefig(OUT/f"{name}.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


def scores():
    with (BASE/"full/comparison.csv").open() as f:
        rows = list(csv.DictReader(f))
    labels = ["Baseline" if r["method"]=="baseline" else r["method"].split("_")[-1] for r in rows]
    colors = [TEAL if x==str(PRIMARY_SIZE) else MUTED if x=="Baseline" else BLUE for x in labels]
    fig = canvas("Each ROUGE metric favors a different chunk size",
                 "F1 scores at 180 words per summary   /   Green marks the primary method, 1,024 tokens.")
    for j, metric in enumerate(["ROUGE-1", "ROUGE-2", "ROUGE-L"]):
        ax = fig.add_axes([.05+j*.313,.19,.275,.5])
        values = [float(r[metric]) for r in rows]
        ax.set_title(metric, loc="left", weight="bold", pad=12, color=INK)
        ax.bar(labels, values, width=.68, color=colors)
        ax.set_ylim(0,max(values)*1.18)
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=10, colors=INK, pad=8)
        for i,v in enumerate(values):
            ax.annotate(f"{v:.4f}", (i,v), (0,6), textcoords="offset points", ha="center",
                        weight="bold" if v==max(values) else "normal", fontsize=10)
    save(fig,"rouge","Each panel starts at zero and uses its own scale. Bold values indicate the highest score in each panel.")
    fig = canvas("1,024 tokens gave the fastest full-document run",
                 "Elapsed seconds per run   /   The baseline processed only the first 3,330 of 8,785 tokens.")
    ax = fig.add_axes([.19,.16,.73,.55])
    times = [float(r["seconds"]) for r in rows]
    ax.barh(range(4), times, color=colors, height=.52)
    ax.set_yticks(range(4), ["Baseline","512 tokens","1,024 tokens","2,048 tokens"])
    ax.invert_yaxis()
    ax.set_xlim(0,330)
    ax.set_xticks([])
    ax.tick_params(length=0, colors=INK, pad=12)
    for i,v in enumerate(times):
        calls = 1 if i==0 else int(rows[i]["pieces"])+1
        ax.text(v+4,i,f"{v:.2f} s  ·  {calls} call"+("s" if calls>1 else ""), va="center", fontsize=10)
    save(fig,"runtime","One run per setting. Model loading, caching and output length can affect elapsed time.")


# Manual review of the saved run. P = partial, X = contradicted, – = omitted.
# Columns: baseline final, Map, raw Reduce, length-matched final.
FACTS = [
    ("he has always armed", "Arming subjects builds loyalty", "YYYY"),
    ("factions can ever", "Avoid fostering internal factions", "-XX-"),
    ("standing neutral", "Taking a side beats neutrality", "YYYY"),
    ("The choice of servants", "Staff choices reveal judgment", "NYYY"),
    ("Therefore a wise prince", "Ask trusted advisers for the truth", "NYYY"),
    ("our princes accuse", "Lack of preparation costs states", "NYYP"),
    ("spirit of the times", "Success depends on adapting", "NYY-"),
    ("Swiss and Spanish infantry", "Swiss and Spanish models have limits", "NYYY"),
    ("liberator appear", "Italy needs liberation", "NYY-"),
]


def coverage():
    source = (ROOT/"data/chapter.txt").read_text(encoding="utf8")
    folder = BASE/"full"
    calls = json.loads((folder/f"map_reduce_{PRIMARY_SIZE}.json").read_text())["calls"]
    assert "".join(c["source"] for c in calls[:-1]) == source
    fig = canvas("Where did the nine source claims go?",
                 "1,024-token Map-Reduce   /   Three claims per third of the original text, reviewed manually.")
    ax = fig.add_axes([.045,.121,.91,.63])
    ax.set(xlim=(0,12),ylim=(9.6,-1.2))
    ax.axis("off")
    key = {"Y":("Kept","#D3F1E8",TEAL), "P":("Partial","#FFF0CD","#855300"),
           "X":("Reversed","#FFE1DF","#A13732"),"-":("Missing","#EDF1F6",MUTED),
           "N":("Unseen","#FFFFFF",MUTED)}
    stages = ["Baseline","Map","Reduce","180 words"]
    for j,label in enumerate(stages):
        ax.text(6.68+j*1.5,-.83,label,ha="center",weight="bold")
    rows = []
    for i,(anchor,claim,status) in enumerate(FACTS):
        pos = count(source[:source.index(anchor)])
        region = ("Start","Middle","End")[i//3]
        assert pos*3//count(source) == i//3
        chunk = next(j for j,c in enumerate(calls[:-1],1) if anchor in c["source"])
        if i%3==0:
            ax.text(.08,i,region,weight="bold",color=TEAL,va="center")
            if i: ax.axhline(i-.5,color="#D6DFE6",lw=.7)
        ax.text(1.07,i,claim,va="center",fontsize=10.5)
        for j,s in enumerate(status):
            label,bg,fg = key[s]
            left = 6+j*1.5
            ax.add_patch(FancyBboxPatch((left,i-.37),1.36,.74,boxstyle="round,pad=0.01,rounding_size=.09",fc=bg,ec="none"))
            ax.text(left+.68,i,label,va="center",ha="center",color=fg,fontsize=10,weight="bold")
        rows.append([region,pos,chunk,claim,anchor,*[key[s][0] for s in status]])
    with (BASE/"fact_coverage.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["third","tokens_before_anchor","map_chunk","claim","source_anchor",*stages])
        w.writerows(rows)
    save(fig,"coverage","Unseen = outside the baseline prefix. Only fully retained claims count. The final column follows sentence selection.")


def position():
    fig = canvas("Both tracked claims survived every Reduce run",
                 "Maps 5 and 6 moved together. The same two claims were scored before and after sentence selection.")
    ax = fig.add_axes([.08,.21,.86,.48])
    # Manually checked against the archived outputs, in first / middle / last order.
    for offset, heights, label, color in [
            (-.17, [2,2,2], "Raw Reduce", TEAL), (.17, [1,2,0], "180 words", BLUE)]:
        xs = [i+offset for i in range(3)]
        ax.bar(xs, heights, width=.31, label=label, color=color)
        for x,h in zip(xs, heights):
            ax.text(x,h+.05,f"{h}/2",ha="center",weight="bold")
    ax.set_xticks(range(3), ["First  ·  1–2","Middle  ·  5–6","Last  ·  9–10"])
    ax.set_ylim(0,2.45)
    ax.set_yticks([])
    ax.tick_params(length=0,pad=10,colors=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(.5,1.17),ncol=2,frameon=False)
    save(fig,"position","Tracked claims: staff choices reveal judgment and a ruler should seek honest advice. One run per order.")


if __name__ == "__main__":
    scores()
    coverage()
    position()
