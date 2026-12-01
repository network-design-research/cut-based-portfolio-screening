"""Rebuild the ECDF figure from the released Experiment 2 JSON files (no optimization)."""
import argparse
import json
from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_RECORDS = HERE.parent / "data/search"
BLUE, INK, GREY = "#155578", "#242729", "#55595c"
STEM = "Fig3"


def load_records(root):
    products = []
    for cohort in ("primary", "replication"):
        rows = json.loads((root / f"{cohort}_solutions.json").read_bytes())
        assert len(rows) == 200
        for row in rows:
            assert 1 <= row["evaluated"] <= row["portfolios"]
            assert np.isclose(row["objective"], row["enum_objective"], rtol=1e-9, atol=1e-9)
        products.extend(rows)
    assert len({row["hs"] for row in products}) == 400
    exact_evals = np.array([[row["evaluated"], row["portfolios"]] for row in products])

    times = []
    configs = []
    keys = set()
    for f in sorted((root / "ablation").glob("*-CPS.result.json")):
        c = json.loads(f.read_bytes())
        other = json.loads(f.with_name(f.name.replace("-CPS.", "-NoScreen.")).read_bytes())
        assert c["params"] == other["params"] and c["seed"] == other["seed"]
        assert c["result"]["status"] == other["result"]["status"] == "CERTIFIED"
        assert np.isclose(c["result"]["objective"], other["result"]["objective"], rtol=1e-9, atol=1e-8)
        key = c["params"]["actions"], c["seed"]
        assert key not in keys
        keys.add(key)
        configs.append(key[0])
        times.append((c["elapsed_s"], other["elapsed_s"]))
    assert Counter(configs) == {18: 10, 22: 10, 26: 10, 30: 10}
    times = np.asarray(times)
    assert np.all(times > 0)
    assert np.sum(exact_evals[:, 0] == 1) == 324
    assert list(np.sum(times <= 1, axis=0)) == [34, 13]
    return exact_evals, times


def draw_ecdf(ax, a, lo, hi, color, ls, label, layer):
    vals, count = np.unique(a, return_counts=True)
    assert lo < vals[0] and vals[-1] < hi
    ax.step(np.r_[lo, vals, hi], np.r_[0, 100 * count.cumsum() / len(a), 100],
            where="post", color=color, lw=1.28, ls=ls, solid_capstyle="butt",
            dash_capstyle="butt", label=label, zorder=layer)


def draw(out, counts, times):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.3, "mathtext.fontset": "stix", "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": INK, "axes.linewidth": .57, "axes.axisbelow": True,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    # Native width matches the ~372 pt text block of the existing manuscript.
    fig, aa = plt.subplots(1, 2, figsize=(5.15, 2.43))
    fig.subplots_adjust(left=.088, right=.99, top=.865, bottom=.307, wspace=.36)

    panels = [
        (counts, .77, 278, [1,3,10,30,100,220], ["1","3","10","30","100","220"],
         r"(a)  BACI products  ($n=400$)", "Exact portfolio evaluations ↓",
         "Products (%) ↑", "Exhaustive search"),
        (times, .044, 10.8, [.05,.1,.3,1,3,10], ["0.05","0.1","0.3","1","3","10"],
         r"(b)  Generated networks  ($n=40$)", "Time to certificate (s) ↓",
         "Networks certified (%) ↑", "NoScreen"),
    ]
    for ax,(data,lo,hi,xt,xlab,title,xname,yname,other) in zip(aa,panels):
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xscale("log")
        ax.set(xlim=(lo,hi), ylim=(-2.8,104))
        ax.xaxis.set_major_locator(FixedLocator(xt))
        ax.xaxis.set_major_formatter(FixedFormatter(xlab))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([0,25,50,75,100])
        ax.tick_params(labelsize=7.75, width=.56, length=2.6, pad=2.1)
        ax.grid(axis="y", which="major", color="#D6D9DA", linestyle=(0,(1.2,2.5)), linewidth=.42)
        ax.set_title(title, fontsize=9.3, loc="left", pad=6, fontweight="normal")
        ax.set_xlabel(xname, labelpad=3, fontsize=8.4)
        ax.set_ylabel(yname, labelpad=2.7, fontsize=8.4)
        draw_ecdf(ax, data[:,0],lo,hi,BLUE,"-","CPS (Ours)",3)
        draw_ecdf(ax, data[:,1],lo,hi,GREY,(0,(3.2,1.9)),other,4)
        ax.legend(loc="upper center", bbox_to_anchor=(.50,-.346), ncol=2,
                  frameon=False, fontsize=7.7, borderaxespad=0, handlelength=1.7,
                  handletextpad=.35,columnspacing=.85)
    def mark(ax, x, fraction, col, fmt, xytext):
        ax.plot(x, fraction, fmt, ms=3.15, mfc="white", mec=col, mew=.75,
                clip_on=False, zorder=7)
        ax.annotate(f"{fraction:g}%", xy=(x,fraction), xytext=xytext,
                    textcoords="offset points", ha="left", va="center",
                    fontsize=7.2, color=col, zorder=8)
    mark(aa[0], 1, 100*np.mean(counts[:,0]<=1), BLUE, "o", (3.6,5.5))
    aa[1].axvline(1, ls=(0,(1,2.3)), color="#888B8C", lw=.58, zorder=1)
    mark(aa[1], 1, 100*np.mean(times[:,0]<=1), BLUE, "o", (-15,6.0))
    mark(aa[1], 1, 100*np.mean(times[:,1]<=1), GREY, "s", (3,-5.6))
    out.mkdir(parents=True, exist_ok=True)
    kw = {"bbox_inches":"tight", "pad_inches":.060}
    fig.savefig(out/(STEM+".pdf"), metadata={"Creator":"Python / Matplotlib",
                "Title":"Empirical distributions of exact evaluations and certification times"}, **kw)
    fig.savefig(out/(STEM+".png"), dpi=240, **kw)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--out", type=Path, default=HERE.parent/"output")
    args = parser.parse_args()
    counts, times = load_records(args.records)
    draw(args.out, counts, times)
    print(f"Products: {len(counts)}; networks: {len(times)}; paired runs: {times.size}")
    print("At one evaluation:", (counts<=1).sum(axis=0), "; at one second:", (times<=1).sum(axis=0))

