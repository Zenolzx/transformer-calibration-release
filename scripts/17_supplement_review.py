"""Verify the supplemental artifacts and plot the main diagnostic comparisons."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/supplement"

def configure_font(explicit):
    if explicit is not None:
        if not explicit.is_file():
            raise SystemExit(f"Font file does not exist: {explicit}")
        font_manager.fontManager.addfont(explicit)
        family = font_manager.FontProperties(fname=explicit).get_name()
    else:
        candidates = [Path("C:/Windows/Fonts/msyh.ttc"), Path("/mnt/c/Windows/Fonts/msyh.ttc")]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is not None:
            font_manager.fontManager.addfont(path)
            family = font_manager.FontProperties(fname=path).get_name()
        else:
            families = {font.name for font in font_manager.fontManager.ttflist}
            family = next((name for name in ("Noto Sans CJK SC", "Noto Sans SC",
                          "Source Han Sans SC", "Microsoft YaHei", "PingFang SC",
                          "WenQuanYi Zen Hei") if name in families), None)
            if family is None:
                raise SystemExit("No Chinese font found. Pass --font-file with a Chinese font path.")
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False, "svg.fonttype": "path"})


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-file", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    unused = read(OUT/"unused-predictions.csv")
    old = read(ROOT/"results/formal/predictions.csv")
    seeds = read(OUT/"multiple-seeds.csv")
    cohorts = read(OUT/"baseline-cohorts.csv")
    audit = json.loads((OUT/"corpus-summary.json").read_text())
    for seed in (43,44):
        for step in (100,300,500):
            rows=read(OUT/f"trajectories/seed-{seed}/predictions-{step:03d}.csv")
            assert len(rows)==8000
            assert all(a["document_id"]==b["document_id"] and a["target_offset"]==b["target_offset"]
                       for a,b in zip(rows,old))
    assert len(unused)==17909 and len({r["document_hash"] for r in unused+old})==25909
    assert len(seeds)==9 and len(cohorts)==45 and [r["n"] for r in audit]==[1200,300]
    assert len(read(OUT/"annotation/rater-1.csv"))==len(read(OUT/"annotation/rater-2.csv"))==180
    configure_font(args.font_file)
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    ax=axes[0,0]
    original=read(ROOT/"results/analysis-a/group-statistics.csv")
    confirm=[r for r in read(OUT/"confirmation-groups.csv") if r["analysis"]=="unused"]
    for rows,field,label,offset,color in [
        (original,"mean_deviation","原8,000篇",-.12,"#176187"),
        (confirm,"estimate","追加17,909篇",.12,"#a64420"),
    ]:
        low,high=("simultaneous_ci_lower","simultaneous_ci_upper") if field=="mean_deviation" else ("lo","hi")
        center=np.array([float(r[field])*100 for r in rows])
        lo=np.array([float(r[low])*100 for r in rows])
        hi=np.array([float(r[high])*100 for r in rows])
        ax.errorbar(np.arange(1,6)+offset,center,yerr=[center-lo,hi-center],
                    fmt="o",capsize=3,label=label,color=color)
    ax.axhline(0,color="gray",linestyle="--",linewidth=1)
    ax.set(title="内部复核的分组偏差",xlabel="原冻结置信度组",xticks=range(1,6),ylabel="百分点")

    ax=axes[0,1]
    ax.plot([0,1],[0,1],"--",color="gray",label="理想校准线")
    smooth=read(OUT/"smooth-calibration.csv")
    for bandwidth in ("0.03","0.06"):
        values=[r for r in smooth if r["bandwidth"]==bandwidth]
        ax.plot([float(r["confidence"]) for r in values],[float(r["fitted_accuracy"]) for r in values],
                label=f"核带宽 {bandwidth}")
    ax.set(title="原样本的平滑可靠性曲线",xlabel="置信度",ylabel="局部正确率",xlim=(0,1),ylim=(0,1))
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1))

    ax=axes[1,0]
    for seed in (42,43,44):
        vals=[r for r in seeds if int(r["seed"])==seed]
        ax.plot([int(r["step"]) for r in vals],[float(r["accuracy"]) for r in vals],"o-",label=f"种子 {seed}")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="三条轨迹的正确率",xlabel="训练步数",xticks=[100,300,500],ylabel="正确率")

    ax=axes[1,1]
    rows=read(OUT/"known-truth-coverage.csv")
    for scenario,method,label in [
        ("rare_correct","normal","稀有事件・正态"),("rare_correct","exact_binomial","稀有事件・精确"),
        ("clustered","naive","成簇・逐行正态"),("clustered","group_mean","成簇・簇均值")]:
        v=[r for r in rows if r["scenario"]==scenario and r["method"]==method]
        ax.plot([int(r["n"]) for r in v],[float(r["coverage"]) for r in v],"o-",label=label)
    ax.axhline(.95,color="gray",linestyle="--",linewidth=1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="模拟中的真实覆盖率",xlabel="每次抽样的样本量",xscale="log",ylim=(0,1.03))
    ax.set_xticks([30,100,500],labels=["30","100","500"])
    for ax in axes.flat:
        ax.legend(frameon=False,fontsize=8)
        ax.grid(axis="y",alpha=.2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png","svg"):
        fig.savefig(args.output_dir/f"05-supplement-checks.{suffix}",dpi=300,facecolor="white")
    plt.close(fig)
    print("补充证据核验通过，已生成图5。")


if __name__=="__main__":
    main()
