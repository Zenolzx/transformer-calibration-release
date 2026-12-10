"""从实验A、B的统计表生成中文论文插图。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator, NullFormatter, PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLUE = "#176187"
ORANGE = "#a64420"
GRAY = "#52616b"


def read_csv(relative_path):
    with (ROOT / relative_path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def values(rows, key):
    return np.array([float(row[key]) for row in rows])


def save(fig, output, name):
    for extension in ("svg", "png"):
        path = output / f"{name}.{extension}"
        fig.savefig(path, dpi=300, facecolor="white")
        print(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    font = Path("/mnt/c/Windows/Fonts/msyh.ttc")
    if not font.is_file():
        raise RuntimeError("缺少 Windows 微软雅黑字体文件 msyh.ttc。")
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=font).get_name(),
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.unicode_minus": False, "svg.fonttype": "path",
    })
    groups = read_csv("results/analysis-a/group-statistics.csv")
    sizes = read_csv("results/analysis-b/sample-size-summary.csv")
    frozen = json.loads((ROOT / "configs/calibration-frozen.json").read_text(encoding="utf-8"))
    group_ids = [int(row["group"]) for row in groups]
    n = [int(row["sample_n"]) for row in sizes]
    if (group_ids != list(range(1, frozen["group_count"] + 1))
            or sum(int(row["n"]) for row in groups) != frozen["formal_n"]
            or n != frozen["analysis"]["experiment_B"]["sample_sizes"]):
        raise RuntimeError("统计表与正式实验设计不一致。")

    fig, ax = plt.subplots(figsize=(5.6, 5.1), layout="constrained")
    c, y = values(groups, "mean_confidence"), values(groups, "accuracy")
    ax.plot([0, 1], [0, 1], "--", color=GRAY, label="理想校准线")
    ax.scatter(c, y, color=BLUE, s=44, zorder=3, label="正式样本分组")
    for idx, row, x, accuracy in zip(group_ids, groups, c, y):
        ax.annotate(f"组{idx}（n={row['n']}）", (x, accuracy), xytext=(7, -14),
                    textcoords="offset points", fontsize=8)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="组内平均置信度",
           ylabel="组内实际正确率", title="预测置信度可靠性图")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left", frameon=False)
    save(fig, output, "01-reliability")

    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    tol = 100 * frozen["analysis"]["practical_tolerance"]
    ax.axvspan(-tol, tol, color="#eaf2f3", label="预设容忍范围")
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=1)
    for row in groups:
        group = int(row["group"])
        estimate = 100 * float(row["mean_deviation"])
        lo = 100 * float(row["simultaneous_ci_lower"])
        hi = 100 * float(row["simultaneous_ci_upper"])
        color = ORANGE if lo > 0 or hi < 0 else BLUE
        ax.errorbar(estimate, group, xerr=[[estimate-lo], [hi-estimate]], fmt="o",
                    color=color, capsize=4, linewidth=1.8)
    ax.set(yticks=group_ids, yticklabels=[f"组{i}" for i in group_ids], ylim=(.5, len(groups)+.5),
           xlabel="正确率 − 平均置信度（百分点）", title="分组偏差及 Bonferroni 联合 95% 置信区间")
    ax.invert_yaxis()
    ax.legend(loc="upper left", frameon=False)
    save(fig, output, "02-group-deviation")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), layout="constrained")
    panels = [
        ("均值估计的标准差", "empirical_sd_of_means", "theoretical_sd_of_means"),
        ("平均 95% 区间宽度", "mean_interval_width", "theoretical_interval_width"),
    ]
    for ax, (title, observed, theory) in zip(axes, panels):
        ax.plot(n, 100 * values(sizes, theory), "--", color=GRAY, zorder=3, label="理论 1/√n 参照")
        ax.plot(n, 100 * values(sizes, observed), "o-", color=BLUE, alpha=.8, label="重复抽样结果")
        ax.set(xscale="log", xlabel="每次抽样的样本量 n", ylabel="百分点", title=title)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(FixedLocator(n))
        ax.set_xticklabels([str(count) for count in n], rotation=35, ha="right", fontsize=8)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y", alpha=.23)
        ax.legend(frameon=False, fontsize=9)
    save(fig, output, "03-sample-size-effect")
    print("步骤12完成：已生成3张统计图，每张含 SVG 和 PNG。")


if __name__ == "__main__":
    main()
