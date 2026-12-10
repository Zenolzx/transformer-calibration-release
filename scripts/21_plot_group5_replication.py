"""Draw the prespecified group-5 comparison from the three archived outputs."""
import argparse
import csv
import json
from pathlib import Path
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_row(path, **keys):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return next(row for row in csv.DictReader(stream)
                    if all(row[key] == value for key, value in keys.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-file", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    runpy.run_path(str(ROOT / "scripts/17_supplement_review.py"))["configure_font"](args.font_file)
    original = load_row(ROOT / "results/analysis-a/group-statistics.csv", group="5")
    additional = load_row(ROOT / "results/supplement/confirmation-groups.csv", group="5", analysis="unused")
    summary = json.loads((ROOT / "results/group5-replication/prediction-summary.json").read_text(encoding="utf-8"))
    replicate = summary["primary_group5"]
    vectors = np.array([
        [float(original[k]) for k in ("mean_deviation", "simultaneous_ci_lower", "simultaneous_ci_upper")],
        [float(additional[k]) for k in ("estimate", "lo", "hi")],
        [replicate["bias"], *replicate["normal_ci"]],
    ]) * 100
    labels = [f"{name}\n第5组 n={int(row['n']):,}" for name, row in zip(
        ["原正式样本", "验证集追加样本", "同来源独立复核"], [original, additional, replicate])]
    fig, ax = plt.subplots(figsize=(7.25, 3.35), layout="constrained")
    ax.axvline(0, color="#52616b", linestyle="--", linewidth=1)
    for idx, (point, low, high) in enumerate(vectors):
        color, marker = ("#176187", "o") if idx < 2 else ("#a64420", "s")
        ax.errorbar(point, idx, xerr=[[point-low], [high-point]], fmt=marker, color=color,
                    capsize=4, linewidth=1.7, markersize=6)
    ax.set(yticks=range(3), yticklabels=labels, ylim=(2.85, -.5),
           xlabel="实际正确率 − 平均置信度（百分点）", xlim=(-2.15,5.30))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=9)
    ax.grid(axis="x", alpha=.17)
    ax.legend(handles=[
        Line2D([], [], color="#176187", marker="o", label="五组联合95%区间"),
        Line2D([], [], color="#a64420", marker="s", label="单组95%区间"),
    ], loc="lower right", frameon=False, fontsize=9)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("svg","png"):
        fig.savefig(args.output_dir/f"06-group5-replication.{suffix}",dpi=300,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
