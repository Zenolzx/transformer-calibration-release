"""实验A：按冻结规则进行分组均值推断；仅读取预测CSV，不加载模型。"""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
import scipy
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path: Path, content: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def mean_inference(confidence: np.ndarray, correct: np.ndarray, rules: dict,
                   family_size: int) -> dict:
    n = len(confidence)
    require(len(correct) == n, "C/Y长度不同。")
    require(np.isfinite(confidence).all() and np.all((confidence >= 0) & (confidence <= 1)), "C非法。")
    require(np.all((correct == 0) | (correct == 1)), "Y非法。")
    d = correct - confidence
    alpha = 1 - rules["confidence_level"]
    tolerance = rules["practical_tolerance"]
    delta = float(d.mean()) if n else None
    sd = float(d.std(ddof=1)) if n > 1 else None
    successes = int(correct.sum())
    result = {
        "n": n, "correct_count": successes, "incorrect_count": n - successes,
        "mean_confidence": float(confidence.mean()) if n else None,
        "accuracy": float(correct.mean()) if n else None,
        "mean_deviation": delta, "deviation_sample_sd": sd,
        "standard_error": sd / math.sqrt(n) if n > 1 else None,
        "interval_method": "descriptive_only",
        "pointwise_ci_lower": None, "pointwise_ci_upper": None,
        "simultaneous_ci_lower": None, "simultaneous_ci_upper": None,
        "z_statistic": None, "p_raw": None, "p_bonferroni": None,
        "reject_zero_familywise": None,
        "direction": "insufficient_n",
        "simultaneous_interval_within_tolerance": None,
        "variance_Y": float(correct.var(ddof=1)) if n > 1 else None,
        "variance_C": float(confidence.var(ddof=1)) if n > 1 else None,
        "covariance_Y_C": float(np.cov(correct, confidence, ddof=1)[0, 1]) if n > 1 else None,
    }
    if n > 1:
        decomposition = result["variance_Y"] + result["variance_C"] - 2 * result["covariance_Y_C"]
        require(math.isclose(decomposition, sd**2, rel_tol=1e-9, abs_tol=1e-12),
                "Var(Y-C)分解不一致。")
    if n < rules["minimum_formal_group_n_for_inference"]:
        return result
    minimum = rules["clt_minimum_correct_and_incorrect_each"]
    use_clt = sd > 0 and min(successes, n - successes) >= minimum
    if use_clt:
        se = result["standard_error"]
        h_single = float(norm.ppf(1 - alpha / 2)) * se
        h_joint = float(norm.ppf(1 - alpha / (2 * family_size))) * se
        z = delta / se
        p_raw = float(2 * norm.sf(abs(z)))
        result.update(interval_method="CLT_normal_approximation", z_statistic=z,
                      p_raw=p_raw, p_bonferroni=min(1.0, family_size * p_raw))
    else:
        h_single = math.sqrt(2 * math.log(2 / alpha) / n)
        h_joint = math.sqrt(2 * math.log(2 * family_size / alpha) / n)
        result["interval_method"] = "Hoeffding_bounded_mean_conservative"
    single = (max(-1.0, delta - h_single), min(1.0, delta + h_single))
    joint = (max(-1.0, delta - h_joint), min(1.0, delta + h_joint))
    rejected = joint[1] < 0 or joint[0] > 0
    result.update({
        "pointwise_ci_lower": single[0], "pointwise_ci_upper": single[1],
        "simultaneous_ci_lower": joint[0], "simultaneous_ci_upper": joint[1],
        "reject_zero_familywise": rejected,
        "direction": "overconfidence_evidence" if joint[1] < 0 else (
            "underconfidence_evidence" if joint[0] > 0 else "direction_unresolved"),
        "simultaneous_interval_within_tolerance": joint[0] >= -tolerance and joint[1] <= tolerance,
    })
    if use_clt:
        require((result["p_bonferroni"] < alpha) == rejected,
                "Bonferroni区间与检验结论不一致。")
    return result


def main() -> None:
    require(Path(sys.prefix) == Path("/home/liuzhexi/.venvs/prob-stat-calibration"),
            "请使用本实验独立Python环境。")
    print("[1/4] 核验正式结果、清单和冻结配置", flush=True)
    frozen_path = ROOT / "configs/calibration-frozen.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    inference_path = ROOT / "results/formal/inference-summary.json"
    inference = json.loads(inference_path.read_text(encoding="utf-8"))
    identity_path = ROOT / "results/formal/run-identity.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    result_path = ROOT / "results/formal/predictions.csv"
    formal_path = ROOT / frozen["formal_manifest"]
    require(sha256(frozen_path) == inference["frozen_config_sha256"]
            == identity["frozen_config_sha256"], "冻结配置与正式运行不一致。")
    require(sha256(result_path) == inference["predictions_sha256"], "正式结果文件已变化。")
    require(sha256(identity_path) == inference["run_identity_sha256"], "正式运行身份已变化。")
    require(sha256(formal_path) == frozen["hashes"]["formal_manifest"], "正式清单已变化。")
    with result_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with formal_path.open(encoding="utf-8", newline="") as stream:
        samples = list(csv.DictReader(stream))
    require(len(rows) == len(samples) == frozen["formal_n"] == inference["documents"], "正式结果数量不符。")
    require(len({row["document_hash"] for row in rows}) == len(rows), "正式结果文档重复。")
    confidence = np.array([float(row["confidence"]) for row in rows])
    correct = np.array([int(row["correct"]) for row in rows])
    require(np.isfinite(confidence).all() and np.all((confidence >= 0) & (confidence <= 1)), "置信度非法。")
    labels = np.searchsorted(frozen["bin_edges"][1:-1], confidence, side="right")
    for i, (row, sample) in enumerate(zip(rows, samples)):
        require(all(row[key] == value for key, value in sample.items()), "结果不符合正式清单顺序或位置。")
        require(row["checkpoint_id"] == frozen["hashes"]["checkpoint"], "权重身份不一致。")
        pred = int(row["predicted_token_id"])
        require(0 <= pred < 4096, "预测token ID非法。")
        require(correct[i] == int(pred == int(row["target_token_id"])), "Y与预测/目标不一致。")
        require(abs(float(row["deviation"]) - (correct[i] - confidence[i])) < 1e-12, "D不一致。")
        require(int(row["confidence_group"]) == int(labels[i]) + 1, "冻结分组不一致。")

    print("[2/4] 计算5组正确率、偏差、区间与Bonferroni比较", flush=True)
    rules, k = frozen["analysis"], frozen["group_count"]
    require(math.isclose(rules["simultaneous_z"], float(norm.ppf(1 - .05 / (2 * k)))),
            "冻结临界值不一致。")
    groups = []
    for group in range(k):
        chosen = labels == group
        stats = mean_inference(confidence[chosen], correct[chosen], rules, k)
        require(stats["n"] == inference["group_counts"][str(group + 1)], "分组计数不一致。")
        groups.append({"group": group + 1, "left": frozen["bin_edges"][group],
                       "right": frozen["bin_edges"][group + 1], "right_inclusive": group == k - 1,
                       "sample_fraction": stats["n"] / len(rows), **stats})
    overall = mean_inference(confidence, correct, rules, 1)
    ece = float(sum(row["sample_fraction"] * abs(row["mean_deviation"])
                    for row in groups if row["n"] > 0))
    require(sum(row["n"] for row in groups) == len(rows), "分组人数之和错误。")
    require(math.isclose(overall["mean_deviation"], overall["accuracy"] - overall["mean_confidence"], abs_tol=1e-12),
            "总体均值恒等式错误。")
    require(math.isclose(sum(row["sample_fraction"] * row["mean_deviation"] for row in groups if row["n"]),
                         overall["mean_deviation"], abs_tol=1e-12), "组加权偏差不等于总体偏差。")

    print("[3/4] 保存统计表、总体摘要及分析来源", flush=True)
    output = ROOT / "results/analysis-a"
    output.mkdir(parents=True, exist_ok=True)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(groups[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(groups)
    table_path = output / "group-statistics.csv"
    atomic_write(table_path, stream.getvalue().encode("utf-8"))
    review_path = ROOT / "results/data-audit/validation-history-review.json"
    review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else None
    summary = {
        "status": "experiment_A_complete",
        "analyzed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "documents": len(rows), "group_count": k, "overall_supplementary": overall,
        "fixed_bin_ECE_descriptive": ece,
        "group_rejections_familywise": [row["group"] for row in groups if row["reject_zero_familywise"]],
        "group_directions": {str(row["group"]): row["direction"] for row in groups},
        "group_intervals_within_5pp_tolerance": [row["group"] for row in groups if row["simultaneous_interval_within_tolerance"]],
        "all_groups_use_CLT": all(row["interval_method"] == "CLT_normal_approximation" for row in groups),
        "primary_family_alpha": .05,
        "interval_units": "probability units; multiply by 100 for percentage points",
        "independence_assumption": "One observation per eligible story; residual story/source dependence not ruled out.",
        "history_review_conclusion": review["conclusion"] if review else None,
        "interpretation_limits": [
            "Intervals are approximate under independent-document sampling; they are not exact nonnormal finite-sample guarantees.",
            "Failure to reject zero is not proof of calibration; group means can conceal within-group differences.",
            "Overall signed bias can cancel; ECE is descriptive and depends on bins and sample size.",
            "Overall interval is supplementary, outside the five-group primary test family.",
            "Results describe the fixed model on eligible existing validation stories with 128-token context.",
        ],
        "hashes": {"frozen_config": sha256(frozen_path), "predictions": sha256(result_path),
                   "formal_manifest": sha256(formal_path), "inference_summary": sha256(inference_path),
                   "group_statistics": sha256(table_path), "analysis_script": sha256(Path(__file__).resolve()),
                   "history_review": sha256(review_path) if review else None},
        "versions": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__},
    }
    atomic_write(output / "analysis-summary.json",
                 (json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))

    print("[4/4] 输出各组联合区间（单位：百分点）", flush=True)
    direction_zh = {"overconfidence_evidence": "偏自信证据", "underconfidence_evidence": "偏保守证据",
                    "direction_unresolved": "方向证据不足", "insufficient_n": "样本不足，仅描述"}
    for row in groups:
        low, high = row["simultaneous_ci_lower"], row["simultaneous_ci_upper"]
        interval = f"[{100*low:+.2f}, {100*high:+.2f}]" if low is not None else "未作推断"
        p = f"{row['p_bonferroni']:.3g}" if row["p_bonferroni"] is not None else "不适用"
        print(f"组{row['group']} | n={row['n']} | 平均C={100*row['mean_confidence']:.2f}% | "
              f"正确率={100*row['accuracy']:.2f}% | D={100*row['mean_deviation']:+.2f}个百分点 | "
              f"联合区间={interval} | 调整p={p} | {direction_zh[row['direction']]}")
    print(json.dumps({"documents": len(rows), "overall_accuracy": overall["accuracy"],
                      "overall_mean_confidence": overall["mean_confidence"],
                      "overall_mean_deviation": overall["mean_deviation"],
                      "fixed_bin_ECE_descriptive": ece,
                      "group_rejections_familywise": summary["group_rejections_familywise"],
                      "all_groups_use_CLT": summary["all_groups_use_CLT"]}, ensure_ascii=False, indent=2))
    print("步骤10完成：分组偏差、置信区间及多重比较结果已保存。")
    print(f"统计表：{table_path}")


if __name__ == "__main__":
    main()
