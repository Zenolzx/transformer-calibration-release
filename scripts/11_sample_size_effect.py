"""实验B：从正式预测的经验分布有放回抽样。"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    config_path = ROOT / "configs/calibration-frozen.json"
    predictions = ROOT / "results/formal/predictions.csv"
    summary_path = ROOT / "results/formal/inference-summary.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for path, key in [(config_path, "frozen_config_sha256"), (predictions, "predictions_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != summary[key]:
            raise RuntimeError(f"文件与正式运行记录不一致：{path}")

    with predictions.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    correct = np.array([int(row["correct"]) for row in rows])
    confidence = np.array([float(row["confidence"]) for row in rows])
    if (len(rows) != config["formal_n"]
            or len({row["document_hash"] for row in rows}) != len(rows)
            or not np.isin(correct, [0, 1]).all()
            or not ((confidence >= 0) & (confidence <= 1)).all()):
        raise RuntimeError("正式预测人数、文档唯一性或 C/Y 取值不符合预期。")
    deviation = correct - confidence
    reference_mean = float(deviation.mean())
    reference_sd = float(deviation.std(ddof=0))
    settings = config["analysis"]["experiment_B"]
    if not settings["replace"] or settings["rng"] != "PCG64":
        raise RuntimeError("抽样设置与固定方案不符。")
    repeats = settings["repeats_per_n"]
    rng = np.random.Generator(np.random.PCG64(settings["seed"]))
    z = config["analysis"]["pointwise_z"]
    results = []
    raw = []
    print("样本量    经验标准差(pp)    理论标准差(pp)    平均区间宽度(pp)")
    for n in settings["sample_sizes"]:
        sample = deviation[rng.integers(len(deviation), size=(repeats, n))]
        estimates = sample.mean(axis=1)
        halfwidths = z * sample.std(axis=1, ddof=1) / np.sqrt(n)
        theoretical_sd = reference_sd / np.sqrt(n)
        lower, upper = estimates - halfwidths, estimates + halfwidths
        q025, q975 = np.quantile(estimates, [.025, .975])
        result = {
            "sample_n": n, "repeats": repeats,
            "empirical_sd_of_means": float(estimates.std(ddof=1)),
            "theoretical_sd_of_means": float(theoretical_sd),
            "mean_interval_width": float(2 * halfwidths.mean()),
            "theoretical_interval_width": float(2 * z * theoretical_sd),
            "estimate_quantile_025": float(q025), "estimate_quantile_975": float(q975),
        }
        results.append(result)
        for rep, (estimate, lo, hi) in enumerate(zip(estimates, lower, upper), start=1):
            raw.append({"sample_n": n, "repeat": rep, "mean_deviation": float(estimate),
                        "ci_lower": float(lo), "ci_upper": float(hi)})
        print(f"{n:>6}    {100*result['empirical_sd_of_means']:>14.3f}    "
              f"{100*theoretical_sd:>14.3f}    {100*result['mean_interval_width']:>16.3f}")

    out = ROOT / "results/analysis-b"
    out.mkdir(parents=True, exist_ok=True)
    for filename, records in [("sample-size-summary.csv", results), ("resamples.csv", raw)]:
        with (out / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    metadata = {
        "status": "experiment_B_complete",
        "reference_n": len(rows), "reference_mean": reference_mean, "reference_sd_ddof0": reference_sd,
        "sampling": settings, "numpy_version": np.__version__,
        "predictions_sha256": summary["predictions_sha256"],
        "frozen_config_sha256": summary["frozen_config_sha256"],
        "summary_rows": len(results), "resample_rows": len(raw),
        "csv_units": "probability units, multiply by 100 for percentage points",
    }
    (out / "analysis-summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"步骤11完成：已保存 {len(results)} 档样本量、{len(raw)} 次重复抽样。")


if __name__ == "__main__":
    main()
