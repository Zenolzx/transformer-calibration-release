"""Evaluate the three experiment C checkpoints on the same formal documents."""
import csv
import json
from pathlib import Path
import runpy
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "snapshot/code"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.stats import norm
import torch
from training_lab_code.checkpoint import read_checkpoint
from transformer_lab_code.model import TransformerLM


def measure(model, contexts, targets, batch_size, vocabulary_size):
    predictions, probabilities = [], []
    with torch.inference_mode():
        for offset in range(0, len(contexts), batch_size):
            inputs = torch.as_tensor(contexts[offset:offset + batch_size], device="cuda")
            logits = model(inputs).float()
            if tuple(logits.shape) != (*inputs.shape, vocabulary_size):
                raise RuntimeError("预测输出形状错误。")
            distribution = logits[:, -1].softmax(dim=-1)
            if not torch.isfinite(distribution).all().item() or (
                    distribution.sum(-1) - 1).abs().max().item() > 1e-5:
                raise RuntimeError("预测概率异常。")
            confidence, prediction = distribution.max(dim=-1)
            predictions.extend(prediction.tolist())
            probabilities.extend(confidence.tolist())
    predicted = np.array(predictions)
    return predicted, np.array(probabilities), (predicted == targets).astype(np.int64)


def paired_intervals(early, late, alpha):
    # The family contains the accuracy difference and the confidence difference.
    critical = float(norm.isf(alpha / 4))
    out = []
    for key in ("correct", "confidence"):
        delta = late[key] - early[key]
        estimate = float(delta.mean())
        se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
        out.append({"metric": key, "comparison": "500_minus_100", "n_pairs": len(delta),
                    "mean_difference": estimate, "standard_error": se,
                    "joint_ci_lower": estimate - critical * se,
                    "joint_ci_upper": estimate + critical * se})
    return out


def plot(stages, groups, figure_dir):
    font = Path("/mnt/c/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(),
                         "axes.unicode_minus": False, "svg.fonttype": "path"})
    steps = [row["step"] for row in stages]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), layout="constrained")
    ax = axes[0]
    for key, label, marker, color in [
        ("accuracy", "实际正确率", "o", "#176187"),
        ("mean_confidence", "平均置信度", "s", "#a64420"),
    ]:
        ax.plot(steps, [row[key] for row in stages], marker=marker, color=color, label=label)
    ax.set(xlabel="训练步数", xticks=steps, title="准确率与平均置信度")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax = axes[1]
    ax.axhline(0, color="#52616b", linestyle="--", linewidth=1)
    for step, color, marker in zip(steps, ["#515d77", "#176187", "#a64420"], ["o", "s", "^"]):
        rows = [row for row in groups if row["step"] == step]
        n_groups = [row["group"] for row in rows]
        ax.plot(n_groups, [100 * row["mean_deviation"] if row["n"] else np.nan
                           for row in rows], marker=marker, color=color, label=f"第{step}步")
    ax.set(xlabel="固定置信度组", xticks=n_groups, ylabel="偏差（百分点）", title="各组平均偏差")
    for ax in axes:
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False)
    figure_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(figure_dir / f"04-training-stages.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    if Path(sys.prefix) != Path("/home/liuzhexi/.venvs/prob-stat-calibration") or not torch.cuda.is_available():
        raise RuntimeError("请使用本作业独立 Python 环境，并确认 CUDA 可用。")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    support = runpy.run_path(str(ROOT / "scripts/07_run_pilot.py"))
    sha, require = support["sha256"], support["require"]
    output = ROOT / "results/experiment-c"
    frozen_path = ROOT / "configs/calibration-frozen.json"
    fixed = json.loads(frozen_path.read_text(encoding="utf-8"))
    config_path = ROOT / "snapshot/model/config.json"
    train_config = json.loads(config_path.read_text(encoding="utf-8"))
    checkpoint_manifest_path = output / "checkpoint-manifest.json"
    checkpoints = json.loads(checkpoint_manifest_path.read_text(encoding="utf-8"))
    steps = [100, 300, 500]
    require(checkpoints["steps"] == steps and sha(config_path) == checkpoints["config_sha256"],
            "训练配置或快照清单不符。")
    require(sha(frozen_path) == json.loads(
        (ROOT / "results/formal/inference-summary.json").read_text(encoding="utf-8"))["frozen_config_sha256"],
        "冻结配置与实验A不一致。")
    require(support["code_digest"]() == fixed["hashes"]["snapshot_python_code"],
            "代码副本与冻结配置不一致。")
    sample_path = ROOT / fixed["formal_manifest"]
    valid_path = ROOT / "snapshot/data/valid.npy"
    data_manifest_path = ROOT / "snapshot/data/manifest.json"
    require(sha(sample_path) == fixed["hashes"]["formal_manifest"] and
            sha(valid_path) == fixed["hashes"]["valid_array"] and
            sha(data_manifest_path) == fixed["hashes"]["data_manifest"] == checkpoints["data_manifest_sha256"],
            "抽样清单或数据与冻结版本不一致。")
    data_manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    original_hash = sha(ROOT / fixed["snapshot_model"])
    require(original_hash == fixed["hashes"]["checkpoint"], "原模型副本权重已变化。")
    with sample_path.open(encoding="utf-8", newline="") as stream:
        samples = list(csv.DictReader(stream))
    require(len(samples) == fixed["formal_n"] == len({row["document_hash"] for row in samples}),
            "正式清单行数或文档唯一性错误。")
    valid = np.load(valid_path, mmap_mode="r", allow_pickle=False)
    length = fixed["context_length"]
    contexts = np.empty((len(samples), length), dtype=np.int64)
    targets = np.empty(len(samples), dtype=np.int64)
    for i, row in enumerate(samples):
        start, target = int(row["context_start"]), int(row["target_offset"])
        require(int(row["document_token_start"]) <= start and target - start == length
                and target < int(row["document_token_end_exclusive"]), "正式窗口越界。")
        require(not np.any(valid[start:target + 1] == data_manifest["eos_id"]), "正式窗口跨 EOS。")
        contexts[i], targets[i] = valid[start:target], valid[target]
        require(targets[i] == int(row["target_token_id"]), "目标 token 不一致。")

    stages, groups, results = [], [], {}
    edges = fixed["bin_edges"]
    tolerance = fixed["analysis"]["practical_tolerance"]
    for step in steps:
        path = output / "checkpoints" / f"step-{step:03d}.pt"
        weight_hash = sha(path)
        require(weight_hash == checkpoints["checkpoint_sha256"][str(step)], f"第{step}步权重校验失败。")
        checkpoint = read_checkpoint(path)
        require(checkpoint["iteration"] == step and checkpoint["extra"]["config"] == train_config
                and checkpoint["extra"]["data_identity"] == checkpoints["data_manifest_sha256"],
                f"第{step}步权重内容与清单不一致。")
        model = TransformerLM(**train_config["model"])
        model.load_state_dict(checkpoint["model"], strict=True)
        del checkpoint
        model.to("cuda").eval()
        predicted, confidence, correct = measure(model, contexts, targets, fixed["batch_size"],
                                                  data_manifest["vocab_size"])
        del model
        results[step] = {"correct": correct, "confidence": confidence}
        deviation = correct - confidence
        labels = np.searchsorted(edges[1:-1], confidence, side="right")
        ece = 0.0
        for label in range(len(edges) - 1):
            use = labels == label
            n = int(use.sum())
            gap = float(deviation[use].mean()) if n else None
            if n:
                ece += n / len(samples) * abs(gap)
            groups.append({"step": step, "group": label + 1, "left": edges[label],
                           "right": edges[label + 1], "n": n,
                           "accuracy": float(correct[use].mean()) if n else None,
                           "mean_confidence": float(confidence[use].mean()) if n else None,
                           "mean_deviation": gap})
        stages.append({"step": step, "n": len(samples), "accuracy": float(correct.mean()),
                       "mean_confidence": float(confidence.mean()),
                       "mean_deviation": float(deviation.mean()), "fixed_bin_ece": ece})
        prediction_rows = [
            {**row, "checkpoint_step": step, "checkpoint_id": weight_hash,
             "predicted_token_id": int(predicted[i]), "confidence": float(confidence[i]),
             "correct": int(correct[i]), "deviation": float(deviation[i]),
             "confidence_group": int(labels[i]) + 1}
            for i, row in enumerate(samples)
        ]
        support["save_results"](output / f"predictions-step-{step:03d}.csv", prediction_rows)
        print(f"第{step}步 | n={len(samples)} | 正确率={correct.mean():.2%} | "
              f"平均置信度={confidence.mean():.2%} | 偏差={100*deviation.mean():+.2f} pp | "
              f"固定分组 ECE={ece:.2%}", flush=True)

    intervals = paired_intervals(results[100], results[500], 1 - fixed["analysis"]["confidence_level"])
    support["save_results"](output / "stage-summary.csv", stages)
    support["save_results"](output / "group-summary.csv", groups)
    support["save_results"](output / "paired-differences.csv", intervals)
    plot(stages, groups, ROOT / "figures")
    require(sha(ROOT / fixed["snapshot_model"]) == original_hash, "原模型副本哈希发生变化。")
    manifest = {"status": "experiment_C_complete", "n_per_step": len(samples), "steps": steps,
                "frozen_config_sha256": sha(frozen_path), "checkpoint_manifest_sha256": sha(checkpoint_manifest_path),
                "formal_sample_sha256": sha(sample_path), "original_checkpoint_sha256": original_hash,
                "tolerance_pp_from_experiment_A": 100 * tolerance,
                "analysis_script_sha256": sha(Path(__file__).resolve()),
                "scope": "One training trajectory; paired document windows; group statistics are descriptive."}
    support["atomic_write"](output / "analysis-summary.json", support["json_bytes"](manifest))
    for row in intervals:
        print(f"{row['metric']} 500步减100步 | {100*row['mean_difference']:+.2f} pp | "
              f"联合95%区间 [{100*row['joint_ci_lower']:+.2f}, {100*row['joint_ci_upper']:+.2f}] pp")
    print("步骤14完成：三个阶段的配对比较、统计表和图已保存。")


if __name__ == "__main__":
    main()
