"""根据已约定规则冻结正式方案；只分析预实验，不运行模型预测。"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import runpy
import sys

sys.dont_write_bytecode = True
import numpy as np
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


def write_once_or_verify(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == content, f"已有冻结文件不同，停止避免覆盖：{path}")
    else:
        path.write_bytes(content)


def csv_bytes(rows: list[dict]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def make_edges(confidence: np.ndarray) -> np.ndarray:
    require(len(confidence) > 0 and np.isfinite(confidence).all()
            and np.all((confidence >= 0) & (confidence <= 1)), "置信度非法。")
    edges = np.unique(np.r_[0.0, np.quantile(confidence, [.2, .4, .6, .8], method="linear"), 1.0])
    while len(edges) > 2:
        labels = np.searchsorted(edges[1:-1], confidence, side="right")
        counts = np.bincount(labels, minlength=len(edges) - 1)
        sparse = np.flatnonzero(counts < 50)
        if not len(sparse):
            break
        group = int(sparse[0])
        boundary_to_delete = group + 1 if group < len(counts) - 1 else group
        edges = np.delete(edges, boundary_to_delete)
    return edges


def main() -> None:
    require(Path(sys.prefix) == Path("/home/liuzhexi/.venvs/prob-stat-calibration"),
            "请使用本实验独立Python环境。")
    draft_path = ROOT / "configs/calibration-draft.json"
    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    pilot_dir = ROOT / "results/pilot"
    summary_path = pilot_dir / "pilot-summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    identity_path = pilot_dir / "run-identity.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    pilot_result_path = pilot_dir / "predictions.csv"
    formal_pool_path = ROOT / draft["formal_pool_manifest"]
    frozen_path = ROOT / "configs/calibration-frozen.json"
    require(not (ROOT / "results/formal/predictions.csv").exists() or frozen_path.exists(),
            "正式预测已存在而无冻结配置，必须先核查。")

    print("[1/4] 核验完整预实验和固定抽样清单", flush=True)
    require(summary["status"] == "pilot_complete_not_formal_evidence"
            and summary["documents"] == draft["pilot_documents"] == 500, "预实验未完整完成。")
    require(sha256(pilot_result_path) == summary["predictions_sha256"], "预实验结果已变化。")
    require(sha256(identity_path) == summary["run_identity_sha256"], "预实验身份已变化。")
    require(sha256(draft_path) == identity["draft_sha256"], "配置草案已变化。")
    require(sha256(ROOT / draft["pilot_manifest"]) == draft["hashes"]["pilot_manifest"],
            "预实验清单已变化。")
    require(sha256(formal_pool_path) == draft["hashes"]["formal_pool_manifest"], "正式候选池已变化。")
    require(sha256(ROOT / draft["snapshot_model"]) == identity["checkpoint_sha256"]
            == draft["hashes"]["checkpoint"], "权重已变化。")
    require(sha256(ROOT / "scripts/07_run_pilot.py") == identity["script_sha256"],
            "预实验推断脚本已变化。")
    support = runpy.run_path(str(ROOT / "scripts/07_run_pilot.py"))
    require(support["code_digest"]() == identity["snapshot_python_code_sha256"], "模型副本代码已变化。")
    with (ROOT / draft["pilot_manifest"]).open(encoding="utf-8", newline="") as stream:
        pilot_samples = list(csv.DictReader(stream))
    vocab_size = json.loads((ROOT / "snapshot/data/manifest.json").read_text(encoding="utf-8"))["vocab_size"]
    rows = support["read_prefix"](pilot_result_path, pilot_samples, int(vocab_size))
    require(len(rows) == 500, "预实验行数错误。")
    confidence = np.array([float(row["confidence"]) for row in rows])
    correct = np.array([int(row["correct"]) for row in rows])
    deviation = correct - confidence

    print("[2/4] 按预实验分位数及稀疏规则确定边界和样本规模", flush=True)
    edges = make_edges(confidence)
    labels = np.searchsorted(edges[1:-1], confidence, side="right")
    k = len(edges) - 1
    z_single = float(norm.ppf(.975))
    z_joint = float(norm.ppf(1 - .05 / (2 * k)))
    design_rows = []
    required_totals = []
    for group in range(k):
        selected = labels == group
        count = int(selected.sum())
        require(count >= 2, "合并后分组仍不足以估计方差。")
        sd = float(deviation[selected].std(ddof=1))
        # 使用事先约定的1.96及0.05设计半宽，至少400篇/组。
        required = max(400, math.ceil((1.96 * sd / .05) ** 2))
        required_total = math.ceil(required * len(rows) / count)
        required_totals.append(required_total)
        design_rows.append({
            "group": group + 1, "left": float(edges[group]), "right": float(edges[group + 1]),
            "right_inclusive": int(group == k - 1),
            "pilot_n": count, "pilot_fraction": count / len(rows),
            "pilot_correct": int(correct[selected].sum()),
            "pilot_mean_confidence": float(confidence[selected].mean()),
            "pilot_accuracy": float(correct[selected].mean()),
            "pilot_mean_deviation": float(deviation[selected].mean()),
            "pilot_deviation_sd": sd,
            "required_group_n_planning": required,
            "required_total_n_planning": required_total,
        })
    n_precision = max(required_totals)
    with formal_pool_path.open(encoding="utf-8", newline="") as stream:
        pool = list(csv.DictReader(stream))
    requested_n = max(int(draft["formal_target_initial"]), n_precision)
    formal_n = min(requested_n, int(draft["formal_suggested_cap"]), len(pool))
    require(formal_n > 0, "正式样本池为空。")
    for row in design_rows:
        expected_n = formal_n * row["pilot_fraction"]
        row.update({
            "expected_formal_n": expected_n,
            "projected_pointwise_halfwidth": z_single * row["pilot_deviation_sd"] / math.sqrt(expected_n),
            "projected_simultaneous_halfwidth": z_joint * row["pilot_deviation_sd"] / math.sqrt(expected_n),
        })

    print("[3/4] 固定正式候选池前N篇；不重新抽样或改变位置", flush=True)
    formal = [{**row, "split": "formal"} for row in pool[:formal_n]]
    require(len({row["document_hash"] for row in formal}) == formal_n, "正式文档重复。")
    require(not {row["document_hash"] for row in formal} & {row["document_hash"] for row in rows},
            "正式与预实验文档重叠。")
    formal_path = ROOT / "data/manifests/formal-samples.csv"
    group_path = ROOT / "results/pilot/group-design.csv"
    write_once_or_verify(formal_path, csv_bytes(formal))
    write_once_or_verify(group_path, csv_bytes(design_rows))

    print("[4/4] 写入不可静默覆盖的正式配置", flush=True)
    frozen = {
        **draft,
        "status": "formal_design_frozen",
        "formal_n": formal_n,
        "bin_edges": edges.tolist(),
        "group_count": k,
        "formal_manifest": "data/manifests/formal-samples.csv",
        "batch_size": identity["batch_size"],
        "group_assignment": "left-closed right-open; final interval includes 1; searchsorted interior edges side=right",
        "planning": {"target_pointwise_halfwidth": .05,
                     "minimum_planning_group_n": 400,
                     "precision_based_total_n": n_precision,
                     "requested_total_n": requested_n,
                     "capped_below_requested": formal_n < requested_n,
                     "source": "pilot group SD and group fractions; not a precision guarantee"},
        "analysis": {
            "main_estimand": "E(Y-C | confidence in fixed interval), one independent-document observation",
            "confidence_level": .95,
            "main_test_family": "K two-sided group mean deviation tests",
            "multiplicity": "Bonferroni, family alpha=0.05",
            "pointwise_z": z_single,
            "simultaneous_z": z_joint,
            "minimum_formal_group_n_for_inference": 100,
            "clt_minimum_correct_and_incorrect_each": 10,
            "small_or_degenerate_rule": "n<100: descriptive only; otherwise if SD=0 or min(correct,incorrect)<10 use conservative Hoeffding mean intervals for D in [-1,1], no normal p-value",
            "hoeffding_pointwise_halfwidth": "sqrt(2*log(2/0.05)/n)",
            "hoeffding_simultaneous_halfwidth": "sqrt(2*log(2*K/0.05)/n)",
            "practical_tolerance": .05,
            "overall_deviation": "supplementary signed bias; does not measure full calibration quality",
            "ece": "descriptive only with fixed edges; finite-sample and binning sensitive",
            "experiment_B": {"statistic": "overall mean(Y-C)",
                             "sample_sizes": [n for n in (100, 200, 500, 1000, 2000, 4000, 8000) if n <= formal_n],
                             "repeats_per_n": 500, "rng": "PCG64", "seed": 20261211,
                             "replace": True, "reference": "formal empirical distribution, not true language population",
                             "reference_variance_ddof": 0, "sample_sd_ddof": 1,
                             "finite_population_correction": False},
        },
        "budget": {"formal_inference_seconds_from_pilot": formal_n / summary["inference_documents_per_second"],
                   "suggested_formal_wall_budget_seconds": 7200,
                   "timing_limitation": "projection excludes loading and CSV I/O; first pilot batch includes warm-up/checks"},
        "pilot_group_design": design_rows,
        "hashes": {**draft["hashes"],
                   "formal_manifest": sha256(formal_path),
                   "pilot_predictions": sha256(pilot_result_path),
                   "pilot_summary": sha256(summary_path),
                   "pilot_identity": sha256(identity_path),
                   "snapshot_python_code": identity["snapshot_python_code_sha256"],
                   "group_design": sha256(group_path),
                   "freeze_script": sha256(Path(__file__).resolve())},
        "limitations": ["Near-duplicate screen is lexical and threshold-specific; independence remains an assumption.",
                        "Assessment uses existing validation corpus; historical model-selection use is not yet established.",
                        "Conclusions apply to the fixed model, eligible stories and 128-token context."],
    }
    write_once_or_verify(frozen_path, (json.dumps(frozen, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({"formal_n": formal_n, "group_count": k, "bin_edges": edges.tolist(),
                      "pilot_group_counts": [row["pilot_n"] for row in design_rows],
                      "batch_size": identity["batch_size"], "context_length": draft["context_length"],
                      "bonferroni_z": z_joint,
                      "formal_configuration_frozen": True,
                      "formal_inference_started": False}, ensure_ascii=False, indent=2))
    print("步骤8完成：正式样本量、分组边界与分析规则已冻结，尚未运行正式预测。")
    print(f"正式配置：{frozen_path}")


if __name__ == "__main__":
    main()
