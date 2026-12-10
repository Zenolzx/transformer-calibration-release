"""按冻结清单运行正式预测；不训练、不调整分组或样本量。"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import csv
import inspect
import json
from pathlib import Path
import runpy
import sys
import time
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "snapshot/code"
sys.path.insert(0, str(CODE))

import numpy as np
import torch
from transformer_lab_code.model import TransformerLM


def validate_groups(rows: list[dict], frozen: dict) -> None:
    for row in rows:
        expected = int(np.searchsorted(frozen["bin_edges"][1:-1], float(row["confidence"]), side="right")) + 1
        if int(row["confidence_group"]) != expected:
            raise RuntimeError("结果中的分组不符合冻结边界。")
        if row["checkpoint_id"] != frozen["hashes"]["checkpoint"]:
            raise RuntimeError("结果中的权重身份不一致。")


def main() -> None:
    started = time.perf_counter()
    support = runpy.run_path(str(ROOT / "scripts/07_run_pilot.py"))
    require, sha256 = support["require"], support["sha256"]
    atomic_write, json_bytes = support["atomic_write"], support["json_bytes"]
    require(Path(sys.prefix) == Path("/home/liuzhexi/.venvs/prob-stat-calibration"),
            "请使用本实验独立Python环境。")
    require(Path(inspect.getfile(TransformerLM)).resolve().is_relative_to(CODE.resolve()),
            "模型导入路径不是实验副本。")
    require(torch.cuda.is_available(), "CUDA不可用。")
    torch.manual_seed(20261210)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    print("[1/4] 核验冻结配置、正式清单和模型身份", flush=True)
    frozen_path = ROOT / "configs/calibration-frozen.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    require(frozen["status"] == "formal_design_frozen", "正式设计未冻结。")
    sample_path = ROOT / frozen["formal_manifest"]
    model_path = ROOT / frozen["snapshot_model"]
    manifest_path = ROOT / "snapshot/data/manifest.json"
    for path, key in ((sample_path, "formal_manifest"), (model_path, "checkpoint"),
                      (manifest_path, "data_manifest"),
                      (ROOT / "snapshot/data/valid.npy", "valid_array"),
                      (ROOT / "snapshot/data/tokenizer.json", "tokenizer"),
                      (ROOT / frozen["pilot_manifest"], "pilot_manifest"),
                      (ROOT / "results/pilot/run-identity.json", "pilot_identity"),
                      (ROOT / "scripts/08_freeze_design.py", "freeze_script")):
        require(sha256(path) == frozen["hashes"][key], f"冻结文件校验失败：{path}")
    require(support["code_digest"]() == frozen["hashes"]["snapshot_python_code"],
            "模型副本源码与冻结版本不同。")
    pilot_identity = json.loads((ROOT / "results/pilot/run-identity.json").read_text(encoding="utf-8"))
    require(sha256(ROOT / "scripts/07_run_pilot.py") == pilot_identity["script_sha256"],
            "复用的预测支持脚本与预实验版本不同。")
    with sample_path.open(encoding="utf-8", newline="") as stream:
        samples = list(csv.DictReader(stream))
    with (ROOT / frozen["pilot_manifest"]).open(encoding="utf-8", newline="") as stream:
        pilot_samples = list(csv.DictReader(stream))
    require(len(samples) == frozen["formal_n"] == 8000, "正式清单应恰好8,000篇。")
    require(all(row["split"] == "formal" for row in samples), "正式清单split错误。")
    require(len({row["document_hash"] for row in samples}) == len(samples), "正式文档重复。")
    require(not {row["document_hash"] for row in samples} & {row["document_hash"] for row in pilot_samples},
            "正式与预实验文档重叠。")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = json.loads((ROOT / "snapshot/model/config.json").read_text(encoding="utf-8"))
    output = ROOT / "results/formal"
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "stage": "formal_fixed_design",
        "frozen_config_sha256": sha256(frozen_path),
        "formal_manifest_sha256": frozen["hashes"]["formal_manifest"],
        "checkpoint_sha256": frozen["hashes"]["checkpoint"],
        "valid_array_sha256": frozen["hashes"]["valid_array"],
        "snapshot_python_code_sha256": frozen["hashes"]["snapshot_python_code"],
        "script_sha256": sha256(Path(__file__).resolve()),
        "support_script_sha256": sha256(ROOT / "scripts/07_run_pilot.py"),
        "python_version": sys.version,
        "torch": torch.__version__, "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": frozen["batch_size"], "context_length": frozen["context_length"],
        "formal_n": frozen["formal_n"], "bin_edges": frozen["bin_edges"],
        "precision": frozen["precision"],
        "checkpoint_save_interval_documents": 100,
    }
    identity_path, result_path = output / "run-identity.json", output / "predictions.csv"
    if identity_path.exists():
        require(identity_path.read_bytes() == json_bytes(identity),
                "已有正式运行身份不同，停止以避免混用。")
    else:
        require(not result_path.exists(), "已有正式结果缺少运行身份，需要核查。")
        atomic_write(identity_path, json_bytes(identity))
    rows = support["read_prefix"](result_path, samples, int(manifest["vocab_size"]))
    validate_groups(rows, frozen)
    if rows:
        print(f"  已核验 {len(rows)}/{len(samples)} 行，沿同一清单续跑。", flush=True)

    print("[2/4] 加载同一最终权重；eval、FP32、关闭梯度", flush=True)
    saved = torch.load(model_path, map_location="cpu", weights_only=False)
    require(saved["extra"]["config"] == config, "权重内外配置不一致。")
    require(saved["extra"]["data_identity"] == frozen["hashes"]["data_manifest"],
            "权重与数据manifest不一致。")
    checkpoint_step = int(saved["iteration"])
    torch.cuda.reset_peak_memory_stats()
    model = TransformerLM(**config["model"], device="cpu")
    model.load_state_dict(saved["model"], strict=True)
    del saved
    model.to("cuda").eval()
    valid = np.load(ROOT / "snapshot/data/valid.npy", mmap_mode="r", allow_pickle=False)
    batch_size, length = int(frozen["batch_size"]), int(frozen["context_length"])
    vocab_size = int(manifest["vocab_size"])
    require(batch_size == 8 and length == 128, "冻结推断参数异常。")
    edges = np.array(frozen["bin_edges"])
    last_saved = len(rows)
    batch_number = max((int(row["batch_number"]) for row in rows), default=0)
    invocation_initial_rows = len(rows)

    print("[3/4] 按固定顺序运行8,000篇，每约100篇保存检查点", flush=True)
    loop_started = time.perf_counter()
    with torch.inference_mode():
        while len(rows) < len(samples):
            offset = len(rows)
            selected = samples[offset:offset + batch_size]
            begin = time.perf_counter()
            contexts = []
            for sample in selected:
                start, target = int(sample["context_start"]), int(sample["target_offset"])
                doc_start, doc_end = int(sample["document_token_start"]), int(sample["document_token_end_exclusive"])
                require(doc_start <= start and target - start == length and target < doc_end,
                        "正式位置越界或窗口长度错误。")
                require(int(valid[target]) == int(sample["target_token_id"]), "目标ID不匹配。")
                require(not np.any(valid[start:target + 1] == manifest["eos_id"]), "正式窗口含EOS。")
                contexts.append(np.array(valid[start:target], dtype=np.int64))
            inputs = torch.as_tensor(np.stack(contexts), device="cuda", dtype=torch.long)
            logits = model(inputs).float()
            require(tuple(logits.shape) == (len(selected), length, vocab_size), "logits形状错误。")
            require(torch.isfinite(logits).all().item(), "logits含NaN/Inf。")
            last = logits[:, -1, :]
            probabilities = torch.softmax(last, dim=-1)
            errors = (probabilities.sum(-1) - 1).abs()
            require(float(errors.max().item()) <= 1e-5, "概率归一化误差超限。")
            confidence, prediction = probabilities.max(dim=-1)
            require(((confidence >= 0) & (confidence <= 1)).all().item(), "置信度范围异常。")
            if offset == 0:
                single = model(inputs[:1]).float()[0, -1]
                torch.testing.assert_close(single, last[0], atol=1e-4, rtol=1e-4)
                require(int(single.argmax().item()) == int(prediction[0].item()), "单条和批量预测不一致。")
                reference = last[0].cpu().numpy().astype(np.float64)
                reference = np.exp(reference - reference.max())
                reference /= reference.sum()
                require(float(np.max(np.abs(reference - probabilities[0].cpu().numpy()))) <= 1e-6,
                        "独立softmax检查失败。")
            confidences, predictions, probability_errors = confidence.tolist(), prediction.tolist(), errors.tolist()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            batch_number += 1
            peak_bytes = torch.cuda.max_memory_allocated()
            for sample, c, pred, error in zip(selected, confidences, predictions, probability_errors):
                y = int(pred == int(sample["target_token_id"]))
                rows.append({**sample,
                             "checkpoint_id": frozen["hashes"]["checkpoint"],
                             "predicted_token_id": pred, "confidence": c, "correct": y,
                             "deviation": y - c,
                             "confidence_group": int(np.searchsorted(edges[1:-1], c, side="right")) + 1,
                             "batch_number": batch_number, "batch_inference_seconds": elapsed,
                             "peak_cuda_allocated_bytes": peak_bytes, "probability_sum_error": error})
            del inputs, logits, last, probabilities, confidence, prediction, errors
            if len(rows) - last_saved >= 100 or len(rows) == len(samples):
                support["save_results"](result_path, rows)
                last_saved = len(rows)
            if len(rows) // 500 > offset // 500 or len(rows) == len(samples):
                print(f"  已完成 {len(rows)}/{len(samples)} 篇（最近保存至 {last_saved} 篇）", flush=True)

    print("[4/4] 核验结果完整性和固定分组，保存运行摘要", flush=True)
    verified = support["read_prefix"](result_path, samples, vocab_size)
    require(len(verified) == frozen["formal_n"], "正式结果不完整。")
    validate_groups(verified, frozen)
    performance = support["summarize"](verified)
    counts = Counter(int(row["confidence_group"]) for row in verified)
    summary = {
        "status": "formal_predictions_complete_statistics_pending",
        "completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "documents": len(verified), "checkpoint_step": checkpoint_step,
        "run_identity_sha256": sha256(identity_path),
        "predictions_sha256": sha256(result_path),
        "frozen_config_sha256": sha256(frozen_path),
        "group_counts": {str(group): counts[group] for group in range(1, frozen["group_count"] + 1)},
        "pilot_formal_overlap": 0,
        "inference_seconds_sum": performance["inference_seconds_sum"],
        "inference_documents_per_second": performance["inference_documents_per_second"],
        "peak_cuda_allocated_MiB": performance["peak_cuda_allocated_MiB"],
        "probability_sum_max_error": performance["probability_sum_max_error"],
        "invocation_total_wall_seconds": time.perf_counter() - started,
        "invocation_prediction_loop_wall_seconds": time.perf_counter() - loop_started,
        "invocation_new_documents": len(verified) - invocation_initial_rows,
        "timing_note": "Batch timing excludes CSV writes/loading and includes input construction/H2D/checks; persisted batches summed across resume. Current invocation wall time is not cumulative across restarts.",
        "formal_configuration_unchanged": True,
        "group_intervals_and_tests_computed": False,
    }
    atomic_write(output / "inference-summary.json", json_bytes(summary))
    print(json.dumps({key: summary[key] for key in (
        "documents", "group_counts", "pilot_formal_overlap", "inference_seconds_sum",
        "inference_documents_per_second", "peak_cuda_allocated_MiB",
        "formal_configuration_unchanged", "group_intervals_and_tests_computed")},
        ensure_ascii=False, indent=2))
    print("步骤9完成：8,000篇正式预测已保存，等待分组统计分析。")
    print(f"正式运行摘要：{output / 'inference-summary.json'}")


if __name__ == "__main__":
    main()
