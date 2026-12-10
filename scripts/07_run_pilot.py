"""固定500篇预实验：逐文档导出C/Y/D；不读取正式候选的模型预测。"""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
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


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(CODE.rglob("*.py")):
        digest.update(path.relative_to(CODE).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def json_bytes(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def atomic_write(path: Path, content: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def save_results(path: Path, rows: list[dict]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, stream.getvalue().encode("utf-8"))


def read_prefix(path: Path, samples: list[dict], vocab_size: int) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) <= len(samples), "结果行数超出预实验清单。")
    for row, sample in zip(rows, samples):
        require(all(str(row.get(key)) == str(value) for key, value in sample.items()),
                "已有结果不是预实验清单的有序前缀，停止以避免混用。")
        confidence = float(row["confidence"])
        prediction = int(row["predicted_token_id"])
        correct = int(row["correct"])
        require(math.isfinite(confidence) and 0 <= confidence <= 1
                and 0 <= prediction < vocab_size, "已有结果含非法概率或预测ID。")
        require(correct == int(prediction == int(sample["target_token_id"])),
                "已有结果Y与预测/标签不一致。")
        require(abs(float(row["deviation"]) - (correct - confidence)) < 1e-12,
                "已有结果D不一致。")
    return rows


def summarize(rows: list[dict]) -> dict:
    confidence = np.array([float(row["confidence"]) for row in rows])
    correct = np.array([int(row["correct"]) for row in rows])
    deviation = correct - confidence
    batches = {}
    for row in rows:
        number = int(row["batch_number"])
        elapsed = float(row["batch_inference_seconds"])
        require(number not in batches or batches[number] == elapsed, "批次耗时记录不一致。")
        batches[number] = elapsed
    seconds = sum(batches.values())
    require(seconds > 0, "推断耗时记录异常。")
    return {
        "documents": len(rows),
        "accuracy": float(correct.mean()),
        "mean_confidence": float(confidence.mean()),
        "mean_deviation_Y_minus_C": float(deviation.mean()),
        "deviation_sample_sd": float(deviation.std(ddof=1)),
        "confidence_quantiles": {str(q): float(np.quantile(confidence, q, method="linear"))
                                 for q in (0, .2, .4, .6, .8, 1)},
        "inference_seconds_sum": seconds,
        "inference_documents_per_second": len(rows) / seconds,
        "peak_cuda_allocated_MiB": max(int(row["peak_cuda_allocated_bytes"]) for row in rows) / 2**20,
        "probability_sum_max_error": max(float(row["probability_sum_error"]) for row in rows),
    }


def main() -> None:
    started = time.perf_counter()
    require(Path(sys.prefix) == Path("/home/liuzhexi/.venvs/prob-stat-calibration"),
            "请使用本实验独立Python环境。")
    require(Path(inspect.getfile(TransformerLM)).resolve().is_relative_to(CODE.resolve()),
            "模型导入路径不是副本。")
    require(torch.cuda.is_available(), "CUDA不可用。")
    torch.manual_seed(20261210)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    draft_path = ROOT / "configs/calibration-draft.json"
    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    model_path = ROOT / draft["snapshot_model"]
    sample_path = ROOT / draft["pilot_manifest"]
    manifest_path = ROOT / "snapshot/data/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = json.loads((ROOT / "snapshot/model/config.json").read_text(encoding="utf-8"))

    print("[1/4] 核验预实验清单、模型、数据和代码版本", flush=True)
    for path, key in ((model_path, "checkpoint"), (sample_path, "pilot_manifest"),
                      (manifest_path, "data_manifest"),
                      (ROOT / "snapshot/data/tokenizer.json", "tokenizer"),
                      (ROOT / "snapshot/data/valid.npy", "valid_array")):
        require(sha256(path) == draft["hashes"][key], f"文件校验失败：{path}")
    with sample_path.open(encoding="utf-8", newline="") as stream:
        samples = list(csv.DictReader(stream))
    require(len(samples) == draft["pilot_documents"] == 500, "预实验必须为固定500篇。")
    require(all(row["split"] == "pilot" for row in samples), "清单含非预实验文档。")
    require(len({row["document_hash"] for row in samples}) == len(samples), "文档重复。")
    output = ROOT / "results/pilot"
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "stage": "pilot_only",
        "draft_sha256": sha256(draft_path),
        "pilot_manifest_sha256": draft["hashes"]["pilot_manifest"],
        "checkpoint_sha256": draft["hashes"]["checkpoint"],
        "valid_array_sha256": draft["hashes"]["valid_array"],
        "snapshot_python_code_sha256": code_digest(),
        "script_sha256": sha256(Path(__file__).resolve()),
        "python_version": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": int(draft["initial_batch_size"]),
        "context_length": int(draft["context_length"]),
        "precision": draft["precision"],
    }
    identity_path = output / "run-identity.json"
    result_path = output / "predictions.csv"
    if identity_path.exists():
        require(identity_path.read_bytes() == json_bytes(identity),
                "已有预实验身份与当前配置/代码不同，停止避免混用。")
    else:
        require(not result_path.exists(), "已有结果缺少运行身份，需核查。")
        atomic_write(identity_path, json_bytes(identity))
    rows = read_prefix(result_path, samples, int(manifest["vocab_size"]))
    if rows:
        print(f"  已核验 {len(rows)}/500 行已有结果，将沿固定清单续跑。", flush=True)

    print("[2/4] 严格加载现成权重；eval模式、FP32、关闭梯度", flush=True)
    saved = torch.load(model_path, map_location="cpu", weights_only=False)
    require(saved["extra"]["config"] == config, "权重内外配置不一致。")
    require(saved["extra"]["data_identity"] == draft["hashes"]["data_manifest"],
            "权重与数据身份不匹配。")
    torch.cuda.reset_peak_memory_stats()
    model = TransformerLM(**config["model"], device="cpu")
    model.load_state_dict(saved["model"], strict=True)
    checkpoint_step = int(saved["iteration"])
    del saved
    model.to("cuda").eval()
    valid = np.load(ROOT / "snapshot/data/valid.npy", mmap_mode="r", allow_pickle=False)
    batch_size = identity["batch_size"]
    vocab_size = int(manifest["vocab_size"])
    length = identity["context_length"]
    require(0 < batch_size and length == 128, "预实验batch或上下文配置异常。")

    print("[3/4] 先完成20篇检查，再沿清单完成500篇", flush=True)
    loop_started = time.perf_counter()
    with torch.inference_mode():
        while len(rows) < len(samples):
            offset = len(rows)
            stop = min(offset + batch_size, 20 if offset < 20 else len(samples))
            selected = samples[offset:stop]
            begin = time.perf_counter()
            contexts = []
            for sample in selected:
                start, target = int(sample["context_start"]), int(sample["target_offset"])
                doc_start, doc_end = int(sample["document_token_start"]), int(sample["document_token_end_exclusive"])
                require(doc_start <= start and target - start == length and target < doc_end,
                        "样本位置越界或上下文长度错误。")
                require(int(valid[target]) == int(sample["target_token_id"]), "目标ID未对齐。")
                require(not np.any(valid[start:target + 1] == manifest["eos_id"]), "窗口跨EOS。")
                contexts.append(np.array(valid[start:target], dtype=np.int64))
            inputs = torch.as_tensor(np.stack(contexts), device="cuda", dtype=torch.long)
            logits = model(inputs).float()
            require(tuple(logits.shape) == (len(selected), length, vocab_size), "logits形状错误。")
            require(torch.isfinite(logits).all().item(), "logits含NaN/Inf。")
            last = logits[:, -1, :]
            probabilities = torch.softmax(last, dim=-1)
            errors = (probabilities.sum(-1) - 1).abs()
            require(float(errors.max().item()) <= 1e-5, "概率和误差超限。")
            confidence, prediction = probabilities.max(dim=-1)
            require(((confidence >= 0) & (confidence <= 1)).all().item(), "置信度范围异常。")
            if offset == 0:
                single = model(inputs[:1]).float()[0, -1]
                torch.testing.assert_close(single, last[0], atol=1e-4, rtol=1e-4)
                require(int(single.argmax().item()) == int(prediction[0].item()),
                        "单条和批量预测不同，需核查近并列候选。")
                reference = last[0].cpu().numpy().astype(np.float64)
                reference = np.exp(reference - reference.max())
                reference /= reference.sum()
                require(float(np.max(np.abs(reference - probabilities[0].cpu().numpy()))) <= 1e-6,
                        "独立softmax核验失败。")
            confidences, predictions, probability_errors = confidence.tolist(), prediction.tolist(), errors.tolist()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            batch_number = max((int(row["batch_number"]) for row in rows), default=0) + 1
            peak_bytes = torch.cuda.max_memory_allocated()
            for sample, c, pred, error in zip(selected, confidences, predictions, probability_errors):
                y = int(pred == int(sample["target_token_id"]))
                rows.append({**sample,
                             "checkpoint_id": draft["hashes"]["checkpoint"],
                             "predicted_token_id": pred, "confidence": c, "correct": y,
                             "deviation": y - c, "batch_number": batch_number,
                             "batch_inference_seconds": elapsed,
                             "peak_cuda_allocated_bytes": peak_bytes,
                             "probability_sum_error": error})
            # 每批原子保存完整前缀；中断后可用同一命令续跑。
            save_results(result_path, rows)
            del inputs, logits, last, probabilities, confidence, prediction, errors
            if len(rows) == 20:
                print("  前20篇检查通过：位置、输出有限性、概率和与独立softmax均正常。", flush=True)
            if len(rows) % 100 < batch_size or len(rows) == len(samples):
                print(f"  已完成 {len(rows)}/{len(samples)} 篇", flush=True)

    print("[4/4] 复核500行完整性并保存预实验摘要", flush=True)
    verified_rows = read_prefix(result_path, samples, vocab_size)
    require(len(verified_rows) == 500, "预实验结果不完整。")
    summary = {
        "status": "pilot_complete_not_formal_evidence",
        "completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "checkpoint_step": checkpoint_step,
        "run_identity_sha256": sha256(identity_path),
        "predictions_sha256": sha256(result_path),
        **summarize(verified_rows),
        "invocation_total_wall_seconds": time.perf_counter() - started,
        "invocation_pilot_loop_wall_seconds": time.perf_counter() - loop_started,
        "timing_note": "Batch timings include context construction, H2D, forward and checks, exclude CSV writes/model loading. First batch includes extra checks. Resume sums persisted batch timings.",
        "formal_inference_started": False,
        "formal_configuration_frozen": False,
    }
    atomic_write(output / "pilot-summary.json", json_bytes(summary))
    print(json.dumps({key: summary[key] for key in (
        "documents", "accuracy", "mean_confidence", "mean_deviation_Y_minus_C",
        "deviation_sample_sd", "confidence_quantiles", "inference_seconds_sum",
        "inference_documents_per_second", "peak_cuda_allocated_MiB",
        "formal_inference_started")}, ensure_ascii=False, indent=2))
    print("步骤7完成：500篇预实验预测已保存，正式实验尚未启动。")
    print(f"预实验摘要：{output / 'pilot-summary.json'}")


if __name__ == "__main__":
    main()
