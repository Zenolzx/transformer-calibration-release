"""工程冒烟检查：只读取模型快照，不训练，不产生正式统计结论。"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "snapshot/code"
sys.path.insert(0, str(CODE))

import numpy as np
import torch
from tokenizer_lab_code.storage import load_model
from transformer_lab_code.model import TransformerLM


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    require(Path(sys.prefix) == Path("/home/liuzhexi/.venvs/prob-stat-calibration"),
            "请用本实验独立环境的Python运行。")
    require(Path(inspect.getfile(TransformerLM)).resolve().is_relative_to(CODE.resolve()),
            "模型导入路径不是本实验副本。")
    require(torch.cuda.is_available(), "CUDA不可用。")
    torch.manual_seed(20261210)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    data_dir = ROOT / "snapshot/data"
    model_dir = ROOT / "snapshot/model"
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    print("[1/4] 核验数据、分词器和权重身份", flush=True)
    tokenizer_hash = sha256(data_dir / "tokenizer.json")
    require(tokenizer_hash == manifest["tokenizer_sha256"], "分词器哈希不匹配。")
    require(sha256(data_dir / "valid.npy") == manifest["valid"]["sha256"],
            "验证数组哈希不匹配。")
    require(config["model"]["vocab_size"] == manifest["vocab_size"], "词表大小不匹配。")

    # 来自用户自己的已核验本地训练快照，包含优化器/RNG等非权重对象。
    saved = torch.load(model_dir / "last.pt", map_location="cpu", weights_only=False)
    require(saved["extra"]["config"] == config, "权重内配置与外部配置不一致。")
    require(saved["extra"]["tokenizer_sha256"] == tokenizer_hash
            if "tokenizer_sha256" in saved["extra"] else True,
            "权重记录的分词器不匹配。")
    require(saved["extra"]["data_identity"] == sha256(manifest_path),
            "训练权重与配套数据manifest不匹配。")

    print("[2/4] 严格加载模型参数，准备4个文档窗口", flush=True)
    model = TransformerLM(**config["model"], device="cpu")
    model.load_state_dict(saved["model"], strict=True)
    step = int(saved["iteration"])
    del saved
    model.to("cuda").eval()
    parameter_count = sum(p.numel() for p in model.parameters())
    require(all(torch.isfinite(p).all().item() for p in model.parameters()),
            "模型参数包含NaN或Inf。")
    tokenizer = load_model(data_dir / "tokenizer.json")
    eos = int(manifest["eos_id"])
    require(tokenizer.vocab[eos] == b"<|endoftext|>", "EOS语义不匹配。")
    valid = np.load(data_dir / "valid.npy", mmap_mode="r", allow_pickle=False)
    require(valid.ndim == 1 and len(valid) == manifest["valid"]["tokens"],
            "验证数组长度或维度不匹配。")
    require(int(valid.min()) >= 0 and int(valid.max()) < manifest["vocab_size"],
            "验证数组含非法token ID。")
    boundaries = np.flatnonzero(valid == eos)
    length = 128
    require(config["model"]["context_length"] >= length, "模型最大上下文不足128。")
    windows, records = [], []
    # 仅取两个EOS之间的完整片段，跳过可能残缺的首尾。
    # 这4篇为工程检查保留，后续从预实验和正式抽样框中排除。
    for index, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:]), start=1):
        start, end = int(left) + 1, int(right)
        if end - start < length + 1:
            continue
        target_offset = start + length
        context = np.array(valid[start:target_offset], dtype=np.int64)
        require(len(context) == length and not np.any(context == eos), "上下文边界错误。")
        windows.append(context)
        records.append({
            "fragment_index": index,
            "document_token_start": start,
            "document_token_end_exclusive": end,
            "context_start": start,
            "context_length": length,
            "target_offset": target_offset,
            "target_token_id": int(valid[target_offset]),
            "role": "engineering_check_exclude_from_pilot_and_formal",
        })
        if len(windows) == 4:
            break
    require(len(windows) == 4, "完整文档数量不足4篇。")
    inputs = torch.as_tensor(np.stack(windows), device="cuda", dtype=torch.long)

    print("[3/4] 检查输出、概率、批量一致性与因果性", flush=True)
    with torch.inference_mode():
        logits = model(inputs).float()
        require(tuple(logits.shape) == (4, length, manifest["vocab_size"]),
                f"logits形状异常：{tuple(logits.shape)}")
        require(torch.isfinite(logits).all().item(), "logits含非有限值。")
        last_logits = logits[:, -1, :]
        probabilities = torch.softmax(last_logits, dim=-1)
        probability_sum_error = float((probabilities.sum(-1) - 1).abs().max().item())
        require(probability_sum_error <= 1e-5, "概率归一化误差超限。")
        confidence, prediction = probabilities.max(dim=-1)
        require(((confidence >= 0) & (confidence <= 1)).all().item(), "置信度超范围。")

        # 独立float64 NumPy计算核验概率，不只重复同一PyTorch调用。
        reference = last_logits.cpu().numpy().astype(np.float64)
        reference = np.exp(reference - reference.max(axis=-1, keepdims=True))
        reference /= reference.sum(axis=-1, keepdims=True)
        softmax_error = float(np.max(np.abs(reference - probabilities.cpu().numpy())))
        require(softmax_error <= 1e-6, "独立softmax核验误差超限。")

        single_logits = model(inputs[:1]).float()
        batch_single_max_error = float((single_logits[0] - logits[0]).abs().max().item())
        torch.testing.assert_close(single_logits[0], logits[0], atol=1e-4, rtol=1e-4)
        require(int(single_logits[0, -1].argmax().item()) == int(prediction[0].item()),
                "单条和批量预测不同，请检查数值误差或近并列候选。")

        changed = inputs[:1].clone()
        changed[:, 64:] = (changed[:, 64:] + 1) % manifest["vocab_size"]
        changed_logits = model(changed).float()
        causal_max_error = float((changed_logits[:, :64] - single_logits[:, :64]).abs().max().item())
        torch.testing.assert_close(changed_logits[:, :64], single_logits[:, :64],
                                   atol=1e-5, rtol=1e-5)
    torch.cuda.synchronize()

    for row, conf, pred, context in zip(records, confidence.tolist(), prediction.tolist(), windows):
        row.update({
            "predicted_token_id": pred,
            "confidence": conf,
            "correct": int(pred == row["target_token_id"]),
            "context_tail_text": tokenizer.decode(context[-24:].tolist()),
            "target_text": tokenizer.decode([row["target_token_id"]]),
            "prediction_text": tokenizer.decode([pred]),
        })

    print("[4/4] 保存工程检查记录（不计算正式准确率/校准结论）", flush=True)
    output = ROOT / "results/smoke"
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "status": "passed",
        "checked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "python_executable": sys.executable,
        "model_source": inspect.getfile(TransformerLM),
        "script_sha256": sha256(Path(__file__).resolve()),
        "checkpoint_sha256": sha256(model_dir / "last.pt"),
        "tokenizer_sha256": tokenizer_hash,
        "manifest_sha256": sha256(manifest_path),
        "checkpoint_step": step,
        "parameter_count": parameter_count,
        "logits_shape": list(logits.shape),
        "probability_sum_max_error": probability_sum_error,
        "numpy_softmax_max_error": softmax_error,
        "batch_single_logits_max_error": batch_single_max_error,
        "causal_logits_max_error": causal_max_error,
        "checks": {"strict_weight_loading": True, "finite_parameters_and_logits": True,
                   "probabilities_normalized": True, "independent_softmax": True,
                   "batch_single_consistency": True, "causal_mask": True},
        "samples": records,
    }
    (output / "model-check.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "reserved-documents.json").write_text(json.dumps({
        "valid_array_sha256": manifest["valid"]["sha256"],
        "reason": "engineering examples already inspected; exclude from pilot and formal samples",
        "documents": [{k: row[k] for k in ("fragment_index", "document_token_start",
                                           "document_token_end_exclusive")} for row in records],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in records:
        print(json.dumps({k: row[k] for k in ("fragment_index", "context_tail_text", "target_text",
                                              "prediction_text", "confidence", "correct")},
                         ensure_ascii=False))
    print(f"训练步数：{step}；参数量：{parameter_count:,}；logits形状：{list(logits.shape)}")
    print(f"概率和最大误差：{probability_sum_error:.3g}；因果性最大误差：{causal_max_error:.3g}")
    print("步骤3完成：权重加载、概率输出、批量一致性与因果性检查通过。")
    print(f"检查记录：{output / 'model-check.json'}")


if __name__ == "__main__":
    main()
