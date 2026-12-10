"""冻结预实验与正式候选文档/位置清单；不加载模型或计算预测。"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PILOT_N = 500
CONTEXT_LENGTH = 128
DOCUMENT_SEED = 20261209
POSITION_SEED = 20261210


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_bytes(rows: list[dict]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def write_once_or_verify(path: Path, content: bytes) -> None:
    if path.exists():
        require(path.read_bytes() == content,
                f"已有文件与本次生成结果不同，停止避免覆盖：{path}")
    else:
        path.write_bytes(content)


def make_rows(documents: list[dict], valid: np.ndarray, eos: int) -> list[dict]:
    order = np.random.Generator(np.random.PCG64(DOCUMENT_SEED)).permutation(len(documents))
    position_rng = np.random.Generator(np.random.PCG64(POSITION_SEED))
    rows = []
    for rank, selected in enumerate(order):
        document = documents[int(selected)]
        start = int(document["document_token_start"])
        end = int(document["document_token_end_exclusive"])
        target = int(position_rng.integers(start + CONTEXT_LENGTH, end))
        context_start = target - CONTEXT_LENGTH
        require(start <= context_start < target < end, "抽样位置越过文档边界。")
        require(target - context_start == CONTEXT_LENGTH, "上下文长度错误。")
        require(not np.any(valid[context_start:target + 1] == eos), "窗口或目标含EOS。")
        is_pilot = rank < PILOT_N
        rows.append({
            "split": "pilot" if is_pilot else "formal_pool",
            "sample_order": rank + 1 if is_pilot else rank - PILOT_N + 1,
            "document_id": document["document_id"],
            "document_hash": document["document_hash"],
            "fragment_index": document["fragment_index"],
            "document_token_start": start,
            "document_token_end_exclusive": end,
            "document_token_count": end - start,
            "position": target - start,
            "target_offset": target,
            "context_start": context_start,
            "context_length": CONTEXT_LENGTH,
            "target_token_id": int(valid[target]),
        })
    return rows


def main() -> None:
    require(Path(sys.prefix) == Path("/home/liuzhexi/.venvs/prob-stat-calibration"),
            "请用本实验独立Python环境运行。")
    directory = ROOT / "data/manifests"
    eligible_path = directory / "eligible-documents.jsonl"
    audit_path = directory / "audit-summary.json"
    near_path = ROOT / "results/data-audit/near-duplicate-summary.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    near = json.loads(near_path.read_text(encoding="utf-8"))
    print("[1/4] 核验审计记录与候选筛查结果", flush=True)
    eligible_hash = sha256(eligible_path)
    require(eligible_hash == audit["eligible_manifest_sha256"]
            == near["eligible_manifest_sha256"], "抽样框与审计记录不匹配。")
    require(sha256(audit_path) == near["exact_audit_summary_sha256"], "审计摘要已变化。")
    require(near["train_valid_candidate_pairs"] == 0 and near["valid_valid_candidate_pairs"] == 0,
            "存在近重复候选，需先核查并确定抽样框，不可直接抽样。")
    require(sha256(ROOT / "results/data-audit/near-duplicate-candidates.jsonl")
            == near["candidate_file_sha256"], "近重复候选文件已变化。")
    documents = [json.loads(line) for line in eligible_path.read_text(encoding="utf-8").splitlines()]
    require(len(documents) == audit["eligible_documents"] and len(documents) >= 8500,
            "合格文档数量不足或与审计不一致。")
    require(all(row["reason"] == "eligible" and not row["exact_train_overlap"]
                and not row["engineering_hash_reserved"] for row in documents),
            "抽样框包含应排除文档。")
    manifest_path = ROOT / "snapshot/data/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(sha256(manifest_path) == audit["manifest_sha256"], "数据manifest已变化。")
    require(sha256(ROOT / "snapshot/data/valid.npy") == manifest["valid"]["sha256"],
            "验证数组已变化。")
    valid = np.load(ROOT / "snapshot/data/valid.npy", mmap_mode="r", allow_pickle=False)

    print("[2/4] 随机排列文档，为每篇均匀抽取一个合法目标位置", flush=True)
    rows = make_rows(documents, valid, int(manifest["eos_id"]))
    pilot, formal_pool = rows[:PILOT_N], rows[PILOT_N:]
    pilot_hashes = {row["document_hash"] for row in pilot}
    pool_hashes = {row["document_hash"] for row in formal_pool}
    require(len(pilot_hashes) == PILOT_N and len(pool_hashes) == len(formal_pool),
            "样本中出现重复文档。")
    require(not pilot_hashes & pool_hashes, "预实验与正式候选文档重叠。")
    require(len({row["document_id"] for row in rows}) == len(documents), "文档ID不唯一。")

    print("[3/4] 保存固定抽样清单（已有文件只核对，不覆盖）", flush=True)
    pilot_path = directory / "pilot-samples.csv"
    formal_path = directory / "formal-pool-samples.csv"
    write_once_or_verify(pilot_path, csv_bytes(pilot))
    write_once_or_verify(formal_path, csv_bytes(formal_pool))
    draft = {
        "status": "sampling_fixed_analysis_configuration_pending_pilot",
        "context_length": CONTEXT_LENGTH,
        "pilot_documents": PILOT_N,
        "formal_target_initial": 8000,
        "formal_suggested_cap": 15000,
        "formal_pool_documents": len(formal_pool),
        "rng": "numpy.random.Generator(PCG64)",
        "numpy_version": np.__version__,
        "document_seed": DOCUMENT_SEED,
        "position_seed": POSITION_SEED,
        "sampling": "uniform document permutation without replacement; uniform one target per document",
        "formal_selection_rule": "After pilot, freeze N; use first N rows of formal-pool-samples.csv without reordering.",
        "binning": "pilot confidence quintiles; ties and sparse-bin merges per experiment-plan.md",
        "bin_edges": None,
        "formal_n": None,
        "initial_batch_size": 8,
        "precision": "fp32; no autocast; TF32 disabled",
        "temperature": 1.0,
        "prediction": "argmax of raw-logit softmax, no top-k or top-p",
        "snapshot_model": "snapshot/model/last.pt",
        "snapshot_code": "snapshot/code",
        "pilot_manifest": "data/manifests/pilot-samples.csv",
        "formal_pool_manifest": "data/manifests/formal-pool-samples.csv",
        "hashes": {
            "eligible_manifest": eligible_hash,
            "pilot_manifest": sha256(pilot_path),
            "formal_pool_manifest": sha256(formal_path),
            "audit_summary": sha256(audit_path),
            "near_duplicate_summary": sha256(near_path),
            "data_manifest": sha256(manifest_path),
            "valid_array": manifest["valid"]["sha256"],
            "tokenizer": manifest["tokenizer_sha256"],
            "checkpoint": sha256(ROOT / "snapshot/model/last.pt"),
            "sampling_script": sha256(Path(__file__).resolve()),
        },
    }
    draft_path = ROOT / "configs/calibration-draft.json"
    write_once_or_verify(draft_path, (json.dumps(draft, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))

    print("[4/4] 抽样数量、位置合法性及阶段分离核验完成", flush=True)
    print(json.dumps({
        "eligible_documents": len(documents),
        "pilot_documents": len(pilot),
        "formal_pool_documents": len(formal_pool),
        "pilot_formal_overlap": len(pilot_hashes & pool_hashes),
        "context_length": CONTEXT_LENGTH,
        "one_target_per_document": True,
        "document_seed": DOCUMENT_SEED,
        "position_seed": POSITION_SEED,
        "formal_n_frozen": False,
    }, ensure_ascii=False, indent=2))
    print("步骤6完成：预实验与正式候选文档/位置清单已固定，尚未运行预测。")
    print(f"预实验清单：{pilot_path}")
    print(f"配置草案：{draft_path}")


if __name__ == "__main__":
    main()
