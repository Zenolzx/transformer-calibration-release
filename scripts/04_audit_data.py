"""只读审计训练/验证数据，建立文档级抽样框；不运行模型预测。"""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "snapshot/code"))

import numpy as np
from tokenizer_lab_code.storage import load_model

EOT = "<|endoftext|>"
LENGTH = 128


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def document_hash(text: str) -> str:
    return hashlib.sha256(normalized(text).encode("utf-8")).hexdigest()


def verify_split(split: str, raw_path: Path, manifest: dict, tokenizer):
    array_path = ROOT / "snapshot/data" / f"{split}.npy"
    require(sha256(raw_path) == manifest[split]["source_sha256"],
            f"{split}原始文本哈希与manifest不符。")
    require(sha256(array_path) == manifest[split]["sha256"],
            f"{split}数组哈希与manifest不符。")
    array = np.load(array_path, mmap_mode="r", allow_pickle=False)
    require(array.ndim == 1 and len(array) == manifest[split]["tokens"],
            f"{split}数组形状或token数错误。")
    require(str(array.dtype) == manifest[split]["dtype"], f"{split}数组dtype错误。")
    require(int(array.min()) >= 0 and int(array.max()) < manifest["vocab_size"],
            f"{split}含非法token ID。")
    raw = raw_path.read_text(encoding="utf-8")
    pieces = raw.split(EOT)
    eos = np.flatnonzero(array == manifest["eos_id"])
    require(len(pieces) == len(eos) + 1, f"{split}原文与数组文档边界数不一致。")
    starts = np.r_[0, eos + 1]
    ends = np.r_[eos, len(array)]
    # 对所有片段核对可逆字节解码；不以replace方式掩盖坏UTF-8。
    for index, (start, end, text) in enumerate(zip(starts, ends, pieces)):
        decoded = b"".join(tokenizer.vocab[int(i)] for i in array[int(start):int(end)])
        require(decoded == text.encode("utf-8"),
                f"{split}第{index}个片段解码与原文不一致。")
    return array, pieces, starts, ends, len(eos)


def main() -> None:
    require(Path(sys.prefix) == Path("/home/liuzhexi/.venvs/prob-stat-calibration"),
            "请用本实验独立Python环境运行。")
    manifest_path = ROOT / "snapshot/data/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(sha256(ROOT / "snapshot/data/tokenizer.json") == manifest["tokenizer_sha256"],
            "分词器哈希不匹配。")
    tokenizer = load_model(ROOT / "snapshot/data/tokenizer.json")
    require(tokenizer.vocab[manifest["eos_id"]] == EOT.encode(), "EOS不匹配。")
    smoke_path = ROOT / "results/smoke/reserved-documents.json"
    reserved = json.loads(smoke_path.read_text(encoding="utf-8"))
    require(reserved["valid_array_sha256"] == manifest["valid"]["sha256"],
            "工程检查记录不是当前验证集。")

    print("[1/5] 检查训练子集文件、token数组及全文可逆解码", flush=True)
    _, train_pieces, _, _, train_eos_count = verify_split(
        "train", ROOT / "snapshot/raw/train-m4-subset.txt", manifest, tokenizer)
    # 连首尾可能截断的训练片段也纳入精确交集排除，不据此宣称无部分重叠。
    train_hashes = Counter(document_hash(text) for text in train_pieces if normalized(text))

    print("[2/5] 检查验证文件、边界及全文可逆解码", flush=True)
    valid, pieces, starts, ends, eos_count = verify_split(
        "valid", ROOT / "snapshot/raw/TinyStoriesV2-GPT4-valid.txt", manifest, tokenizer)
    reserved_offsets = {(int(row["document_token_start"]),
                         int(row["document_token_end_exclusive"]))
                        for row in reserved["documents"]}
    offset_to_index = {(int(start), int(end)): index
                       for index, (start, end) in enumerate(zip(starts, ends))}
    require(reserved_offsets <= offset_to_index.keys(), "工程检查文档offset找不到。")
    reserved_hashes = {document_hash(pieces[offset_to_index[offset]])
                       for offset in reserved_offsets}

    print("[3/5] 排除首尾、重复、训练交集、工程样例和短文档", flush=True)
    seen = {}
    rows, eligible = [], []
    for index, (text, start, end) in enumerate(zip(pieces, starts, ends)):
        start, end = int(start), int(end)
        content = normalized(text)
        digest = document_hash(text)
        token_count = end - start
        complete = 0 < index < eos_count
        prior_index = seen.get(digest) if content and complete else None
        if content and complete and prior_index is None:
            seen[digest] = index
        overlap = digest in train_hashes if content else False
        engineering = digest in reserved_hashes
        # 顺序排除计数，各行只有一个主原因；独立flags另列，便于核查重叠原因。
        if not content:
            reason = "empty"
        elif not complete:
            reason = "boundary_fragment"
        elif prior_index is not None:
            reason = "duplicate_within_valid"
        elif overlap:
            reason = "exact_overlap_with_train_subset"
        elif engineering:
            reason = "reserved_engineering_example"
        elif token_count < LENGTH + 1:
            reason = "shorter_than_129_tokens"
        else:
            reason = "eligible"
        row = {
            "document_id": f"valid-{index:05d}-{digest[:12]}",
            "document_hash": digest,
            "fragment_index": index,
            "document_token_start": start,
            "document_token_end_exclusive": end,
            "token_count": token_count,
            "complete_between_eos": int(complete),
            "duplicate_of_fragment": prior_index if prior_index is not None else "",
            "exact_train_overlap": int(overlap),
            "engineering_hash_reserved": int(engineering),
            "reason": reason,
        }
        rows.append(row)
        if reason == "eligible":
            eligible.append(row)
    require(len(eligible) > 500, "合格文档不足以进行计划中的500篇预实验。")
    require(len({row["document_hash"] for row in eligible}) == len(eligible),
            "合格清单仍有重复文档。")
    require(not any(row["exact_train_overlap"] or row["engineering_hash_reserved"]
                    for row in eligible), "合格清单含训练交集或工程样例。")

    print("[4/5] 对20篇均匀分布的合格文档重新编码核对token位置", flush=True)
    check_indices = np.linspace(0, len(eligible) - 1, 20, dtype=int)
    boundary_checks = []
    for selected in check_indices:
        row = eligible[int(selected)]
        index = row["fragment_index"]
        text = pieces[index]
        encoded = tokenizer.encode(text)
        expected = valid[row["document_token_start"]:row["document_token_end_exclusive"]]
        require(np.array_equal(np.asarray(encoded, dtype=np.int64), expected),
                f"重新编码不匹配：{row['document_id']}")
        boundary_checks.append({
            "document_id": row["document_id"],
            "token_count": row["token_count"],
            "reencoded_tokens_match": True,
            "text_head": normalized(text)[:160],
            "text_tail": normalized(text)[-100:],
        })

    print("[5/5] 写入审计表和合格文档抽样框", flush=True)
    output = ROOT / "data/manifests"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "document-audit.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    eligible_path = output / "eligible-documents.jsonl"
    with eligible_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in eligible:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output / "boundary-checks.json").write_text(
        json.dumps(boundary_checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    exclusions = Counter(row["reason"] for row in rows)
    summary = {
        "status": "exact_match_audit_passed",
        "checked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "script_sha256": sha256(Path(__file__).resolve()),
        "manifest_sha256": sha256(manifest_path),
        "valid_array_sha256": manifest["valid"]["sha256"],
        "train_array_sha256": manifest["train"]["sha256"],
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "engineering_reservation_sha256": sha256(smoke_path),
        "eligible_manifest_sha256": sha256(eligible_path),
        "normalization": "normalize CRLF/CR to LF; strip leading/trailing whitespace; preserve case/punctuation",
        "context_length": LENGTH,
        "valid_fragment_count": len(rows),
        "valid_nonempty_fragment_count": sum(bool(normalized(t)) for t in pieces),
        "train_nonempty_fragments": sum(train_hashes.values()),
        "train_unique_normalized_fragments": len(train_hashes),
        "train_eos_count": train_eos_count,
        "sequential_counts": dict(exclusions),
        "complete_valid_fragments_with_exact_train_overlap": sum(
            row["exact_train_overlap"] for row in rows if row["complete_between_eos"]),
        "eligible_documents": len(eligible),
        "can_support_500_pilot_plus_8000_formal": len(eligible) >= 8500,
        "eligible_token_length_quantiles": {
            str(q): float(np.quantile([row["token_count"] for row in eligible], q))
            for q in (0, .25, .5, .75, 1)
        },
        "full_decode_matches_raw_train_and_valid": True,
        "reencoding_checks_passed": len(boundary_checks),
        "limitations": [
            "Exact normalized whole-document overlap checked only against actual training subset.",
            "Near duplicates, shared templates, partial overlap and source dependence are not ruled out.",
            "Whether validation data influenced historical model selection remains to be documented.",
            "Length filter and conservative boundary exclusions restrict the target story population.",
        ],
    }
    (output / "audit-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sequential_counts": dict(exclusions),
                      "eligible_documents": len(eligible),
                      "can_support_500_pilot_plus_8000_formal": len(eligible) >= 8500,
                      "reencoding_checks_passed": len(boundary_checks)},
                     ensure_ascii=False, indent=2))
    print("步骤4完成：文件身份、文档边界、精确去重及训练子集交集检查通过。")
    print("注意：精确去重不等于排除近重复或证明故事相互独立。")
    print(f"审计摘要：{output / 'audit-summary.json'}")


if __name__ == "__main__":
    main()
