"""按词5-gram集合Jaccard>=0.8筛查近重复候选；不改抽样框、不运行模型。"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def shingles(text: str) -> set[str]:
    words = WORD.findall(text.lower())
    return {"\x1f".join(words[i:i + 5]) for i in range(len(words) - 4)}


def find_pairs(features: list[set[int]], splits: list[str]):
    """全局词频顺序的前缀过滤；最终精确交集检验，不做随机候选采样。"""
    frequencies = Counter(feature for values in features for feature in values)
    index = defaultdict(list)
    verified = 0
    flagged = []
    for right, values in enumerate(features):
        n = len(values)
        if n == 0:
            continue
        # J>=4/5的文档必有相交前缀；前缀长 n-ceil(4n/5)+1。
        ordered = sorted(values, key=lambda value: (frequencies[value], value))
        prefix = ordered[:n - (4 * n + 4) // 5 + 1]
        if splits[right] == "valid":
            candidates = {left for feature in prefix for left in index[feature]}
            for left in sorted(candidates):
                m = len(features[left])
                if 5 * min(m, n) < 4 * max(m, n):
                    continue
                verified += 1
                if verified > 2_000_000:
                    raise RuntimeError("候选比较超过200万，已停止；请反馈，不会静默跳过候选。")
                intersection = len(values & features[left])
                union = n + m - intersection
                if 5 * intersection >= 4 * union:
                    flagged.append((left, right, intersection, union))
                    if len(flagged) > 10_000:
                        raise RuntimeError("近重复候选超过1万对，需调整审计策略，请反馈。")
        for feature in prefix:
            index[feature].append(right)
    return flagged, verified


def main() -> None:
    require(Path(sys.prefix) == Path("/home/liuzhexi/.venvs/prob-stat-calibration"),
            "请用本实验独立Python环境运行。")
    directory = ROOT / "data/manifests"
    audit_path = directory / "audit-summary.json"
    eligible_path = directory / "eligible-documents.jsonl"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    require(sha256(eligible_path) == audit["eligible_manifest_sha256"], "合格文档清单已变化。")
    manifest = json.loads((ROOT / "snapshot/data/manifest.json").read_text(encoding="utf-8"))
    raw_train = ROOT / "snapshot/raw/train-m4-subset.txt"
    raw_valid = ROOT / "snapshot/raw/TinyStoriesV2-GPT4-valid.txt"
    require(sha256(raw_train) == manifest["train"]["source_sha256"], "训练子集原文已变化。")
    require(sha256(raw_valid) == manifest["valid"]["source_sha256"], "验证原文已变化。")

    print("[1/4] 读取训练子集和合格验证故事", flush=True)
    documents = []
    for fragment, text in enumerate(raw_train.read_text(encoding="utf-8").split("<|endoftext|>")):
        if text.strip():
            documents.append({"split": "train", "document_id": f"train-{fragment:05d}",
                              "fragment_index": fragment, "text": text.strip()})
    valid_texts = raw_valid.read_text(encoding="utf-8").split("<|endoftext|>")
    for line in eligible_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        documents.append({"split": "valid", "document_id": row["document_id"],
                          "fragment_index": row["fragment_index"],
                          "text": valid_texts[row["fragment_index"]].strip()})

    print("[2/4] 建立连续5词片段集合（忽略大小写和分隔标点）", flush=True)
    vocabulary = {}
    features = []
    for number, document in enumerate(documents, start=1):
        feature_ids = set()
        for feature in sorted(shingles(document["text"])):
            if feature not in vocabulary:
                vocabulary[feature] = len(vocabulary)
            feature_ids.add(vocabulary[feature])
        features.append(feature_ids)
        if number % 10_000 == 0:
            print(f"  已处理 {number}/{len(documents)} 篇", flush=True)
    del vocabulary

    print("[3/4] 前缀过滤并精确计算候选Jaccard相似度", flush=True)
    pairs, verified = find_pairs(features, [document["split"] for document in documents])
    output = ROOT / "results/data-audit"
    output.mkdir(parents=True, exist_ok=True)
    pair_path = output / "near-duplicate-candidates.jsonl"
    counts = Counter()
    touched_valid = set()
    with pair_path.open("w", encoding="utf-8", newline="\n") as stream:
        for left, right, intersection, union in pairs:
            relation = "train_valid" if documents[left]["split"] == "train" else "valid_valid"
            counts[relation] += 1
            touched_valid.add(documents[right]["document_id"])
            if relation == "valid_valid":
                touched_valid.add(documents[left]["document_id"])
            stream.write(json.dumps({
                "relation": relation,
                "jaccard": intersection / union,
                "intersection_size": intersection,
                "union_size": union,
                "left": documents[left],
                "right": documents[right],
            }, ensure_ascii=False) + "\n")

    print("[4/4] 保存筛查摘要；暂不删除任何文档", flush=True)
    summary = {
        "status": "candidate_screen_complete_pending_review",
        "checked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "script_sha256": sha256(Path(__file__).resolve()),
        "eligible_manifest_sha256": sha256(eligible_path),
        "exact_audit_summary_sha256": sha256(audit_path),
        "candidate_file_sha256": sha256(pair_path),
        "method": "word 5-gram set Jaccard >= 4/5; global-frequency prefix join; exact intersection verification",
        "normalization": "Unicode word regex, lowercase; punctuation separates words; no stemming or name replacement",
        "eligible_valid_documents": audit["eligible_documents"],
        "training_fragments": sum(document["split"] == "train" for document in documents),
        "documents_without_5grams": sum(not values for values in features),
        "pairs_exactly_compared_after_prefix_and_length_filter": verified,
        "train_valid_candidate_pairs": counts["train_valid"],
        "valid_valid_candidate_pairs": counts["valid_valid"],
        "valid_documents_in_candidates": len(touched_valid),
        "sampling_frame_modified": False,
        "limitations": [
            "Coverage is for the chosen lexical 5-gram Jaccard threshold, not semantic or template similarity.",
            "Partial overlap and shared generation sources may remain; independence is not proven.",
            "Candidate texts require review before exclusions or clustering are finalized.",
        ],
    }
    (output / "near-duplicate-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in (
        "eligible_valid_documents", "training_fragments",
        "train_valid_candidate_pairs", "valid_valid_candidate_pairs",
        "valid_documents_in_candidates", "sampling_frame_modified")},
        ensure_ascii=False, indent=2))
    print("步骤5完成：近重复候选筛查结束，抽样框未修改。")
    print(f"筛查摘要：{output / 'near-duplicate-summary.json'}")


if __name__ == "__main__":
    main()
