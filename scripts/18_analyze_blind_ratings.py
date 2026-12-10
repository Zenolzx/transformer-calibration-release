#!/usr/bin/env python3
"""汇总两轮隔离 AI 盲评（设计三：2 评审 × 3 套标准），并生成正式评分文件。

步骤：
1. 读取 60 篇 × 3 候选的标注模板，按 item_id 校验六个 scores.csv（行数、编号、行序、0/1）。
2. 回填模板，产出 model-{a,b}-{baseline,plot,child}-01.csv 六个正式评分文件。
3. 按标准计算两评审一致率、Cohen κ、首选 token 接受率、前三候选共识概率质量。
4. 按模型原始排名拆分接受率，检验首选是否比第二、第三候选更容易被接受。
5. 比较同一评审在三套标准下的 0→1、1→0 转移与接受率差，附精确 McNemar 检验。
6. 输出 blind-rating-summary.json、per-standard-agreement.csv、per-document-metrics.csv、
   acceptance-by-rank.csv、cross-standard-transitions.csv。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROUND_FILES = [
    ("model-a", "baseline", "model-a-baseline-01.csv"),
    ("model-a", "plot", "model-a-plot-01.csv"),
    ("model-a", "child", "model-a-child-01.csv"),
    ("model-b", "baseline", "model-b-baseline-01.csv"),
    ("model-b", "plot", "model-b-plot-01.csv"),
    ("model-b", "child", "model-b-child-01.csv"),
]
RULE_LABELS = {
    "baseline": "标准 A 基准合理性",
    "plot": "标准 B 情节连贯优先",
    "child": "标准 C 儿童语言优先",
}
RATERS = ("model-a", "model-b")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_template(path: Path) -> list[dict[str, str]]:
    rows = read_rows(path)
    required = {"item_id", "context", "candidate", "acceptable", "note"}
    missing = required - set(rows[0]) if rows else required
    if missing:
        raise SystemExit(f"{path} 缺少字段：{sorted(missing)}")
    if len(rows) != 180:
        raise SystemExit(f"{path} 应有 180 行，实际 {len(rows)}")
    ids = [row["item_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path} item_id 有重复")
    return rows


def load_scores(path: Path, expected_ids: list[str]) -> tuple[dict[str, int], dict[str, str]]:
    if not path.exists():
        raise SystemExit(f"缺少评分文件：{path}")
    rows = read_rows(path)
    if len(rows) != len(expected_ids):
        raise SystemExit(f"{path.name} 应有 {len(expected_ids)} 行，实际 {len(rows)}")
    if "item_id" not in rows[0] or "acceptable" not in rows[0]:
        raise SystemExit(f"{path.name} 必须包含 item_id、acceptable 两列，实际 {list(rows[0].keys())}")
    got = [row["item_id"] for row in rows]
    if got != expected_ids:
        mismatch = [(i, a, b) for i, (a, b) in enumerate(zip(got, expected_ids)) if a != b]
        raise SystemExit(f"{path.name} 编号或行序与模板不一致，首个差异 {mismatch[:3]}")
    scores: dict[str, int] = {}
    notes: dict[str, str] = {}
    for row in rows:
        raw = (row.get("acceptable") or "").strip()
        if raw not in {"0", "1"}:
            raise SystemExit(f"{path.name} {row['item_id']} acceptable={raw!r} 不是 0/1")
        scores[row["item_id"]] = int(raw)
        notes[row["item_id"]] = (row.get("note") or "").strip()
    return scores, notes


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def write_filled(template: list[dict[str, str]], scores: dict[str, int], notes: dict[str, str], out: Path) -> None:
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["item_id", "context", "candidate", "acceptable", "note"])
        writer.writeheader()
        for row in template:
            item_id = row["item_id"]
            writer.writerow(
                {
                    "item_id": item_id,
                    "context": row["context"],
                    "candidate": row["candidate"],
                    "acceptable": scores[item_id],
                    "note": notes.get(item_id, ""),
                }
            )


def cohens_kappa(pairs: list[tuple[int, int]]) -> tuple[float, float, float]:
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    kappa = (observed - chance) / (1 - chance) if chance < 1 else float("nan")
    return observed, chance, kappa


def mcnemar_exact(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(n01, n10) + 1))
    return min(1.0, 2 * tail / (2**n))


def mass_stats(masses: list[float]) -> dict[str, float]:
    return {
        "mean": sum(masses) / len(masses),
        "min": min(masses),
        "max": max(masses),
        "share_ge_0_9": sum(mass >= 0.9 for mass in masses) / len(masses),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=Path("results/supplement/annotation/rater-1.csv"))
    parser.add_argument("--key", type=Path, default=Path("results/supplement/annotation/analysis-key.csv"))
    parser.add_argument("--scores", type=Path, default=Path("results/supplement/annotation/ai-results/raw"))
    parser.add_argument("--out", type=Path, default=Path("results/supplement/annotation/ai-results"))
    args = parser.parse_args()

    template = load_template(args.template)
    item_ids = [row["item_id"] for row in template]
    docs: dict[str, list[str]] = {}
    for item_id in item_ids:
        docs.setdefault(item_id.split("-")[0], []).append(item_id)

    key_rows = read_rows(args.key)
    key_by_id = {row["item_id"]: row for row in key_rows}
    if len(key_by_id) != len(key_rows) or set(key_by_id) != set(item_ids):
        raise SystemExit("解盲映射与盲评题目编号不一致，或映射包含重复编号。")
    probabilities = {item_id: float(key_by_id[item_id]["probability"]) for item_id in item_ids}
    ranks = {item_id: int(key_by_id[item_id]["rank"]) for item_id in item_ids}
    group_of = {item_id: key_by_id[item_id]["confidence_group"] for item_id in item_ids}
    if len(docs) != 60 or any(len(ids) != 3 or {ranks[item_id] for item_id in ids} != {1, 2, 3}
                             for ids in docs.values()):
        raise SystemExit("每篇文档必须有三个候选，且排名恰为 1、2、3。")
    ranked_by_doc = [{ranks[item_id]: item_id for item_id in ids} for ids in docs.values()]

    scores: dict[tuple[str, str], dict[str, int]] = {}
    notes_all: dict[tuple[str, str], dict[str, str]] = {}
    hashes: dict[str, str] = {}
    args.out.mkdir(parents=True, exist_ok=True)
    for rater, rule, filename in ROUND_FILES:
        source = args.scores / filename
        values, notes = load_scores(source, item_ids)
        write_filled(template, values, notes, args.out / filename)
        scores[(rater, rule)] = values
        notes_all[(rater, rule)] = notes
        hashes[filename] = sha256_of(source)
        print(f"已校验并回填 {filename}：{sum(values.values())}/{len(values)} 判 1")

    summary: dict[str, object] = {"score_file_sha256": hashes, "standards": {}}

    for rule in RULE_LABELS:
        a = scores[("model-a", rule)]
        b = scores[("model-b", rule)]
        pairs = [(a[item_id], b[item_id]) for item_id in item_ids]
        observed, chance, kappa = cohens_kappa(pairs)
        both_masses = []
        union_masses = []
        for ids in docs.values():
            both_masses.append(sum(probabilities[i] for i in ids if a[i] and b[i]))
            union_masses.append(sum(probabilities[i] for i in ids if a[i] or b[i]))
        top1_ids = [item_id for item_id in item_ids if ranks[item_id] == 1]
        summary["standards"][rule] = {
            "rule_label": RULE_LABELS[rule],
            "n_items": len(item_ids),
            "accept_rate_model_a": sum(a.values()) / len(a),
            "accept_rate_model_b": sum(b.values()) / len(b),
            "observed_agreement": observed,
            "chance_agreement": chance,
            "cohens_kappa": kappa,
            "discordant_pairs": sum(1 for x, y in pairs if x != y),
            "both_accept_rate": sum(1 for i in item_ids if a[i] and b[i]) / len(item_ids),
            "both_top1_rate": sum(1 for i in top1_ids if a[i] and b[i]) / len(top1_ids),
            "top1_accept_rate_model_a": sum(a[i] for i in top1_ids) / len(top1_ids),
            "top1_accept_rate_model_b": sum(b[i] for i in top1_ids) / len(top1_ids),
            "consensus_mass_both_accept": mass_stats(both_masses),
            "consensus_mass_union": mass_stats(union_masses),
        }
        block = summary["standards"][rule]
        print(
            f"{rule:8s} 一致率 {observed:.3f}  κ={kappa:+.3f}  "
            f"共同接受 {block['both_accept_rate']:.3f}  共同接受首选 {block['both_top1_rate']:.3f}  "
            f"共同接受概率质量 {block['consensus_mass_both_accept']['mean']:.3f}  "
            f"并集概率质量 {block['consensus_mass_union']['mean']:.3f}"
        )

    rank_rows = []
    for rater in RATERS:
        base = scores[(rater, "baseline")]
        for rank in (1, 2, 3):
            ids = [item_id for item_id in item_ids if ranks[item_id] == rank]
            for rule in RULE_LABELS:
                values = scores[(rater, rule)]
                rank_rows.append(
                    {
                        "rater": rater,
                        "rule": rule,
                        "rank": rank,
                        "n": len(ids),
                        "accept_rate": sum(values[i] for i in ids) / len(ids),
                    }
                )
            print(f"{rater} 基准 排名{rank} 接受率 {rank_rows[-1]['accept_rate']:.3f}")

    rank_contrasts = {}
    rank1 = [items[1] for items in ranked_by_doc]
    for rater in RATERS:
        base = scores[(rater, "baseline")]
        for other_rank in (2, 3):
            other = [items[other_rank] for items in ranked_by_doc]
            n01 = sum(1 for x, y in zip(rank1, other) if base[x] and not base[y])
            n10 = sum(1 for x, y in zip(rank1, other) if not base[x] and base[y])
            key = f"rank1_vs_rank{other_rank}"
            rank_contrasts.setdefault(key, {})[rater] = {
                "rule": "baseline",
                "n_rank1_accept_only": n01,
                f"n_rank{other_rank}_accept_only": n10,
                "mcnemar_exact_p": mcnemar_exact(n01, n10),
            }
            print(f"{rater} 基准 rank1 vs rank{other_rank}：{n01} vs {n10}  p={mcnemar_exact(n01, n10):.4f}")
    summary["rank_contrasts"] = rank_contrasts

    with (args.out / "acceptance-by-rank.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rater", "rule", "rank", "n", "accept_rate"])
        writer.writeheader()
        for row in rank_rows:
            row["accept_rate"] = f"{row['accept_rate']:.6f}"
            writer.writerow(row)

    transitions = []
    for rater in RATERS:
        base = scores[(rater, "baseline")]
        for rule in ("plot", "child"):
            other = scores[(rater, rule)]
            n01 = sum(1 for item_id in item_ids if base[item_id] == 0 and other[item_id] == 1)
            n10 = sum(1 for item_id in item_ids if base[item_id] == 1 and other[item_id] == 0)
            transitions.append(
                {
                    "rater": rater,
                    "rule": rule,
                    "n_0_to_1": n01,
                    "n_1_to_0": n10,
                    "n_changed": n01 + n10,
                    "accept_rate_base": sum(base.values()) / len(base),
                    "accept_rate_other": sum(other.values()) / len(other),
                    "accept_rate_delta": (sum(other.values()) - sum(base.values())) / len(base),
                    "mcnemar_exact_p": mcnemar_exact(n01, n10),
                }
            )
            print(
                f"{rater} {rule:8s} 0→1 {n01:3d}  1→0 {n10:3d}  "
                f"Δ接受率 {transitions[-1]['accept_rate_delta']:+.3f}  p={transitions[-1]['mcnemar_exact_p']:.3f}"
            )
    summary["cross_standard"] = transitions

    candidates = {row["item_id"]: row["candidate"] for row in template}
    context_tail = {
        row["item_id"]: " ".join(row["context"][-180:].split()) for row in template
    }
    change_rows = []
    for rater in RATERS:
        base = scores[(rater, "baseline")]
        for rule in ("plot", "child"):
            other = scores[(rater, rule)]
            for item_id in item_ids:
                if base[item_id] == other[item_id]:
                    continue
                change_rows.append(
                    {
                        "rater": rater,
                        "rule": rule,
                        "item_id": item_id,
                        "baseline": base[item_id],
                        "strict": other[item_id],
                        "direction": "1->0" if base[item_id] else "0->1",
                        "candidate": candidates[item_id],
                        "context_tail": context_tail[item_id],
                        "baseline_note": notes_all[(rater, "baseline")][item_id],
                        "strict_note": notes_all[(rater, rule)][item_id],
                    }
                )
    with (args.out / "cross-standard-changes.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "rater",
                "rule",
                "item_id",
                "baseline",
                "strict",
                "direction",
                "candidate",
                "context_tail",
                "baseline_note",
                "strict_note",
            ],
        )
        writer.writeheader()
        writer.writerows(change_rows)
    print(f"跨标准改变判断 {len(change_rows)} 条，已写入 cross-standard-changes.csv")

    import random

    rng = random.Random(20261210)
    reps = 2000
    doc_keys = list(docs)

    def resample() -> list[str]:
        pick = [doc_keys[rng.randrange(len(doc_keys))] for _ in doc_keys]
        return [item for doc in pick for item in docs[doc]]

    def percentile(values: list[float]) -> tuple[float, float]:
        ordered = sorted(values)
        return ordered[int(0.025 * len(ordered))], ordered[min(len(ordered) - 1, int(0.975 * len(ordered)) - 1)]

    boot = {}
    for rule in RULE_LABELS:
        a, b = scores[("model-a", rule)], scores[("model-b", rule)]
        acc_obs, acc_kappa, acc_both = [], [], []
        for _ in range(reps):
            ids = resample()
            observed_boot, _, kappa_boot = cohens_kappa([(a[i], b[i]) for i in ids])
            acc_obs.append(observed_boot)
            acc_kappa.append(kappa_boot)
            acc_both.append(sum(1 for i in ids if a[i] and b[i]) / len(ids))
        boot[rule] = {
            "observed_agreement_ci": percentile(acc_obs),
            "cohens_kappa_ci": percentile(acc_kappa),
            "both_accept_rate_ci": percentile(acc_both),
        }
        print(
            f"{rule:8s} 按文档重抽 95% CI：一致率 [{boot[rule]['observed_agreement_ci'][0]:.3f}, "
            f"{boot[rule]['observed_agreement_ci'][1]:.3f}]  κ [{boot[rule]['cohens_kappa_ci'][0]:+.3f}, "
            f"{boot[rule]['cohens_kappa_ci'][1]:+.3f}]  共同接受 [{boot[rule]['both_accept_rate_ci'][0]:.3f}, "
            f"{boot[rule]['both_accept_rate_ci'][1]:.3f}]"
        )

    delta_boot = []
    for rater in RATERS:
        base = scores[(rater, "baseline")]
        for rule in ("plot", "child"):
            other = scores[(rater, rule)]
            deltas = []
            for _ in range(reps):
                ids = resample()
                deltas.append((sum(other[i] for i in ids) - sum(base[i] for i in ids)) / len(ids))
            low, high = percentile(deltas)
            delta_boot.append({"rater": rater, "rule": rule, "delta_ci_low": low, "delta_ci_high": high})
            print(f"{rater} {rule:8s} Δ接受率 95% CI [{low:+.3f}, {high:+.3f}]")
    summary["bootstrap"] = {"reps": reps, "seed": 20261210, "standards": boot, "delta": delta_boot}

    disagree_rows = []
    for item_id in item_ids:
        differs = [rule for rule in RULE_LABELS if scores[("model-a", rule)][item_id] != scores[("model-b", rule)][item_id]]
        if not differs:
            continue
        row = {"item_id": item_id}
        for rater in RATERS:
            for rule in RULE_LABELS:
                row[f"{rater}_{rule}"] = scores[(rater, rule)][item_id]
        row["differing_rules"] = "|".join(differs)
        for rater in RATERS:
            for rule in RULE_LABELS:
                row[f"{rater}_{rule}_note"] = notes_all[(rater, rule)][item_id]
        disagree_rows.append(row)
    if disagree_rows:
        with (args.out / "disagreements.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(disagree_rows[0].keys()))
            writer.writeheader()
            writer.writerows(disagree_rows)
        print(f"跨评审分歧项 {len(disagree_rows)} 条，已写入 disagreements.csv")

    sum3 = []
    by_group: dict[str, list[float]] = {}
    for ids in docs.values():
        total = sum(probabilities[i] for i in ids)
        sum3.append(total)
        by_group.setdefault(group_of[ids[0]], []).append(total)
    summary["probability_mass_diagnostics"] = {
        "mean_top3_probability_sum": sum(sum3) / len(sum3),
        "share_top3_sum_ge_0_9": sum(total >= 0.9 for total in sum3) / len(sum3),
        "mean_top3_sum_by_group": {group: sum(v) / len(v) for group, v in sorted(by_group.items())},
        "mean_top1_probability": sum(probabilities[i] for i in item_ids if ranks[i] == 1)
        / sum(1 for i in item_ids if ranks[i] == 1),
    }
    print(
        f"三候选概率合计均值 {summary['probability_mass_diagnostics']['mean_top3_probability_sum']:.3f}，"
        f"首选概率均值 {summary['probability_mass_diagnostics']['mean_top1_probability']:.3f}"
    )

    mass_by_group: dict[str, dict[str, list[float]]] = {}
    for ids in docs.values():
        group = group_of[ids[0]]
        bucket = mass_by_group.setdefault(group, {"top3_sum": [], **{f"{rule}_both": [] for rule in RULE_LABELS}})
        bucket["top3_sum"].append(sum(probabilities[i] for i in ids))
        for rule in RULE_LABELS:
            a, b = scores[("model-a", rule)], scores[("model-b", rule)]
            bucket[f"{rule}_both"].append(sum(probabilities[i] for i in ids if a[i] and b[i]))
    summary["mass_by_group"] = {
        group: {key: sum(values) / len(values) for key, values in bucket.items()}
        for group, bucket in sorted(mass_by_group.items())
    }
    for group, values in summary["mass_by_group"].items():
        print(
            f"组{group} 三候选概率合计 {values['top3_sum']:.3f}  共同接受质量 "
            f"baseline {values['baseline_both']:.3f}  plot {values['plot_both']:.3f}  child {values['child_both']:.3f}"
        )

    per_document = []
    for doc, ids in docs.items():
        top1_id = next(item_id for item_id in ids if ranks[item_id] == 1)
        row = {
            "document_id": doc,
            "confidence_group": group_of[ids[0]],
            "n_candidates": len(ids),
            "p_top1": probabilities[top1_id],
            "p_sum_top3": sum(probabilities[item_id] for item_id in ids),
        }
        for rater, rule in scores:
            row[f"{rater}_{rule}_accept"] = sum(scores[(rater, rule)][i] for i in ids) / len(ids)
        for rule in RULE_LABELS:
            a = scores[("model-a", rule)]
            b = scores[("model-b", rule)]
            row[f"{rule}_both_accept_mass"] = sum(probabilities[i] for i in ids if a[i] and b[i])
            row[f"{rule}_union_mass"] = sum(probabilities[i] for i in ids if a[i] or b[i])
        per_document.append(row)

    with (args.out / "per-document-metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_document[0].keys()))
        writer.writeheader()
        for row in per_document:
            writer.writerow({key: (f"{value:.6f}" if isinstance(value, float) else value) for key, value in row.items()})

    with (args.out / "per-standard-agreement.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "rule",
                "rule_label",
                "n_items",
                "accept_rate_model_a",
                "accept_rate_model_b",
                "observed_agreement",
                "chance_agreement",
                "cohens_kappa",
                "discordant_pairs",
                "both_accept_rate",
                "both_top1_rate",
                "consensus_mass_both_accept_mean",
                "consensus_mass_both_accept_min",
                "consensus_mass_both_accept_max",
                "consensus_mass_union_mean",
                "consensus_mass_union_share_ge_0_9",
            ]
        )
        for rule, block in summary["standards"].items():
            both = block["consensus_mass_both_accept"]
            union = block["consensus_mass_union"]
            writer.writerow(
                [
                    rule,
                    block["rule_label"],
                    block["n_items"],
                    f"{block['accept_rate_model_a']:.6f}",
                    f"{block['accept_rate_model_b']:.6f}",
                    f"{block['observed_agreement']:.6f}",
                    f"{block['chance_agreement']:.6f}",
                    f"{block['cohens_kappa']:.6f}",
                    block["discordant_pairs"],
                    f"{block['both_accept_rate']:.6f}",
                    f"{block['both_top1_rate']:.6f}",
                    f"{both['mean']:.6f}",
                    f"{both['min']:.6f}",
                    f"{both['max']:.6f}",
                    f"{union['mean']:.6f}",
                    f"{union['share_ge_0_9']:.6f}",
                ]
            )

    with (args.out / "cross-standard-transitions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(transitions[0].keys()))
        writer.writeheader()
        for row in transitions:
            writer.writerow({key: (f"{value:.6f}" if isinstance(value, float) else value) for key, value in row.items()})

    summary["interpretation_limits"] = [
        "两个评审是同一模型的两个隔离会话，跨评审一致率只反映同模型重复性，不能当作跨模型一致性证据。",
        "每篇文档仅抽 3 个候选、60 篇共 180 项，κ 的标准误较大，结论应避免细分组比较。",
        "标准 B、C 都建立在标准 A 之上，三套标准之间不是相互独立的评分。",
        "共识概率质量以模型自身的前三候选概率加权，候选集只含前三项，合计概率不必等于 1。",
    ]
    summary["design"] = "设计三：两个隔离 AI 评审 × 基准合理性/情节连贯优先/儿童语言优先三套标准"
    with (args.out / "blind-rating-summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"\n已写出 {args.out}/blind-rating-summary.json 等 5 个分析文件")
    return 0


if __name__ == "__main__":
    sys.exit(main())
