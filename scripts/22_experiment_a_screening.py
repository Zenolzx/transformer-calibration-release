"""Prepare, predict, and analyze the experiment A passage-screening comparison."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import functools
import hashlib
import mmap
from pathlib import Path
import runpy
import sys

sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
OLD_SCRIPT = SCRIPTS / "19_group5_replication.py"
MEASURE_SCRIPT = SCRIPTS / "14_compare_checkpoints.py"
PILOT_SCRIPT = SCRIPTS / "07_run_pilot.py"
OLD = runpy.run_path(str(OLD_SCRIPT))
read_json, write_json, sha, require = (OLD[key] for key in ("read_json", "write_json", "sha", "require"))
OUT = ROOT / "results/experiment-a-screening"
CONFIG = ROOT / "configs/experiment-a-screening.json"
OLD_CONFIG, BASE = OLD["RULE_FILE"], OLD["BASE_FILE"]
OLD_OUT, DATA, RAW = OLD["OUT"], OLD["DATA"], OLD["RAW"]
LAYERS = ("clear", "flagged")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, fields, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def decode(raw):
    return raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def load_tokenizer():
    sys.path.insert(0, str(ROOT / "snapshot/code"))
    from tokenizer_lab_code.storage import load_model
    tokenizer = load_model(DATA / "tokenizer.json")
    tokenizer.encode_pretoken = functools.lru_cache(maxsize=100000)(tokenizer.encode_pretoken)
    return tokenizer


def prepare(config, old_rule, base):
    require(not (OUT / "sample-manifest.json").exists(), "样本已冻结，请运行 infer。")
    previous_seal = read_json(OLD_OUT / "sample-manifest.json")
    old_sample = OLD_OUT / "sample.csv"
    require(sha(old_sample) == previous_seal["sample_sha256"], "既有五万篇清单校验失败。")
    previous = {row["document_hash"] for row in read_rows(old_sample)}
    training_passages, evaluation_passages = set(), set()
    nwords = old_rule["partial_overlap_words"]
    word_pattern, passages, text_hash = (OLD[key] for key in ("WORD", "passages", "text_hash"))
    reference_paths = [old_sample, OLD_OUT / "sample-manifest.json"]
    print("正在建立原参考语料的全文与片段索引。", flush=True)
    for source, index, stories in OLD["previous_materials"]():
        index_files = [source] if index is None else [source, index]
        for path in index_files:
            require(sha(path) == previous_seal["reference_sha256"][path.relative_to(ROOT).as_posix()],
                    f"既有参考语料校验失败：{path}")
        reference_paths.extend(index_files)
        fingerprints = training_passages if source.name == "train-m4-subset.txt" else evaluation_passages
        for text in stories:
            if text.strip():
                previous.add(text_hash(text))
                fingerprints.update(passages(word_pattern.findall(text.casefold()), nwords))

    source_path = Path(old_rule["source"])
    shortlist, source = OLD["candidates"](source_path, RAW / "train-m4-subset.txt", config)
    require(source["source_sha256"] == previous_seal["source_sha256"], "V2 来源文件校验失败。")
    print(f"已扫描未用后缀，候选池 {len(shortlist):,} 篇。", flush=True)
    tokenizer = load_tokenizer()
    rng = np.random.default_rng(config["position_seed"])
    limit = config["documents_per_layer"]
    length = base["context_length"]
    eos = read_json(DATA / "manifest.json")["eos_id"]
    contexts = np.empty((2 * limit, length), dtype=np.uint16)
    targets = np.empty(2 * limit, dtype=np.uint16)
    retained, seen, counts, exclusions = [], set(), Counter(), Counter()
    for checked, (_, offset, raw) in enumerate(shortlist, 1):
        text = decode(raw)
        digest = text_hash(text)
        if digest in previous or digest in seen:
            reason = "previous_exact_document" if digest in previous else "new_exact_document"
            exclusions[reason] += 1
            continue
        seen.add(digest)
        words = word_pattern.findall(text.casefold())
        training_hit = evaluation_hit = False
        for piece in passages(words, nwords):
            training_hit = training_hit or piece in training_passages
            evaluation_hit = evaluation_hit or piece in evaluation_passages
            if training_hit and evaluation_hit:
                break
        layer = "flagged" if training_hit or evaluation_hit else "clear"
        encoded = tokenizer.encode(text)
        if len(encoded) < old_rule["minimum_document_tokens"]:
            exclusions["too_short"] += 1
            continue
        if counts[layer] == limit:
            exclusions[f"{layer}_after_quota"] += 1
            continue
        position = int(rng.integers(length, len(encoded)))
        window = encoded[position - length:position + 1]
        require(len(window) == length + 1 and eos not in window, "目标窗口含有 EOS。")
        contexts[len(retained)], targets[len(retained)] = window[:-1], window[-1]
        prefix = source["excluded_train_prefix_bytes"]
        quarter = min(4, 1 + 4 * (offset - prefix) // (source["source_bytes"] - prefix))
        opening = " ".join(words[:old_rule["opening_proxy_words"]])
        retained.append({
            "document_hash": digest, "source_byte_offset": offset, "source_quarter": quarter,
            "token_count": len(encoded), "target_position": position, "target_token_id": window[-1],
            "layer": layer, "training_passage_match": int(training_hit),
            "evaluation_passage_match": int(evaluation_hit),
            "opening_proxy": hashlib.sha256(opening.encode()).hexdigest(),
        })
        counts[layer] += 1
        if len(retained) % 10000 == 0:
            print(f"已抽取 {len(retained):,} 篇，分层计数 {dict(counts)}。", flush=True)
        if len(retained) == 2 * limit:
            break
    require(len(retained) == 2 * limit, f"候选池不足，各层计数：{dict(counts)}。")

    # Independently reread selected source windows before sealing the sample.
    with source_path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as corpus:
        for layer in LAYERS:
            indices = [i for i, row in enumerate(retained) if row["layer"] == layer]
            for i in np.linspace(0, len(indices) - 1, min(20, len(indices)), dtype=int):
                idx = indices[i]
                row = retained[idx]
                start, pos = row["source_byte_offset"], row["target_position"]
                stop = corpus.find(OLD["EOS"], start)
                require(stop > start, "回读故事未找到 EOS。")
                text = decode(corpus[start:stop])
                encoded = tokenizer.encode(text)
                require(text_hash(text) == row["document_hash"] and len(encoded) == row["token_count"]
                        and encoded[pos] == targets[idx]
                        and np.array_equal(encoded[pos - length:pos], contexts[idx]), "回读窗口与清单不符。")
    sample, features = OUT / "sample.csv", OUT / "windows.npz"
    write_rows(sample, retained[0], retained)
    np.savez(features, contexts=contexts, targets=targets)
    inputs = [CONFIG, OLD_CONFIG, BASE, OLD_SCRIPT, MEASURE_SCRIPT, PILOT_SCRIPT,
              Path(__file__).resolve(), sample, features, *reference_paths]
    write_json(OUT / "sample-manifest.json", {
        **source, "documents_by_layer": dict(counts), "candidates_checked": checked,
        "candidate_pool": len(shortlist), "exclusions": dict(exclusions),
        "window_checks": 2 * min(20, limit),
        "inputs_sha256": {path.relative_to(ROOT).as_posix(): sha(path) for path in inputs},
        "checkpoint_sha256": base["hashes"]["checkpoint"], "created_at": datetime.now(timezone.utc).isoformat(),
    })
    print(f"样本已冻结，各层 {dict(counts)}。可开始推断。", flush=True)


def sealed_sample(config):
    seal = read_json(OUT / "sample-manifest.json")
    for filename, digest in seal["inputs_sha256"].items():
        require(sha(ROOT / filename) == digest, f"冻结文件已变化：{filename}")
    rows = read_rows(OUT / "sample.csv")
    require(len(rows) == len({row["document_hash"] for row in rows})
            == len({row["source_byte_offset"] for row in rows}) == 2 * config["documents_per_layer"]
            and Counter(row["layer"] for row in rows)
            == dict.fromkeys(LAYERS, config["documents_per_layer"]), "名单人数、分层或唯一性校验失败。")
    return rows


def infer(config, base):
    pred_file = OUT / "predictions.csv"
    require(not pred_file.exists(), "预测已保存，请运行 analyze。")
    rows = sealed_sample(config)
    with np.load(OUT / "windows.npz", allow_pickle=False) as features:
        contexts, targets = features["contexts"], features["targets"]
    require(contexts.shape == (len(rows), base["context_length"])
            and np.array_equal(targets, [int(row["target_token_id"]) for row in rows]), "窗口与清单不一致。")
    sys.path.insert(0, str(ROOT / "snapshot/code"))
    import torch
    from training_lab_code.checkpoint import read_checkpoint
    from transformer_lab_code.model import TransformerLM
    require(torch.cuda.is_available(), "CUDA 不可用。")
    require(runpy.run_path(str(PILOT_SCRIPT))["code_digest"]() == base["hashes"]["snapshot_python_code"],
            "模型代码与原评估版本不同。")
    measure = runpy.run_path(str(MEASURE_SCRIPT))["measure"]
    checkpoint = read_checkpoint(ROOT / base["snapshot_model"])
    model_config = read_json(ROOT / "snapshot/model/config.json")
    require(checkpoint["iteration"] == 500 and checkpoint["extra"]["config"] == model_config, "权重配置异常。")
    model = TransformerLM(**model_config["model"])
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model.to("cuda").eval()

    def predict_rows():
        for start in range(0, len(rows), 5000):
            stop = min(start + 5000, len(rows))
            predict, confidence, correct = measure(
                model, contexts[start:stop].astype(np.int64), targets[start:stop],
                config["batch_size"], model_config["model"]["vocab_size"])
            for row, p, c, y in zip(rows[start:stop], predict, confidence, correct, strict=True):
                yield {**row, "predicted_token_id": p, "confidence": c, "correct": y}
            print(f"已推断 {stop:,}/{len(rows):,} 篇。", flush=True)

    write_rows(pred_file, [*rows[0], "predicted_token_id", "confidence", "correct"], predict_rows())


def bootstrap(openings, flagged, errors, config):
    _, cluster = np.unique(openings, return_inverse=True)
    nclusters = int(cluster.max()) + 1
    counts = np.array([np.bincount(cluster[flagged == flag], minlength=nclusters) for flag in (False, True)])
    totals = np.array([np.bincount(cluster[flagged == flag], weights=errors[flagged == flag],
                                   minlength=nclusters) for flag in (False, True)])
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = np.empty((config["bootstrap_repeats"], 3))
    for i in range(len(draws)):
        indices = rng.integers(nclusters, size=nclusters)
        sizes = counts[:, indices].sum(axis=1)
        require((sizes > 0).all(), "整簇重抽出现空层，当前数据无法支持该区间。")
        clear, hit = totals[:, indices].sum(axis=1) / sizes
        draws[i] = clear, hit, hit - clear
    tail = config["family_alpha"] / 4
    return np.quantile(draws, [tail, 1 - tail], axis=0).T.tolist(), counts


def analyze(config, base):
    rows = sealed_sample(config)
    pred_file = OUT / "predictions.csv"
    predictions = read_rows(pred_file)
    confidences, correct = [], []
    for sample, pred in zip(rows, predictions, strict=True):
        require(all(pred[key] == value for key, value in sample.items()), "预测与清单未逐行对齐。")
        confidence = float(pred["confidence"])
        hit = int(pred["correct"])
        require(0 <= confidence <= 1 and hit == int(pred["predicted_token_id"] == pred["target_token_id"]),
                "置信度或命中标签校验失败。")
        confidences.append(confidence)
        correct.append(hit)
    c, y = np.array(confidences), np.array(correct)
    threshold = base["bin_edges"][-2]
    group5 = c >= threshold
    flagged = np.array([r["layer"] == "flagged" for r in rows])
    groups = [group5 & ~flagged, group5 & flagged]
    require(all(mask.sum() >= 2 for mask in groups), "某层的第5组不足两篇。")
    openings = np.array([r["opening_proxy"] for r in rows])
    intervals, clusters = bootstrap(openings[group5], flagged[group5], (y - c)[group5], config)
    quarters = np.array([int(r["source_quarter"]) for r in rows])
    matches = np.array([int(r["training_passage_match"]) for r in rows])
    lengths = np.array([int(r["token_count"]) for r in rows])

    def describe(mask):
        return OLD["stats"](c[mask], y[mask]) if mask.sum() >= 2 else {"n": int(mask.sum())}

    by_layer = {}
    for idx, (label, mask) in enumerate(zip(LAYERS, groups, strict=True)):
        layer = flagged == bool(idx)
        by_layer[label] = {
            **describe(mask), "documents": int(layer.sum()), "group5_fraction": float(mask.sum() / layer.sum()),
            "cluster_count": int(np.count_nonzero(clusters[idx])), "largest_cluster": int(clusters[idx].max()),
            "length_quartiles": np.quantile(lengths[layer], [.25, .5, .75]).tolist(),
            "documents_by_quarter": dict(Counter(quarters[layer].astype(str))),
            "group5_by_quarter": {str(q): describe(mask & (quarters == q)) for q in range(1, 5)},
        }
    standard_error = np.sqrt(sum(layer["sd"] ** 2 / layer["n"] for layer in by_layer.values()))
    difference = by_layer["flagged"]["bias"] - by_layer["clear"]["bias"]
    summary = {
        "sample_manifest_sha256": sha(OUT / "sample-manifest.json"), "prediction_sha256": sha(pred_file),
        "group5_threshold": threshold, "layers": by_layer, "bootstrap_repeats": config["bootstrap_repeats"],
        "clusters_in_either_layer": int(clusters.shape[1]),
        "clusters_shared_by_layers": int((clusters > 0).all(axis=0).sum()),
        "largest_combined_cluster": int(clusters.sum(axis=0).max()),
        "primary": {
            "clear_bias": {"estimate": by_layer["clear"]["bias"], "joint_ci": intervals[0],
                           "tolerance": config["bias_tolerance"]},
            "flagged_minus_clear": {"estimate": difference, "joint_ci": intervals[2],
                                    "tolerance": config["difference_tolerance"],
                                    "normal_ci_95": [difference - 1.959964 * standard_error,
                                                     difference + 1.959964 * standard_error]},
        },
        "flagged_sensitivity": {"training_match": describe(groups[1] & (matches == 1)),
                                "evaluation_only": describe(groups[1] & (matches == 0))},
    }
    write_json(OUT / "analysis-summary.json", summary)
    plot(summary)
    print("分析完成。结果以比例存储，乘 100 可转为百分点。", flush=True)


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    font = Path("/mnt/c/Windows/Fonts/msyh.ttc")
    if font.exists():
        from matplotlib import font_manager
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    titles = ["未触发层第5组偏差", "触发层减未触发层"] if font.exists() else ["Clear-layer bias", "Flagged minus clear"]
    unit = "百分点" if font.exists() else "percentage points"
    fig, axes = plt.subplots(2, 1, figsize=(7, 3.6), sharex=True, layout="constrained")
    extent = 0
    for ax, title, item in zip(axes, titles, summary["primary"].values(), strict=True):
        estimate = 100 * item["estimate"]
        lo, hi = (100 * endpoint for endpoint in item["joint_ci"])
        tolerance = 100 * item["tolerance"]
        extent = max(extent, abs(lo), abs(hi), abs(estimate), tolerance)
        ax.axvspan(-tolerance, tolerance, color="#e8f2ed")
        ax.axvline(0, color="#536475", linestyle="--")
        ax.hlines(0, lo, hi, color="#176187", linewidth=2)
        ax.vlines([lo, hi], -.08, .08, color="#176187")
        ax.scatter(estimate, 0, color="#176187", zorder=3)
        ax.set(title=title, ylim=(-.4, .4), yticks=[])
    axes[-1].set(xlabel=unit, xlim=(-1.12 * extent, 1.12 * extent))
    for suffix in ("svg", "png"):
        fig.savefig(OUT / f"group5-screening-intervals.{suffix}", dpi=240, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "infer", "analyze"])
    stage = parser.parse_args().stage
    config, old_rule, base = read_json(CONFIG), read_json(OLD_CONFIG), read_json(BASE)
    require(base["bin_edges"][-2] == old_rule["group5_min_confidence"]
            and base["context_length"] == old_rule["context_length"], "原分组或上下文规则不一致。")
    for path, key in [(DATA / "manifest.json", "data_manifest"), (DATA / "tokenizer.json", "tokenizer"),
                      (ROOT / base["snapshot_model"], "checkpoint")]:
        require(sha(path) == base["hashes"][key], f"冻结输入校验失败：{path}")
    OUT.mkdir(exist_ok=True, parents=True)
    if stage == "prepare":
        prepare(config, old_rule, base)
    elif stage == "infer":
        infer(config, base)
    else:
        analyze(config, base)


if __name__ == "__main__":
    main()
