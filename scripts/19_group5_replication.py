"""Freeze a new V2 sample before running the fixed model and group-5 comparison."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import functools
import hashlib
import heapq
import json
from pathlib import Path
import re
import runpy
import struct
import sys

sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/group5-replication"
RULE_FILE = ROOT / "configs/group5-replication.json"
BASE_FILE = ROOT / "configs/calibration-frozen.json"
DATA = ROOT / "snapshot/data"
RAW = ROOT / "snapshot/raw"
EOS = b"<|endoftext|>"
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def text_hash(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def passages(words, n):
    # 64-bit passage fingerprints keep the index small. A collision only excludes a candidate.
    for i in range(len(words) - n + 1):
        yield int.from_bytes(hashlib.blake2b(" ".join(words[i:i+n]).encode(), digest_size=8).digest(), "big")


def previous_materials():
    ref = ROOT / "results/supplement/corpora"
    specs = [
        (RAW / "train-m4-subset.txt", None),
        (RAW / "TinyStoriesV2-GPT4-valid.txt", None),
        (ref / "tinystories-v1.txt", ref / "tinystories_v1_overlap_screened-predictions.csv"),
        (ref / "external-stories.json", ref / "gutenberg_external-predictions.csv"),
    ]
    for source, index in specs:
        if source.suffix == ".txt":
            stories = source.read_text(encoding="utf-8").split(EOS.decode())
            if index is not None:
                stories = stories[1:-1]
        else:
            stories = read_json(source)
        if index is not None:
            with index.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            picked = []
            for row in rows:
                text = stories[int(row["source_index"])]
                norm = re.sub(r"\s+", " ", text).strip().casefold()
                require(hashlib.sha256(norm.encode()).hexdigest() == row["document_hash"],
                        "已评估的外部语料与来源索引不一致。")
                picked.append(text)
            stories = picked
        yield source, index, stories


def candidates(source, prefix, rule):
    source_hash = hashlib.sha256()
    source_size = source.stat().st_size
    prefix_bytes = prefix.read_bytes()
    seed = struct.pack(">Q", rule["candidate_seed"])
    heap = []
    with source.open("rb") as stream:
        got = stream.read(len(prefix_bytes))
        require(got == prefix_bytes and got.rstrip().endswith(EOS),
                "训练子集不是以完整 EOS 结束的精确字节前缀。")
        source_hash.update(got)
        offset = len(got)
        count = 0
        pending = b""
        while chunk := stream.read(8 * 1024 * 1024):
            source_hash.update(chunk)
            pieces = (pending + chunk).split(EOS)
            for part in pieces[:-1]:
                origin = offset
                offset += len(part) + len(EOS)
                if not part.strip():
                    continue
                count += 1
                rank = int.from_bytes(hashlib.blake2b(seed + struct.pack(">Q", origin), digest_size=8).digest(), "big")
                if len(heap) < rule["candidate_budget"]:
                    heapq.heappush(heap, (-rank, origin, part))
                elif rank < -heap[0][0]:
                    heapq.heapreplace(heap, (-rank, origin, part))
            pending = pieces[-1]
        require(offset + len(pending) == source_size, "扫描字节数与源文件大小不符。")
    return sorted(heap, reverse=True), {
        "source_sha256": source_hash.hexdigest(), "source_bytes": source_size,
        "excluded_train_prefix_bytes": len(prefix_bytes), "untagged_tail_bytes": len(pending),
        "complete_nonempty_suffix_documents": count,
    }


def prepare(rule, base, manifest):
    sample_file = OUT / "sample.csv"
    seal = OUT / "sample-manifest.json"
    require(not seal.exists(), "样本清单已冻结。请直接运行 infer。")
    require(not (OUT / "prediction-summary.json").exists(), "已有结果，不能重新选择样本。")
    prefix = RAW / "train-m4-subset.txt"
    require(sha(prefix) == manifest["train"]["source_sha256"], "实际训练子集与原训练清单不一致。")
    require(sha(RAW / "TinyStoriesV2-GPT4-valid.txt") == manifest["valid"]["source_sha256"], "原验证语料已变动。")
    print("建立已用语料重叠索引", flush=True)
    prior = set()
    overlap = set()
    references = {}
    n = rule["partial_overlap_words"]
    for source, index, stories in previous_materials():
        references[str(source.relative_to(ROOT))] = sha(source)
        if index is not None:
            references[str(index.relative_to(ROOT))] = sha(index)
        for text in stories:
            if text.strip():
                prior.add(text_hash(text))
                overlap.update(passages(WORD.findall(text.casefold()), n))
    print(f"重叠索引完成：{len(prior):,} 个全文指纹，{len(overlap):,} 个片段指纹。", flush=True)
    shortlist, provenance = candidates(Path(rule["source"]), prefix, rule)
    print(f"完整后段已扫描，{len(shortlist):,} 个随机优先候选待筛选。", flush=True)

    sys.path.insert(0, str(ROOT / "snapshot/code"))
    from tokenizer_lab_code.storage import load_model
    tokenizer = load_model(DATA / "tokenizer.json")
    # Cache ordinary word encodings while preserving the existing BPE implementation.
    tokenizer.encode_pretoken = functools.lru_cache(maxsize=100000)(tokenizer.encode_pretoken)
    rng = np.random.default_rng(rule["position_seed"])
    length = rule["context_length"]
    total = rule["documents"]
    contexts = np.empty((total, length), dtype=np.uint16)
    targets = np.empty(total, dtype=np.uint16)
    retained = []
    seen = set()
    exclusions = Counter()
    for _, offset, raw in shortlist:
        # Match the original training preprocessing: universal line endings and no strip during encoding.
        text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        digest = text_hash(text)
        if digest in prior:
            exclusions["exact_previous_document"] += 1
            continue
        if digest in seen:
            exclusions["exact_within_new_sample"] += 1
            continue
        words = WORD.findall(text.casefold())
        if any(piece in overlap for piece in passages(words,n)):
            exclusions["shared_previous_12_word_passage"] += 1
            continue
        encoded = tokenizer.encode(text)
        if len(encoded) < rule["minimum_document_tokens"]:
            exclusions["too_short"] += 1
            continue
        position = int(rng.integers(length, len(encoded)))
        window = encoded[position-length:position+1]
        require(len(window) == length+1 and manifest["eos_id"] not in window, "窗口穿过 EOS。")
        i = len(retained)
        contexts[i],targets[i] = window[:-1],window[-1]
        opening = hashlib.sha256(" ".join(words[:rule["opening_proxy_words"]]).encode()).hexdigest()
        prefix_size = provenance["excluded_train_prefix_bytes"]
        quarter = min(4, 1+4*(offset-prefix_size)//(provenance["source_bytes"]-prefix_size))
        retained.append({"document_hash":digest,"source_byte_offset":offset,"source_quarter":quarter,
                         "token_count":len(encoded),"target_position":position,"target_token_id":window[-1],
                         "opening_proxy":opening})
        seen.add(digest)
        if len(retained) % 10000 == 0:
            print(f"已固定 {len(retained):,}/{total:,} 篇", flush=True)
        if len(retained) == total:
            break
    require(len(retained) == total, f"预设候选池仅取得 {len(retained):,} 篇合格故事。")
    with sample_file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(retained[0]))
        writer.writeheader()
        writer.writerows(retained)
    features = OUT / "windows.npz"
    np.savez(features, contexts=contexts, targets=targets)
    record = {**provenance, "sample_n":total,"candidate_count":len(shortlist),"exclusions":dict(exclusions),
              "shortlist_not_needed":len(shortlist)-total-sum(exclusions.values()),"reference_sha256":references,
              "sample_sha256":sha(sample_file),"windows_sha256":sha(features),"rule_sha256":sha(RULE_FILE),
              "frozen_config_sha256":sha(BASE_FILE),"script_sha256":sha(Path(__file__).resolve()),
              "checkpoint_sha256":base["hashes"]["checkpoint"],"created_at":datetime.now(timezone.utc).isoformat(),
              "prediction_already_used_in_selection":False}
    write_json(seal,record)
    print("样本与分析规则已锁定，准备阶段未加载模型。", flush=True)


def stats(c,y):
    n = len(c)
    require(n >= 2,"某置信度组无法估计标准误。")
    d = y-c
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    h = 1.959963984540054 * sd / np.sqrt(n)
    return {"n":n,"accuracy":float(y.mean()),"mean_confidence":float(c.mean()),"bias":mean,
            "sd":sd,"normal_ci":[float(mean-h),float(mean+h)]}


def infer(rule, base):
    sample_file = OUT / "sample.csv"
    seal_file = OUT / "sample-manifest.json"
    seal = read_json(seal_file)
    for path, field in [(RULE_FILE,"rule_sha256"),(BASE_FILE,"frozen_config_sha256"),
                        (sample_file,"sample_sha256"),(OUT/"windows.npz","windows_sha256"),
                        (Path(__file__).resolve(),"script_sha256")]:
        require(sha(path)==seal[field],f"已冻结输入有变化：{path}")
    require(seal["sample_n"]==rule["documents"],"样本量与冻结方案不同。")
    with sample_file.open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream))
    features=np.load(OUT/"windows.npz",allow_pickle=False)
    x=features["contexts"].astype(np.int64)
    y_true=features["targets"]
    require(len(rows)==len({row["document_hash"] for row in rows})==len(y_true)==len(x)==rule["documents"],
            "清单、窗口或文档唯一性核验失败。")
    require(np.array_equal(y_true,[int(row["target_token_id"]) for row in rows]),"标签与清单不一致。")
    sys.path.insert(0,str(ROOT/"snapshot/code"))
    import torch
    from training_lab_code.checkpoint import read_checkpoint
    from transformer_lab_code.model import TransformerLM
    pilot=runpy.run_path(str(ROOT/"scripts/07_run_pilot.py"))
    require(pilot["code_digest"]()==base["hashes"]["snapshot_python_code"],"模型代码与原评估版本不同。")
    measure=runpy.run_path(str(ROOT/"scripts/14_compare_checkpoints.py"))["measure"]
    checkpoint=read_checkpoint(ROOT/base["snapshot_model"])
    config=read_json(ROOT/"snapshot/model/config.json")
    require(checkpoint["extra"]["config"]==config and checkpoint["iteration"]==500,"权重内容异常。")
    model=TransformerLM(**config["model"])
    model.load_state_dict(checkpoint["model"],strict=True)
    del checkpoint
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    model.to("cuda").eval()
    predictions, confidences, outcomes = [],[],[]
    for start in range(0,len(rows),5000):
        stop = min(start+5000,len(rows))
        p,c,y=measure(model,x[start:stop],y_true[start:stop],rule["batch_size"],config["model"]["vocab_size"])
        predictions.extend(p.tolist())
        confidences.extend(c.tolist())
        outcomes.extend(y.tolist())
        print(f"已推断 {stop:,}/{len(rows):,} 篇",flush=True)
    confidence,correct=np.array(confidences),np.array(outcomes)
    groups=np.searchsorted(base["bin_edges"][1:-1],confidence,side="right")+1
    group5=groups==5
    primary=stats(confidence[group5],correct[group5])
    _,clusters=np.unique(np.array([row["opening_proxy"] for row in rows])[group5],return_inverse=True)
    sizes=np.bincount(clusters)
    totals=np.bincount(clusters,weights=(correct-confidence)[group5])
    rng=np.random.default_rng(rule["bootstrap_seed"])
    means=[]
    for _ in range(rule["bootstrap_repeats"]):
        indices=rng.integers(len(sizes),size=len(sizes))
        means.append(totals[indices].sum()/sizes[indices].sum())
    cluster_ci=np.quantile(means,[.025,.975]).tolist()
    quarters=np.array([int(row["source_quarter"]) for row in rows])
    by_quarter={str(k):stats(confidence[group5&(quarters==k)],correct[group5&(quarters==k)]) for k in range(1,5)}
    pred_file=OUT/"predictions.csv"
    temp=pred_file.with_suffix(".tmp")
    fields=[*rows[0],"predicted_token_id","confidence","correct","confidence_group"]
    with temp.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows({**row,"predicted_token_id":p,"confidence":c,"correct":y,"confidence_group":g}
                         for row,p,c,y,g in zip(rows,predictions,confidences,outcomes,groups))
    temp.replace(pred_file)
    lengths=[int(row["token_count"]) for row in rows]
    result={"documents":len(rows),"sample_manifest_sha256":sha(seal_file),
            "prediction_sha256":sha(pred_file),"primary_group5":primary,
            "group5_fraction":float(group5.mean()),
            "group5_positive_interval":primary["normal_ci"][0]>0,
            "opening_proxy_bootstrap_ci":cluster_ci,
            "opening_proxy_clusters":len(sizes),"largest_opening_proxy_cluster":int(sizes.max()),
            "quarter_sensitivity":by_quarter,"descriptive_all_groups":{
                str(g):stats(confidence[groups==g],correct[groups==g]) for g in range(1,6)},
            "length_quantiles_25_50_75":np.quantile(lengths,[.25,.50,.75]).tolist()}
    write_json(OUT/"prediction-summary.json",result)
    print(json.dumps({"group5":primary,"opening_proxy_interval":cluster_ci},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","infer"])
    stage=parser.parse_args().stage
    rule,base,manifest=read_json(RULE_FILE),read_json(BASE_FILE),read_json(DATA/"manifest.json")
    require(rule["group5_min_confidence"]==base["bin_edges"][-2] and rule["context_length"]==base["context_length"],
            "第5组阈值或上下文长度与冻结设计不符。")
    for path,key in [(DATA/"manifest.json","data_manifest"),(DATA/"tokenizer.json","tokenizer"),
                     (ROOT/base["snapshot_model"],"checkpoint")]:
        require(sha(path)==base["hashes"][key],f"冻结输入校验失败：{path}")
    OUT.mkdir(parents=True,exist_ok=True)
    if stage=="prepare":
        prepare(rule,base,manifest)
    else:
        infer(rule,base)


if __name__=="__main__":
    main()
