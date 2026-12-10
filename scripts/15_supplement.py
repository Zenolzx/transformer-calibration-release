"""Run the predeclared additional analyses and produce blinded rating packets."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "snapshot/code"))
import numpy as np
from scipy.stats import beta, norm, t

OUT = ROOT / "results/supplement"
DESIGN = json.loads((ROOT / "configs/supplement.json").read_text())
FIXED_PATH = ROOT / "configs/calibration-frozen.json"
FIXED = json.loads(FIXED_PATH.read_text())
EDGES = np.array(FIXED["bin_edges"])
DATA = ROOT / "snapshot/data"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ci(x, z=1.959963984540054):
    x = np.asarray(x)
    if len(x) < 2:
        return {"n": len(x), "estimate": float(x[0]) if len(x) else None, "lo": None, "hi": None}
    m = x.mean()
    h = z * x.std(ddof=1) / np.sqrt(len(x))
    return {"n": len(x), "estimate": float(m), "lo": float(m-h), "hi": float(m+h)}


def vector(rows, key):
    return np.array([float(row[key]) for row in rows])


def calibration(name, c, y, edges=EDGES):
    groups = np.searchsorted(edges[1:-1], c, side="right")
    z = norm.isf(.05 / (2*(len(edges)-1)))
    rows = []
    for g, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        take = groups == g
        stats = ci((y-c)[take], z)
        if (stats["n"] < 100 or int(y[take].sum()) < 10
                or stats["n"] - int(y[take].sum()) < 10):
            stats.update(lo=None, hi=None)
        rows.append({"analysis": name, "group": g+1, "left": lo, "right": hi,
                     "accuracy": float(y[take].mean()) if take.any() else None,
                     "mean_confidence": float(c[take].mean()) if take.any() else None, **stats})
    return rows


def ece(c, y, edges=EDGES):
    bins = np.searchsorted(edges[1:-1], c, side="right")
    return np.abs(np.bincount(bins, weights=y-c, minlength=len(edges)-1)).sum() / len(c)


def dependence(formal, confidence, correct):
    import re
    # Load only the feature definition from the pre-existing candidate-screen implementation.
    import runpy
    shingles = runpy.run_path(str(ROOT / "scripts/05_screen_near_duplicates.py"))["shingles"]
    raw = (ROOT / "snapshot/raw/TinyStoriesV2-GPT4-valid.txt").read_text(encoding="utf-8").split("<|endoftext|>")
    texts = [raw[int(row["fragment_index"])] for row in formal]
    parents = list(range(len(texts)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def merge(i, j):
        a, b = sorted((find(i), find(j)))
        parents[b] = a

    features = [shingles(text) for text in texts]
    frequencies = Counter(token for items in features for token in items)
    index = defaultdict(list)
    lexical_pairs = 0
    threshold = DESIGN["dependence"]["similarity_threshold"]
    for i, items in enumerate(features):
        ordered = sorted(items, key=lambda x: (frequencies[x], x))
        prefix = ordered[:len(items)-int(np.ceil(threshold*len(items)))+1]
        for j in {j for f in prefix for j in index[f]}:
            peer = features[j]
            if min(len(items),len(peer)) < threshold*max(len(items),len(peer)):
                continue
            inter = len(items & peer)
            if inter >= threshold*(len(items)+len(peer)-inter):
                merge(i,j)
                lexical_pairs += 1
        for f in prefix:
            index[f].append(i)

    def assess(label):
        _, cluster = np.unique([find(i) for i in range(len(texts))], return_inverse=True)
        sizes = np.bincount(cluster)
        first = np.unique(cluster, return_index=True)[1]
        group = np.searchsorted(EDGES[1:-1], confidence, side="right")
        counts = np.zeros((len(sizes),5))
        totals = np.zeros_like(counts)
        np.add.at(counts, (cluster,group),1)
        np.add.at(totals, (cluster,group),correct-confidence)
        rng = np.random.default_rng(DESIGN["dependence"]["seed"])
        boot = []
        for _ in range(DESIGN["dependence"]["bootstrap_repeats"]):
            draw = rng.integers(len(sizes),size=len(sizes))
            boot.append(totals[draw].sum(axis=0)/counts[draw].sum(axis=0))
        bounds = np.quantile(boot,[.005,.995],axis=0)
        return {"scheme":label,"clusters":len(sizes),"largest_clusters":sorted(sizes.tolist(),reverse=True)[:10],
                "lexical_pairs":lexical_pairs,"group_bonferroni_percentile_bounds":bounds.T.tolist(),
                "one_per_cluster":calibration(label,confidence[first],correct[first])}

    lexical = assess("word_5gram_jaccard")
    templates = {}
    width = DESIGN["dependence"]["prefix_template_words"]
    for i,text in enumerate(texts):
        words = re.findall(r"[A-Za-z]+",text.lower())
        if len(words) >= width:
            prefix = tuple(words[:width])
            merge(i,templates.setdefault(prefix,i))
    save_json("dependence.json",[lexical,assess("lexical_or_shared_opening_proxy")])


def stats():
    formal_path = ROOT / "results/formal/predictions.csv"
    assert sha(formal_path) == json.loads((formal_path.parent/"inference-summary.json").read_text())["predictions_sha256"]
    formal = read(formal_path)
    c, y = vector(formal,"confidence"), vector(formal,"correct")
    rows = calibration("frozen_five",c,y)
    for count in DESIGN["sensitivity"]["equal_width_bins"]:
        rows += calibration(f"equal_width_{count}",c,y,np.linspace(0,1,count+1))
    threshold = DESIGN["sensitivity"]["tail_threshold"]
    rows += calibration("tail_partition",c,y,np.array([0,threshold,1]))
    write("bins.csv",rows)
    # Kernel estimates are descriptive and permit non-monotone calibration curves.
    smooth = []
    for bandwidth in (.03,.06):
        for point in np.linspace(.025,.975,39):
            weights = np.exp(-.5*((c-point)/bandwidth)**2)
            smooth.append({"bandwidth":bandwidth,"confidence":point,
                           "fitted_accuracy":np.average(y,weights=weights),
                           "effective_local_n":weights.sum()**2/(weights@weights)})
    write("smooth-calibration.csv",smooth)
    dependence(formal,c,y)
    plan = DESIGN["experiment_b"]
    rng = np.random.default_rng(plan["seed"])
    coverage = []
    for scenario in ("calibrated", "rare_correct", "clustered"):
        for n in plan["simulation_n"]:
            repeats = plan["repetitions"]
            if scenario == "clustered":
                group_n = n//5
                p = rng.choice([.1,.7], size=(repeats,group_n))
                draw = rng.binomial(1,np.repeat(p,5,axis=1))-.4
                cluster_means = draw.reshape(repeats,group_n,5).mean(axis=2)
            else:
                p = rng.choice([.1,.4,.8], size=(repeats,n)) if scenario=="calibrated" else .01
                draw = rng.binomial(1,p,size=(repeats,n))-p
                cluster_means = draw
            for method, units in ([("naive",draw),("group_mean",cluster_means)]
                                  if scenario=="clustered" else [("normal",draw)]):
                mean=units.mean(axis=1)
                quantile = t.isf(.025,units.shape[1]-1) if method=="group_mean" else norm.isf(.025)
                h=quantile*units.std(axis=1,ddof=1)/np.sqrt(units.shape[1])
                rate=float(np.mean(np.abs(mean)<=h))
                coverage.append({"scenario":scenario,"n":n,"method":method,"repetitions":repeats,
                                 "true_bias":0,"coverage":rate,"mcse":float(np.sqrt(rate*(1-rate)/repeats))})
            if scenario=="rare_correct":
                successes=np.rint((draw+.01).sum(axis=1)).astype(int)
                lo=np.zeros(repeats)
                hi=np.ones(repeats)
                take=successes>0
                lo[take]=beta.ppf(.025,successes[take],n-successes[take]+1)
                take=successes<n
                hi[take]=beta.ppf(.975,successes[take]+1,n-successes[take])
                rate=float(((lo<=.01)&(.01<=hi)).mean())
                coverage.append({"scenario":scenario,"n":n,"method":"exact_binomial",
                                 "repetitions":repeats,"true_bias":0,"coverage":rate,
                                 "mcse":float(np.sqrt(rate*(1-rate)/repeats))})
    write("known-truth-coverage.csv",coverage)
    print("现有数据复核完成",flush=True)


def inputs(rows, tokens, length):
    x = np.stack([tokens[int(r["target_offset"])-length:int(r["target_offset"])] for r in rows]).astype("int64")
    y = np.array([tokens[int(r["target_offset"])] for r in rows])
    return x,y


def inference():
    import torch
    from training_lab_code.checkpoint import read_checkpoint
    from transformer_lab_code.model import TransformerLM
    from tokenizer_lab_code.storage import load_model
    import runpy
    measure = runpy.run_path(str(ROOT/"scripts/14_compare_checkpoints.py"))["measure"]
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    manifest=json.loads((DATA/"manifest.json").read_text())
    for key,path in [("valid_array",DATA/"valid.npy"),("tokenizer",DATA/"tokenizer.json"),
                     ("formal_pool_manifest",ROOT/FIXED["formal_pool_manifest"]),
                     ("formal_manifest",ROOT/FIXED["formal_manifest"]),
                     ("checkpoint",ROOT/FIXED["snapshot_model"])]:
        assert sha(path)==FIXED["hashes"][key], key
    config=json.loads((ROOT/"snapshot/model/config.json").read_text())["model"]
    vocabulary=config["vocab_size"]
    tokens=np.load(DATA/"valid.npy",mmap_mode="r",allow_pickle=False)
    formal=read(ROOT/FIXED["formal_manifest"])
    pool=read(ROOT/FIXED["formal_pool_manifest"])
    unused=pool[len(formal):]
    assert len(unused)==DESIGN["internal_confirmation"]["documents"]
    assert not {r["document_hash"] for r in unused}&{r["document_hash"] for r in formal}

    def load(path):
        checkpoint=read_checkpoint(path)
        model=TransformerLM(**config)
        model.load_state_dict(checkpoint["model"],strict=True)
        return model.to("cuda").eval()

    model=load(ROOT/FIXED["snapshot_model"])

    def run(rows, length, source=tokens):
        x,y=inputs(rows,source,length)
        p,c,correct=measure(model,x,y,8,vocabulary)
        return p,c,correct

    def summary(name,c,y):
        return {"analysis":name,"n":len(y),"accuracy":float(y.mean()),
                "mean_confidence":float(c.mean()), "ece":float(ece(c,y)),
                **{f"bias_{key}":val for key,val in ci(y-c).items() if key!="n"}}

    p,c,y=run(unused,128)
    write("unused-predictions.csv",[{**row,"predicted_token_id":int(pi),"confidence":float(co),
                                    "correct":int(yi)} for row,pi,co,yi in zip(unused,p,c,y)])
    original=read(ROOT/"results/formal/predictions.csv")
    co,yo=vector(original,"confidence"),vector(original,"correct")
    rows=calibration("unused",c,y)+calibration("combined",np.r_[co,c],np.r_[yo,y])
    fresh=np.array([int(row["context_start"])>=131072 for row in unused])
    rows+=calibration("unused_outside_monitored_window",c[fresh],y[fresh])
    write("confirmation-groups.csv",rows)
    width=DESIGN["experiment_b"]["batch_n"]
    write("disjoint-batches.csv",[summary(f"unused_batch_{i//width+1}",c[i:i+width],y[i:i+width])
                                    for i in range(0,len(y)-width+1,width)])
    paired=[r for r in pool if int(r["target_offset"])-int(r["document_token_start"])>=256
            ][:DESIGN["contexts"]["paired_max_n"]]
    assessed={}
    compared=[]
    for length in DESIGN["contexts"]["lengths"]:
        _,cc,yy=run(paired,length)
        assessed[length]=(cc,yy)
        compared.append(summary(f"same_target_L{length}",cc,yy))
    report_pairs=[]
    for left,right in [(64,128),(128,256)]:
        c1,y1=assessed[left]; c2,y2=assessed[right]
        for metric,delta in {"accuracy":y2-y1,"bias":(y2-c2)-(y1-c1)}.items():
            report_pairs.append({"comparison":f"{right}_minus_{left}","metric":metric,
                                 **ci(delta,norm.isf(.05/8))})
    write("paired-contexts.csv",report_pairs)
    # Short-document robustness uses 64-token context and a deterministic target draw.
    rng=np.random.default_rng(8706)
    audit=read(ROOT/"data/manifests/document-audit.csv")
    short=[]
    for i in rng.permutation(len(audit)):
        row=audit[i]
        if row["reason"]=="shorter_than_129_tokens" and int(row["token_count"])>=65:
            t=int(rng.integers(int(row["document_token_start"])+64,int(row["document_token_end_exclusive"])))
            short.append({**row,"target_offset":t})
            if len(short)==DESIGN["contexts"]["short_max_n"]:
                break
    _,cc,yy=run(short,64)
    compared.append(summary("short_65_128_tokens_L64",cc,yy))
    long_match=[]
    for r in formal[:len(short)]:
        start=int(r["document_token_start"])
        end=int(r["document_token_end_exclusive"])
        long_match.append({**r,"target_offset":int(rng.integers(start+64,end))})
    _,cc,yy=run(long_match,64)
    compared.append(summary("long_comparison_L64",cc,yy))
    position_results={}
    selected=[row for row in formal if int(row["document_token_count"])>=192][:DESIGN["contexts"]["position_max_n"]]
    for name,fraction in [("early",.15),("middle",.5),("late",.85)]:
        windows=[{**r,"target_offset":int(r["document_token_start"])+128+
                  int(fraction*(int(r["document_token_count"])-129))} for r in selected]
        _,cc,yy=run(windows,128)
        compared.append(summary(f"eligible_region_{name}_L128",cc,yy))
        position_results[name]=yy-cc
    write("paired-positions.csv",[{"comparison":name+"_minus_early",**ci(position_results[name]-position_results["early"],
          norm.isf(.05/4))} for name in ("middle","late")])
    write("contexts-and-positions.csv",compared)
    save_json("context-position-design-audit.json", {
        "same_target_eligible":sum(int(r["target_offset"])-int(r["document_token_start"])>=256 for r in pool),
        "same_target_pool":len(pool),"same_target_analyzed":len(paired),
        "short_analyzed":len(short),"long_analyzed":len(long_match),
        "short_and_long_target_rule":"Uniform over positions with at least 64 preceding tokens.",
        "position_analysis":"Paired story windows at 15%, 50%, and 85% of the eligible target-position range.",
    })

    tokenizer=load_model(DATA/"tokenizer.json")
    annotation_packets(model,formal,tokens,tokenizer)
    corpus_evaluation(model,tokenizer,measure,vocabulary,summary)
    print("未用样本、长度、位置、盲评材料和新语料处理结束。",flush=True)


def annotation_packets(model, formal, tokens, tokenizer):
    import torch
    rng=np.random.default_rng(DESIGN["annotation"]["seed"])
    existing=read(ROOT/"results/formal/predictions.csv")
    selected=[]
    for group in range(1,6):
        indices=[i for i,row in enumerate(existing) if int(row["confidence_group"])==group]
        selected.extend(rng.choice(indices,DESIGN["annotation"]["per_group"],replace=False))
    rng.shuffle(selected)
    x,_=inputs([formal[i] for i in selected],tokens,128)
    with torch.inference_mode():
        prob=torch.cat([model(torch.as_tensor(x[i:i+8],device="cuda")).float()[:,-1].softmax(-1).cpu()
                        for i in range(0,len(x),8)])
    visible, key=[],[]
    for item,(index,window,probability) in enumerate(zip(selected,x,prob),1):
        options=probability.topk(3).indices.tolist()
        order=rng.permutation(3)
        for column,rank in enumerate(order):
            token=options[rank]
            item_id=f"{item:03d}-{chr(65+column)}"
            visible.append({"item_id":item_id,"context":tokenizer.decode(window.tolist()),
                            "candidate":tokenizer.decode([token]),"acceptable":"","note":""})
            key.append({"item_id":item_id,"document_id":formal[index]["document_id"],"rank":int(rank)+1,
                        "probability":float(probability[token]),"token_id":token,
                        "confidence_group":existing[index]["confidence_group"]})
    for i in (1,2):
        path=OUT/"annotation"/f"rater-{i}.csv"
        if not path.exists():
            write(f"annotation/rater-{i}.csv",visible)
    write("annotation/analysis-key.csv",key)


def corpus_evaluation(model,tokenizer,measure,vocabulary,summarize):
    import re
    corpus_dir=OUT/"corpora"
    results=[]
    data=[]
    for name,source,path,maximum in [
        ("tinystories_v1_overlap_screened","https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
         corpus_dir/"tinystories-v1.txt", DESIGN["corpus"]["similar_max_n"]),
        ("gutenberg_external","Travis-ML/ShortStory-SFT-jsonl",corpus_dir/"external-stories.json",DESIGN["corpus"]["external_max_n"]),
    ]:
        if not path.is_file():
            results.append({"analysis":name,"source":source,"status":"missing_source"})
            continue
        if path.suffix==".txt":
            texts=path.read_text(encoding="utf-8").split("<|endoftext|>")[1:-1]
        else:
            texts=json.loads(path.read_text(encoding="utf-8"))
        data.append((name,source,path,maximum,texts))
    if not data:
        save_json("corpus-summary.json",results)
        return
    normalized=lambda text: re.sub(r"\s+"," ",text).strip().casefold()
    local_texts=[]
    for path in [ROOT/"snapshot/raw/train-m4-subset.txt",ROOT/"snapshot/raw/TinyStoriesV2-GPT4-valid.txt"]:
        local_texts.extend(path.read_text(encoding="utf-8").split("<|endoftext|>"))
    existing={hashlib.sha256(normalized(t).encode()).digest() for t in local_texts}
    # Use a shared contiguous 12-word passage as a conservative partial-overlap screen.
    word=re.compile(r"[^\W_]+")
    def passages(text):
        tokens=word.findall(text.casefold())
        return {" ".join(tokens[i:i+12]) for i in range(len(tokens)-11)}
    rng=np.random.default_rng(DESIGN["corpus"]["seed"])
    candidates=[]
    for name,source,path,maximum,texts in data:
        queue=[]
        counts=Counter()
        for index in rng.permutation(len(texts)):
            text=texts[index]
            digest=hashlib.sha256(normalized(text).encode()).digest()
            if digest in existing:
                counts["exact_match"]+=1
                continue
            existing.add(digest)
            if len(word.findall(text))<60:
                counts["short_screened"]+=1
                continue
            queue.append((int(index),text,digest.hex()))
            if len(queue)>=maximum*3:
                break
        candidates.append((name,source,path,maximum,queue,counts))
    vocabulary_passages=set()
    for _,_,_,_,queue,_ in candidates:
        for _,text,_ in queue:
            vocabulary_passages.update(passages(text))
    overlap=set()
    for text in local_texts:
        overlap.update(passages(text)&vocabulary_passages)
    for name,source,path,maximum,queue,counts in candidates:
        windows,targets,used=[],[],[]
        for index,text,digest in queue:
            if passages(text)&overlap:
                counts["shared_12_word_passage"]+=1
                continue
            ids=tokenizer.encode(text)
            if len(ids)<129:
                counts["short_after_tokenization"]+=1
                continue
            target=int(rng.integers(128,len(ids)))
            windows.append(ids[target-128:target])
            targets.append(ids[target])
            used.append((index,digest,target))
            if len(used)==maximum:
                break
        if used:
            pred,conf,y=measure(model,np.array(windows,dtype=np.int64),np.array(targets),8,vocabulary)
            write(f"corpora/{name}-predictions.csv",[{"source_index":i,"document_hash":d,"position":t,
                  "target_token_id":target,"predicted_token_id":int(p),"confidence":float(c),"correct":int(hit)}
                   for (i,d,t),target,p,c,hit in zip(used,targets,pred,conf,y)])
            write(f"corpora/{name}-groups.csv",calibration(name,conf,y))
            result=summarize(name,conf,y)
            if name=="gutenberg_external":
                metadata=json.loads((corpus_dir/"external-provenance.json").read_text(encoding="utf-8"))
                books=np.array([metadata[i]["author"]+" | "+metadata[i]["book"] for i,_,_ in used])
                _, labels=np.unique(books,return_inverse=True)
                sizes=np.bincount(labels)
                totals=np.bincount(labels,weights=y-conf)
                sampled=rng.integers(len(sizes),size=(1000,len(sizes)))
                boot=totals[sampled].sum(axis=1)/sizes[sampled].sum(axis=1)
                result.update(book_clusters=len(sizes),largest_book_cluster=int(sizes.max()),
                              book_cluster_bias_interval=np.quantile(boot,[.025,.975]).tolist())
        else:
            result={"analysis":name,"n":0}
        result.update(source=source,source_sha256=sha(path),screen_counts=dict(counts),
                      provenance_limit="Overlap-screened against actual training and current validation files.")
        results.append(result)
    save_json("corpus-summary.json",results)


def trajectories():
    import torch
    from training_lab_code.checkpoint import read_checkpoint
    from transformer_lab_code.model import TransformerLM
    import runpy
    measure=runpy.run_path(str(ROOT/"scripts/14_compare_checkpoints.py"))["measure"]
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    formal=read(ROOT/FIXED["formal_manifest"])
    tokens=np.load(DATA/"valid.npy",mmap_mode="r",allow_pickle=False)
    x,y=inputs(formal,tokens,128)
    config=json.loads((ROOT/"snapshot/model/config.json").read_text())["model"]
    stages,changes,cohorts,paired_ece=[],[],[],[]
    for seed in DESIGN["training_seeds"]:
        directory=ROOT/"results/experiment-c" if seed==42 else OUT/"trajectories"/f"seed-{seed}"
        manifest=json.loads((directory/"checkpoint-manifest.json").read_text())
        stage={}
        for step in DESIGN["training_steps"]:
            path=directory/"checkpoints"/f"step-{step:03d}.pt"
            assert sha(path)==manifest["checkpoint_sha256"][str(step)]
            if seed==42:
                rows=read(directory/f"predictions-step-{step:03d}.csv")
                assert all(row["document_hash"]==ref["document_hash"] and row["target_offset"]==ref["target_offset"]
                           for row,ref in zip(rows,formal)) and len(rows)==len(formal)
                c,correct=vector(rows,"confidence"),vector(rows,"correct")
            else:
                checkpoint=read_checkpoint(path)
                assert checkpoint["iteration"]==step and checkpoint["extra"]["config"]["training"]["seed"]==seed
                model=TransformerLM(**config)
                model.load_state_dict(checkpoint["model"])
                del checkpoint
                model.to("cuda").eval()
                prediction,c,correct=measure(model,x,y,8,config["vocab_size"])
                del model
                write(f"trajectories/seed-{seed}/predictions-{step:03d}.csv",[
                    {"document_id":r["document_id"],"target_offset":r["target_offset"],"confidence":float(co),
                     "correct":int(hit),"predicted_token_id":int(p)}
                    for r,co,hit,p in zip(formal,c,correct,prediction)])
            stage[step]=(c,correct)
            stages.append({"seed":seed,"step":step,"n":len(x),"accuracy":float(correct.mean()),
                           "mean_confidence":float(c.mean()),"ece":float(ece(c,correct))})
        c0,y0=stage[100]
        c1,y1=stage[500]
        for name,v in [("accuracy",y1-y0),("confidence",c1-c0)]:
            changes.append({"seed":seed,"metric":name,**ci(v,norm.isf(.05/4))})
        bins0=np.searchsorted(EDGES[1:-1],c0,side="right")
        bins1=np.searchsorted(EDGES[1:-1],c1,side="right")
        rng=np.random.default_rng(DESIGN["sensitivity"]["seed"])
        diffs=[]
        for _ in range(DESIGN["sensitivity"]["bootstrap_repeats"]):
            i=rng.integers(len(y),size=len(y))
            diffs.append((np.abs(np.bincount(bins1[i],weights=(y1-c1)[i],minlength=5)).sum()-
                          np.abs(np.bincount(bins0[i],weights=(y0-c0)[i],minlength=5)).sum())/len(y))
        lo,hi=np.quantile(diffs,[.025,.975])
        paired_ece.append({"seed":seed,"estimate":float(ece(c1,y1)-ece(c0,y0)),
                           "lo":float(lo),"hi":float(hi),"scope":"descriptive within seed"})
        for step,(c,correct) in stage.items():
            for group in range(5):
                take=bins0==group
                cohorts.append({"seed":seed,"baseline_group":group+1,"step":step,"n":int(take.sum()),
                                "accuracy":float(correct[take].mean()),"mean_confidence":float(c[take].mean()),
                                "mean_deviation":float((correct-c)[take].mean())})
        print(f"seed {seed}: 3 checkpoints compared",flush=True)
    write("multiple-seeds.csv",stages)
    write("seed-paired-changes.csv",changes)
    write("seed-paired-ece.csv",paired_ece)
    write("baseline-cohorts.csv",cohorts)


def ratings(ai=False):
    folder=OUT/"annotation"
    key=read(folder/"analysis-key.csv")
    prefix="ai-rater" if ai else "rater"
    paths=[folder/f"{prefix}-{i}.csv" for i in (1,2)]
    a,b=map(read,paths)
    templates=[read(folder/f"rater-{i}.csv") for i in (1,2)]
    expected=[row["item_id"] for row in key]
    for stream,template in zip((a,b),templates):
        if [row["item_id"] for row in stream]!=expected or any(row["acceptable"] not in {"0","1"} for row in stream):
            raise SystemExit("需要两份完整独立盲评表，acceptable 列只能填 0 或 1。")
        if [(r["item_id"],r["context"],r["candidate"]) for r in stream]!=[
                (r["item_id"],r["context"],r["candidate"]) for r in template]:
            raise SystemExit("盲评表的上下文或候选内容已改动。")
    result_dir="annotation/ai-results" if ai else "annotation"
    av,bv=[np.array([int(row["acceptable"]) for row in stream]) for stream in (a,b)]
    first=np.array([int(row["rank"])==1 for row in key])
    observed=float(np.mean(av==bv))
    chance=float(av.mean()*bv.mean()+(1-av.mean())*(1-bv.mean()))
    records=[]
    for i,(row,ra,rb) in enumerate(zip(key,av,bv)):
        records.append({**row,"rater_1":int(ra),"rater_2":int(rb),"both_accept":int(ra and rb)})
    write(f"{result_dir}/rated-candidates.csv",records)
    document_sets=defaultdict(list)
    for row in records:
        document_sets[row["document_id"]].append(row)
    mass=[{"document_id":doc,"group":rows[0]["confidence_group"],
           "mass_both_accept":sum(float(row["probability"])*row["both_accept"] for row in rows)}
          for doc,rows in document_sets.items()]
    write(f"{result_dir}/accepted-top3-mass.csv",mass)
    by_group=[]
    for group in sorted({row["confidence_group"] for row in records}):
        group_top=[row for row in records if row["confidence_group"]==group and int(row["rank"])==1]
        if group_top:
            by_group.append({"group":group,"n":len(group_top),
                             "rater_1_accepted":sum(row["rater_1"] for row in group_top),
                             "rater_2_accepted":sum(row["rater_2"] for row in group_top),
                             "both_accepted":sum(row["both_accept"] for row in group_top)})
    write(f"{result_dir}/top1-by-group.csv",by_group)
    save_json(f"{result_dir}/rating-summary.json",{"items":len(document_sets),"candidate_ratings_per_rater":len(key),
        "rater_type":"two AI passes in isolated contexts" if ai else "human rating files",
        "rater_file_sha256":{path.name:sha(path) for path in paths},
        "observed_agreement":observed,"cohen_kappa":(observed-chance)/(1-chance) if chance<1 else None,
        "top1_rater_1_acceptance":float(av[first].mean()),"top1_rater_2_acceptance":float(bv[first].mean()),
        "top1_both_acceptance":float((av[first]*bv[first]).mean()),
        "average_top3_consensus_mass":float(np.mean([row["mass_both_accept"] for row in mass])),
        "sampling_scope":"Equal-sized frozen-bin subsamples; unweighted figures refer to the balanced rating set."})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["stats","inference","trajectories","ratings","ratings-ai"])
    stage=parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    {"stats":stats,"inference":inference,"trajectories":trajectories,"ratings":ratings,
     "ratings-ai":lambda:ratings(ai=True)}[stage]()


if __name__=="__main__":
    main()
