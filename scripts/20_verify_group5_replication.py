"""Independently reconstruct sampled windows and verify the reported primary interval."""
import argparse
import csv
import hashlib
import json
import math
import mmap
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/group5-replication"
sys.path.insert(0,str(ROOT/"snapshot/code"))
import numpy as np
from tokenizer_lab_code.storage import load_model


def read_rows(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", action="store_true")
    args=parser.parse_args()
    rules=json.loads((ROOT/"configs/group5-replication.json").read_text(encoding="utf-8"))
    seal_path=OUT/"sample-manifest.json"
    seal=json.loads(seal_path.read_text(encoding="utf-8"))
    rows=read_rows(OUT/"sample.csv")
    if len(rows)!=50000 or len({r["source_byte_offset"] for r in rows})!=50000:
        raise RuntimeError("样本量或源位置唯一性异常。")
    assert all(int(row["source_byte_offset"])>=seal["excluded_train_prefix_bytes"] for row in rows)
    features=np.load(OUT/"windows.npz",allow_pickle=False)
    tokenizer=load_model(ROOT/"snapshot/data/tokenizer.json")
    with Path(rules["source"]).open("rb") as stream, mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as source:
        for index in np.linspace(0,len(rows)-1,40,dtype=int):
            row=rows[index]
            start=int(row["source_byte_offset"])
            end=source.find(b"<|endoftext|>",start)
            assert end>start
            text=source[start:end].decode().replace("\r\n","\n").replace("\r","\n")
            ids=tokenizer.encode(text)
            assert len(ids)==int(row["token_count"])
            pos=int(row["target_position"])
            assert ids[pos]==int(row["target_token_id"])==features["targets"][index]
            assert np.array_equal(ids[pos-rules["context_length"]:pos],features["contexts"][index])
    print("40篇独立回读、重新分词和预测位置检查通过。")
    if args.results:
        result=json.loads((OUT/"prediction-summary.json").read_text(encoding="utf-8"))
        pred_path=OUT/"predictions.csv"
        assert digest(pred_path)==result["prediction_sha256"]
        assert digest(seal_path)==result["sample_manifest_sha256"]
        predictions=read_rows(pred_path)
        assert len(predictions)==len(rows)
        d=[]
        for reference,row in zip(rows,predictions):
            assert all(row[key]==value for key,value in reference.items())
            p=float(row["confidence"])
            correct=int(row["target_token_id"]==row["predicted_token_id"])
            assert correct==int(row["correct"]) and 0<=p<=1
            if p>=rules["group5_min_confidence"]:
                d.append(correct-p)
        z=statistics.NormalDist().inv_cdf(.975)
        mean=statistics.mean(d)
        h=z*statistics.stdev(d)/math.sqrt(len(d))
        group=result["primary_group5"]
        assert len(d)==group["n"]
        assert all(math.isclose(a,b,abs_tol=1e-13)
                   for a,b in zip((mean,mean-h,mean+h),(group["bias"],*group["normal_ci"])))
        print(f"50,000条预测已核对，第5组 {len(d):,} 篇及主区间独立复算一致。")


if __name__=="__main__":
    main()
