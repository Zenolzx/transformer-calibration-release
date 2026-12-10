"""Fetch a compact, auditable public-domain Gutenberg story table."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

OUT = Path(__file__).resolve().parents[1] / "results/supplement/corpora"
BASE = "https://datasets-server.huggingface.co/rows?"
PARAMS = {"dataset": "Travis-ML/ShortStory-SFT-jsonl", "config": "default", "split": "train"}


def fetch(offset, length):
    with urlopen(BASE + urlencode({**PARAMS, "offset": offset, "length": length}), timeout=35) as response:
        return json.load(response)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    count = int(fetch(0, 1)["num_rows_total"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(lambda offset: fetch(offset, min(100, count-offset)), range(0, count, 100)))
    rows = sorted([row for page in pages for row in page["rows"]], key=lambda row: row["row_idx"])
    if [row["row_idx"] for row in rows] != list(range(count)):
        raise RuntimeError("External corpus pages have missing or repeated indices.")
    records = [row["row"] for row in rows]
    (OUT/"external-stories.json").write_text(json.dumps([row["text"] for row in records]), encoding="utf-8")
    (OUT/"external-provenance.json").write_text(json.dumps([
        {key: row[key] for key in ("id","author","book","title","license")} for row in records],
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Fetched {count} external stories and metadata.", flush=True)


if __name__ == "__main__":
    main()
