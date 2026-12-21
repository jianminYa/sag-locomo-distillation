"""Download the pinned benchmark and public training splits without API inference."""

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

from common import ROOT
from huggingface_hub import hf_hub_download

REV = "f6403c5468db27b7bcbb4dee6beb9af5b9c5812e"
HASHES = {
    "2wikimultihopqa/docs.jsonl.gz": "417d69434aef01e03271e5d4c7ab1f79a308c9c77c7cf76b74547ea8a86096a5",
    "2wikimultihopqa/questions.jsonl.gz": "82cd41d4d602ce95dd4004e1bd616ec301c28415c1317a215312a49dcb80775e",
    "locomo/chunks.jsonl.gz": "efd3a169f9436438a0ab4f94ff99f15f4d16b6a016d2f43a425ae3b43dac5c80",
    "locomo/questions.jsonl.gz": "c4138a8ec578e9f7b3caddca890157d8104fba13c90aecb9feee66c586b75e88",
    "musique/docs.jsonl.gz": "450e928595c9d437aa8d3ab9fc9d3fb4433eb2fc593d9a32a9ebaccdda9313bd",
    "musique/questions.jsonl.gz": "84fad7d6e65d1113bea093a3e6f378f7c34032991f68d9253671036d70ff2994",
}


def benchmark():
    for name, digest in HASHES.items():
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            url = f"https://raw.githubusercontent.com/xjmyang/sag-mem-reproduction/{REV}/results/selector_data/{name}"
            urllib.request.urlretrieve(url, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Check {name}")


def sources(out):
    out.mkdir(parents=True, exist_ok=True)
    for repo, name in [
        ("dgslibisey/MuSiQue", "musique_ans_v1.0_train.jsonl"),
        ("voidful/2WikiMultihopQA", "train.json"),
        ("hotpotqa/hotpot_qa", "distractor/train-00000-of-00002.parquet"),
        ("hotpotqa/hotpot_qa", "distractor/train-00001-of-00002.parquet"),
        ("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json"),
    ]:
        path = out / Path(name).name
        if not path.exists():
            src = hf_hub_download(repo, name, repo_type="dataset")
            shutil.copyfile(src, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path)
    a = p.parse_args()
    benchmark()
    if a.train:
        sources(a.train)
