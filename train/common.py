import gzip
import json
import math
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/selector_data"
SETS = ["locomo", "musique", "2wikimultihopqa"]


def rows(path):
    with (gzip.open if str(path).endswith(".gz") else open)(
        path, "rt", encoding="utf8"
    ) as f:
        for line in f:
            yield json.loads(line)


def key(s):
    return "".join(
        c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum()
    )


def forbidden():
    banned = set()
    for d, n in zip(SETS, [601, 1000, 1000]):
        qs = list(rows(ROOT / d / "questions.jsonl.gz"))
        if len(qs) != n:
            raise ValueError("Incomplete holdout " + d)
        banned.update(key(q["question"]) for q in qs)
    return banned


def fill(ids, pool, k):
    return list(dict.fromkeys(ids + pool))[:k]


def parse(text, n, k):
    m = re.fullmatch(r"<ids>([1-9][0-9]*(?:, *[1-9][0-9]*)*)?</ids>", text.strip())
    if not m:
        return None
    ids = list(map(int, m[1].split(","))) if m[1] else []
    if len(ids) > k or len(set(ids)) != len(ids) or any(i > n for i in ids):
        return None
    return ids


def reward(ids, pool, gold, k):
    if (
        ids is None
        or len(ids) > k
        or len(set(ids)) != len(ids)
        or not set(ids) <= set(pool)
    ):
        return 0.0
    g = set(gold)
    hit = len(g.intersection(fill(ids, pool, k)))
    discount = lambda i: 1 / math.log2(i + 2)
    ndcg = sum(discount(i) for i, x in enumerate(ids) if x in g) / sum(
        map(discount, range(min(len(g), k)))
    )
    return float(hit == len(g)) + hit / len(g) + ndcg
