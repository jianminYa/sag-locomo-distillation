"""Stream official train files into one deduplicated corpus, then retrieve globally."""

import argparse
import gzip
import hashlib
import itertools
import json
import random
import re
import sqlite3
from collections import Counter
from pathlib import Path

import ijson
from common import forbidden, key, rows


def source(path):
    if path.name == "musique_ans_v1.0_train.jsonl":
        for q in rows(path):
            docs = {
                p["idx"]: p["title"] + "\n" + p["paragraph_text"]
                for p in q["paragraphs"]
            }
            yield (
                q["question"],
                docs,
                [p["paragraph_support_idx"] for p in q["question_decomposition"]],
                q["id"].split("__")[0],
            )
    elif path.name in ("train-00000-of-00002.parquet", "train-00001-of-00002.parquet"):
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(256):
            for q in batch.to_pylist():
                c = q["context"]
                docs = {
                    t: t + "\n" + "".join(s) for t, s in zip(c["title"], c["sentences"])
                }
                yield q["question"], docs, q["supporting_facts"]["title"], q["type"]
    elif path.name in ("train.json", "hotpot_train_v1.1.json"):
        with open(path, "rb") as f:
            for q in ijson.items(f, "item"):
                docs = {t: t + "\n" + "".join(s) for t, s in q["context"]}
                yield (
                    q["question"],
                    docs,
                    [t for t, _ in q["supporting_facts"]],
                    q["type"],
                )
    else:
        raise ValueError("Expected official train filename")


def main(a):
    import faiss
    from sentence_transformers import SentenceTransformer

    banned = forbidden()
    seen = set()
    db = sqlite3.connect(a.db)
    db.executescript(
        "CREATE TABLE docs(id INTEGER PRIMARY KEY,h BLOB UNIQUE,t TEXT); CREATE VIRTUAL TABLE ft USING fts5(t,content=docs,content_rowid=id);"
    )
    qs = []
    stats = Counter()
    rng = random.Random(42)
    for path in a.files:
        for question, docs, gold, typ in itertools.islice(
            source(path), a.limit or None
        ):
            name = key(question)
            if (
                name in banned
                or name in seen
                or not gold
                or not set(gold) <= docs.keys()
            ):
                stats["heldout" if name in banned else "duplicate_or_bad"] += 1
                continue
            seen.add(name)
            ids = {}
            for title, t in docs.items():
                h = hashlib.sha256(t.encode()).digest()
                db.execute("INSERT OR IGNORE INTO docs(h,t) VALUES(?,?)", (h, t))
                ids[title] = db.execute(
                    "SELECT id FROM docs WHERE h=?", (h,)
                ).fetchone()[0]
            qs.append(
                dict(
                    question=question,
                    gold=list(dict.fromkeys(ids[t] for t in gold)),
                    source=path.name,
                    type=typ,
                    k=10,
                )
            )
            stats[path.name] += 1
            if len(qs) % 5000 == 0:
                db.commit()
    db.execute("INSERT INTO ft(ft) VALUES('rebuild')")
    db.commit()
    print(stats, db.execute("SELECT count(*) FROM docs").fetchone(), flush=True)
    model = SentenceTransformer(a.encoder)
    model.max_seq_length = 512
    enc = lambda ts: model.encode(
        ts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
    )
    index = faiss.IndexFlatIP(model.get_sentence_embedding_dimension())
    cur = db.execute("SELECT t FROM docs ORDER BY id")
    while batch := cur.fetchmany(2048):
        index.add(enc([t for (t,) in batch]))
        print("embedded", index.ntotal, flush=True)
    rng.shuffle(qs)
    qs = qs[: a.queries or None]
    with gzip.open(a.out, "wt") as f:
        for i in range(0, len(qs), 64):
            batch = qs[i : i + 64]
            ranks = index.search(
                enc([q["question"] for q in batch]), min(a.depth, index.ntotal)
            )[1]
            for q, dense in zip(batch, ranks):
                terms = [
                    t
                    for t in re.findall(r"\w+", q["question"].lower())
                    if t
                    not in "the a an of is are was were at on in and to for from by who what when where which did do".split()
                ]
                query = " OR ".join('"' + t + '"' for t in terms)
                bm = (
                    [
                        r[0]
                        for r in db.execute(
                            "SELECT rowid FROM ft WHERE ft MATCH ? ORDER BY rank LIMIT ?",
                            (query, a.depth),
                        )
                    ]
                    if terms
                    else []
                )
                scores = Counter()
                for rank in (bm, (dense + 1).tolist()):
                    for j, x in enumerate(rank, 1):
                        scores[x] += 1 / (60 + j)
                pool = [x for x, _ in scores.most_common(a.depth)]
                q["docs"] = {
                    x: db.execute("SELECT t FROM docs WHERE id=?", (x,)).fetchone()[0]
                    for x in pool
                }
                f.write(json.dumps(q) + "\n")
                stats["complete100"] += set(q["gold"]) <= set(pool[:100])
                stats["hard100"] += set(q["gold"]) <= set(pool[:100]) and not set(
                    q["gold"]
                ) <= set(pool[:10])
    print(stats, len(qs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--queries", type=int, default=0)
    p.add_argument("--depth", type=int, default=300)
    p.add_argument("--db", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    main(p.parse_args())
