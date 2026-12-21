"""LongMemEval split by normalized question. Optional synthetic conversation probes."""

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter

import ijson
from common import forbidden, key


def synthetic(seed):
    rng = random.Random(seed)
    names = rng.sample(
        "May Ian Cy Lea Jay Ben Cal Eva Ali Kim Ron Ray Tim Amy Dee Liz Joy Mel Joe Ken".split(),
        10,
    )
    person = names[0]
    theme = rng.choice(["chess", "music", "film", "art", "poetry", "math", "robotics"])
    place = rng.choice(["Lima", "Paris", "Oslo", "Boston", "London"])
    kind = seed % 4
    start = rng.randint(1, 16)

    def line(i, msg):
        return f"(May {start + i}, 2025) {person}: {msg}"

    question, positive = [
        (
            f"Where did {person} meet the {theme} coach?",
            [
                line(0, f"My {theme} coach is {names[1]}."),
                line(1, f"I met {names[1]} in {place}."),
            ],
        ),
        (
            f"Which {theme} projects did {person} finish?",
            [line(i, f"I finished {theme} project {names[i + 1]}.") for i in range(6)],
        ),
        (
            f"How many days did {person} spend preparing for the {theme} show?",
            [
                line(0, f"I started preparing for the {theme} show."),
                line(rng.randint(2, 9), f"Today was the {theme} show."),
            ],
        ),
        (
            f"Who hosted the {theme} event that {person} attended in {place}?",
            [
                line(0, f"I attended {theme} event {names[2]} in {place}."),
                line(1, f"{names[1]} hosted {names[2]}."),
            ],
        ),
    ][kind]
    docs = {i: t for i, t in enumerate(positive)}
    gold = list(docs)
    for i in range(len(docs), 150):
        docs[i] = (
            f"(May {rng.randint(1, 28)}, 2025) {rng.choice(names)}: {rng.choice(['I like', 'We discussed', 'I saw'])} {rng.choice(names)} at {rng.choice([theme, 'tennis', 'dance', 'science'])} practice."
        )
    ids = list(docs)
    rng.shuffle(ids)
    return dict(
        question=question,
        docs={i: docs[i] for i in ids},
        gold=gold,
        k=20,
        type=str(kind),
        source="synthetic",
    )


def lme(path, encoder, limit):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer

    model = SentenceTransformer(encoder)
    model.max_seq_length = 512
    seen = set()
    with open(path, "rb") as f:
        for r in ijson.items(f, "item"):
            question = r["question"]
            h = key(question)
            if h in seen:
                continue
            seen.add(h)
            if int(hashlib.sha256(h.encode()).hexdigest(), 16) % 5 == 0:
                continue
            if h in forbidden_cache:
                continue
            docs = []
            gold = []
            for date, session in zip(r["haystack_dates"], r["haystack_sessions"]):
                for i in range(0, len(session), 2):
                    pair = session[i : i + 2]
                    if any(x.get("has_answer") for x in pair):
                        gold.append(len(docs))
                    docs.append(
                        "\n".join(f"({date}) {x['role']}: {x['content']}" for x in pair)
                    )
            if not gold:
                continue
            cv = CountVectorizer()
            mat = cv.fit_transform(docs)
            idx = cv.transform([question]).indices
            tf = mat[:, idx].toarray()
            lengths = np.asarray(mat.sum(1))
            df = (tf > 0).sum(0)
            bm = (
                np.log((len(docs) + 1) / (df + 0.5))
                * tf
                * 2.2
                / (tf + 1.2 * (0.25 + 0.75 * lengths / lengths.mean()))
            ).sum(1)
            emb = model.encode([question] + docs, normalize_embeddings=True)
            scores = sum(
                1 / (61 + np.argsort(np.argsort(-s))) for s in (bm, emb[1:] @ emb[0])
            )
            order = np.argsort(-scores)[:150].tolist()
            yield dict(
                question=question,
                docs={i: docs[i] for i in order},
                gold=gold,
                k=20,
                type=r["question_type"],
                source="lme_train",
            )
            limit -= 1
            if limit == 0:
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--lme")
    p.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--synthetic", type=int, default=0)
    a = p.parse_args()
    forbidden_cache = forbidden()
    stats = Counter()
    with gzip.open(a.out, "wt") as f:
        for stream in (
            lme(a.lme, a.encoder, a.limit) if a.lme else [],
            map(synthetic, range(a.synthetic)),
        ):
            for q in stream:
                if key(q["question"]) in forbidden_cache:
                    continue
                forbidden_cache.add(key(q["question"]))
                f.write(json.dumps(q) + "\n")
                stats[q["source"]] += 1
    print(stats)
