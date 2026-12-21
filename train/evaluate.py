"""Run blind fixed-pool inference, write resumable predictions, score paired outcomes."""

import json
import random
import statistics
import sys
import time

from common import ROOT, SETS, fill, rows

sys.path.insert(0, str(ROOT.parents[1] / "scripts"))
from eval_selector import mcnemar


def questions(d, split):
    return [
        q
        for q in rows(ROOT / d / "questions.jsonl.gz")
        if d != "locomo" or q["split"] == split
    ]


def pools(d):
    return ["rrf100", "sag"] if d == "locomo" else ["fus_exp"]


def score(qs, pool, k, pred=None):
    def metrics(rank):
        hits = []
        rec = []
        for q in qs:
            g = set(q["gold"])
            s = set(rank(q))
            hits.append(g <= s)
            rec.append(len(g & s) / len(g))
        return hits, [100 * statistics.mean(hits), 100 * statistics.mean(rec)]

    def paired(a, b):
        w = sum(i and not j for i, j in zip(a, b))
        l = sum(j and not i for i, j in zip(a, b))
        return [w, l, mcnemar(w, l)]

    r, rrf = metrics(lambda q: q["rank"]["rrf"][:k])
    j, jev = metrics(lambda q: q.get("sag_real_top20", q.get("sag2_real_top10"))[:k])
    _, upper = metrics(lambda q: q["pool"][pool])
    result = dict(
        n=len(qs),
        k=k,
        pool=pool,
        rrf=rrf,
        jev=jev,
        upper=upper,
        rrf_vs_jev=paired(r, j),
    )
    if pred is not None:
        if set(pred) != set(q["qid"] for q in qs):
            raise ValueError("qid mismatch")
        for q in qs:
            ids = pred[q["qid"]]
            if (
                len(ids) != min(k, len(q["pool"][pool]))
                or not set(ids) <= set(q["pool"][pool])
                or len(set(ids)) != len(ids)
            ):
                raise ValueError("invalid ranking")
        a, sel = metrics(lambda q: pred[q["qid"]])
        result.update(selector=sel, vs_jev=paired(a, j), vs_rrf=paired(a, r))
    return result


def predict(a):
    from policy import Policy, torch

    policy = Policy(a, False)
    a.out.mkdir(exist_ok=True, parents=True)
    config = a.out / "config.json"
    current = json.dumps(vars(a), default=str, sort_keys=True)
    if config.exists() and config.read_text() != current:
        raise ValueError("Use a new output directory for different settings")
    config.write_text(current)
    for d in a.datasets:
        chat = d == "locomo"
        qs = questions(d, a.split)[: a.limit or None]
        docs = {
            (c.get("conv"), c["id"]): c["text"]
            for c in rows(ROOT / d / ("chunks.jsonl.gz" if chat else "docs.jsonl.gz"))
        }
        for pool in pools(d):
            for k in a.ks:
                dest = a.out / f"{d}-{pool}-{k}.jsonl"
                records = list(rows(dest)) if dest.exists() else []
                done = {r["qid"] for r in records}
                if len(done) != len(records):
                    raise ValueError("Duplicate prediction")
                with dest.open("a") as f:
                    for q in qs:
                        if q["qid"] in done:
                            continue
                        start = time.perf_counter()
                        candidates = q["pool"][pool]
                        view = dict(
                            question=q["question"],
                            k=k,
                            docs={x: docs[q.get("conv"), x] for x in candidates},
                        )
                        selected, n = policy.predict(
                            view, candidates, random.Random(str(a.seed) + q["qid"])
                        )
                        allowed = set(candidates)
                        order = list(
                            dict.fromkeys(
                                [x for x in q["rank"]["rrf"] if x in allowed]
                                + candidates
                            )
                        )
                        rec = dict(
                            qid=q["qid"],
                            ranked=fill(selected, order, k),
                            selected=selected,
                            windows=n,
                            seconds=time.perf_counter() - start,
                        )
                        records.append(rec)
                        print(json.dumps(rec), file=f, flush=True)
                result = score(qs, pool, k, {r["qid"]: r["ranked"] for r in records})
                latency = [r["seconds"] for r in records]
                result.update(
                    dataset=d,
                    split=a.split if chat else "all",
                    device=torch.cuda.get_device_name()
                    if torch.cuda.is_available()
                    else "CPU",
                    seconds=statistics.mean(latency),
                    qps=len(qs) / sum(latency),
                    windowed=sum(r["windows"] > 1 for r in records),
                )
                print(result, flush=True)
                dest.with_suffix(".metrics.json").write_text(
                    json.dumps(result, indent=2)
                )


if __name__ == "__main__":
    if sys.argv[1:] == ["--baselines"]:
        for d in SETS:
            for pool in pools(d):
                for k in [10, 20]:
                    print(
                        json.dumps(
                            dict(dataset=d, **score(questions(d, "test"), pool, k))
                        )
                    )
    else:
        from run import options

        p = options()
        p.add_argument("--datasets", nargs="+", choices=SETS, default=SETS)
        p.add_argument("--ks", type=int, nargs="+", default=[10, 20])
        p.add_argument("--split", choices=["dev", "test"], default="dev")
        p.add_argument("--limit", type=int, default=0)
        predict(p.parse_args())
