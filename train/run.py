import argparse
import json
import random
import sqlite3
import statistics
import time
import zlib
from collections import Counter
from pathlib import Path

import torch
from common import forbidden, key, reward, rows
from policy import Policy, target


class TrainingSet:
    # Pool text is stored compressed on disk. The curriculum samples only metadata.
    def __init__(self):
        self.db = sqlite3.connect("")  # SQLite deletes this temporary file at close.
        self.db.execute("CREATE TABLE pools (id INTEGER PRIMARY KEY, payload BLOB)")
        self.groups = [[], [], []]
        self.hard = [[], [], []]
        self.dialog = [[], [], []]
        self.count = 0

    def __del__(self):
        if hasattr(self, "db"):
            self.db.close()

    def add(self, r):
        self.count += 1
        self.db.execute(
            "INSERT INTO pools VALUES (?,?)",
            (self.count, zlib.compress(json.dumps(r).encode(), 1)),
        )
        order = list(map(int, r["docs"]))
        g = set(r["gold"])
        for stage, n in enumerate((50, 100, 300)):
            if stage == 0 and len(g) > 2:
                continue
            self.groups[stage].append(self.count)
            if r["k"] == 20:
                self.dialog[stage].append(self.count)
            if g <= set(order[:n]) and not g <= set(order[: r["k"]]):
                self.hard[stage].append(self.count)
        if self.count % 1000 == 0:
            self.db.commit()

    def draw(self, stage, rl, rng):
        ids = self.groups[stage] or self.groups[2]
        if (
            self.dialog[stage]
            and len(self.dialog[stage]) < len(ids)
            and rng.random() < 0.25
        ):
            ids = self.dialog[stage]
        elif rl and rng.random() < 0.8:
            ids = self.hard[stage] or ids
        payload = self.db.execute(
            "SELECT payload FROM pools WHERE id=?", (rng.choice(ids),)
        ).fetchone()[0]
        q = json.loads(zlib.decompress(payload))
        q["docs"] = {int(i): t for i, t in q["docs"].items()}
        return q


def load(files):
    banned = forbidden()
    data = TrainingSet()
    sources = Counter()
    for path in files:
        for r in rows(path):
            if r.get("source") not in (
                "synthetic",
                "lme_train",
                "train.json",
                "hotpot_train_v1.1.json",
                "musique_ans_v1.0_train.jsonl",
                "train-00000-of-00002.parquet",
                "train-00001-of-00002.parquet",
            ):
                raise ValueError("unknown training source")
            if key(r["question"]) in banned or "split" in r or "qid" in r:
                raise ValueError("holdout or duplicate question")
            banned.add(key(r["question"]))
            r["docs"] = {int(i): t for i, t in r["docs"].items()}
            if not r["gold"] or len(r["docs"]) < 1:
                raise ValueError("empty record")
            data.add(r)
            sources[r["source"]] += 1
    if not data.count:
        raise ValueError("empty training set")
    print(sources, flush=True)
    return data


def select(data, stage, rl, rng, smoke):
    q = data.draw(stage, rl, rng)
    n = rng.randint(*[(50, 55), (50, 150), (100, 300)][stage])
    if rl and stage == 1:
        n = max(100, n)
    pool = list(q["docs"])[:n]
    if smoke:
        # Small CPU test only. This explicitly changes the training distribution.
        pool = list(dict.fromkeys([x for x in q["gold"] if x in pool] + pool))[:6]
        q = dict(q, k=2)
    return q, pool


def main(a):
    data = load(a.data)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    rl = a.mode == "grpo"
    if rl and not (a.adapter or a.resume):
        raise ValueError("GRPO requires SFT adapter")
    if a.resume:
        a.adapter = a.resume
    pol = Policy(a)
    params = [p for p in pol.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr or (5e-6 if rl else 1e-4), weight_decay=0.0)
    step = attempt = 0
    a.out.mkdir(parents=True, exist_ok=True)
    if a.resume:
        s = torch.load(
            Path(a.resume) / "state.pt", map_location="cpu", weights_only=True
        )
        if s["mode"] != a.mode:
            raise ValueError("wrong stage")
        opt.load_state_dict(s["opt"])
        rng.setstate(s["rng"])
        torch.set_rng_state(s["torch"])
        if torch.cuda.is_available() and s["cuda"] is not None:
            torch.cuda.set_rng_state(s["cuda"])
        step, attempt = s["step"], s["attempt"]
    print("device", pol.device, "trainable", sum(p.numel() for p in params), flush=True)

    def save():
        dest = a.out / f"step-{step:05}"
        dest.mkdir(exist_ok=True)
        pol.model.save_pretrained(dest, save_embedding_layers=False)
        torch.save(
            dict(
                opt=opt.state_dict(),
                rng=rng.getstate(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                step=step,
                attempt=attempt,
                mode=a.mode,
            ),
            dest / "state.pt",
        )
        (dest / "args.json").write_text(json.dumps(vars(a), default=str))

    def log(**metrics):
        line = json.dumps(dict(step=step, attempt=attempt, **metrics))
        print(line, flush=True)
        with open(a.out / "log.jsonl", "a") as f:
            print(line, file=f)

    while step < a.steps and attempt < a.steps * 20:
        t = time.monotonic()
        attempt += 1
        stage = round(2 * step / max(1, a.steps - 1))
        q, pool = select(data, stage, rl, rng, a.smoke)
        p, m = pol.prompt(q, pool, rng)
        while len(p) + 128 > a.context and len(pool) > 50:
            pool = pool[: max(50, int(len(pool) * 0.85))]
            p, m = pol.prompt(q, pool, rng)
        if len(p) + 128 > a.context:
            log(skip="context", tokens=len(p))
            continue
        opt.zero_grad(set_to_none=True)
        info = dict(
            source=q["source"], size=len(pool), tokens=len(p), hops=len(q["gold"])
        )
        if not rl:
            y = pol.encode(target(q["gold"], m, q["k"])) + [pol.tok.eos_token_id]
            loss = pol.supervised(p, y)
            loss.backward()
            info["loss"] = float(loss.detach())
        else:
            group = []
            for _ in range(a.group):
                p, m = pol.prompt(q, pool, rng)
                if len(p) + 128 > a.context:
                    break
                ids, tr = pol.sample(p, len(pool), q["k"])
                score = reward([m[i] for i in ids], pool, q["gold"], q["k"])
                group.append((score, tr))
            if len(group) != a.group:
                log(skip="context")
                continue
            scores = [s for s, _ in group]
            sd = statistics.pstdev(scores)
            info.update(
                reward=statistics.mean(scores),
                std=sd,
                entropy=statistics.mean(
                    z[-1] for _, (_, trace) in group for z in trace
                ),
            )
            if sd < 1e-7:
                log(skip="flat", **info)
                continue
            for s, tr in group:
                (pol.objective(tr, (s - info["reward"]) / sd) / a.group).backward()
        grad = float(
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        )
        opt.step()
        step += 1
        log(seconds=time.monotonic() - t, grad=grad, **info)
        if step % a.save_every == 0 or step == a.steps:
            save()
    if step < a.steps:
        save()
        raise RuntimeError("No usable groups or context too short. See log.jsonl")


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--cpu-stream", action="store_true")
    p.add_argument("--adapter")
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    return p


if __name__ == "__main__":
    p = options()
    p.add_argument("mode", choices=["sft", "grpo"])
    p.add_argument("data", nargs="+")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--lr", type=float)
    p.add_argument("--resume")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--last-layer", action="store_true")
    main(p.parse_args())
