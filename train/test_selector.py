import random
import unittest

from common import SETS, fill, forbidden, key, parse, reward
from evaluate import pools, questions, score
from policy import display, target


class Contract(unittest.TestCase):
    def test_format(self):
        self.assertEqual(parse("<ids>1, 3</ids>", 3, 2), [1, 3])
        self.assertEqual(parse("<ids></ids>", 3, 2), [])
        for x in ["0", "-1", "1,1", "1,2,3", "4", "yes", "1,"]:
            self.assertIsNone(parse("<ids>" + x + "</ids>", 3, 2))

    def test_reward(self):
        pool = [8, 7, 2, 1]
        self.assertEqual(fill([1], pool, 2), [1, 8])
        self.assertEqual(reward([1, 8], pool, [1, 8], 2), 3)
        self.assertEqual(reward([1], pool, [1], 2), reward([1, 7], pool, [1], 2))
        self.assertLess(reward([7, 1], pool, [1], 2), reward([1, 7], pool, [1], 2))
        for y in [None, [0], [1, 1], [1, 2, 7]]:
            self.assertEqual(reward(y, pool, [1], 2), 0)
        self.assertEqual(reward([], pool, [5], 2), 0)

    def test_display(self):
        docs = {i: str(i) for i in range(150)}
        q = dict(docs=docs, question="?", k=10)
        maps = []
        for seed in range(4):
            _, m = display(q, list(docs), random.Random(seed))
            maps.append(m)
            ids = parse(target([11, 150, 0], m, 10), 150, 10)
            self.assertEqual([m[i] for i in ids], [11, 0])
        self.assertNotEqual(maps[0], maps[1])

    def test_holdouts(self):
        self.assertEqual(key(" What’s A? "), key("whats a"))
        banned = forbidden()
        for d in SETS:
            qs = questions(d, "test")
            self.assertTrue(all(key(q["question"]) in banned for q in qs))
            for pool in pools(d):
                pred = {q["qid"]: q["pool"][pool][:10] for q in qs}
                self.assertEqual(score(qs, pool, 10, pred)["n"], len(qs))
        res = score(questions("locomo", "test"), "rrf100", 20)
        self.assertEqual(res["rrf_vs_jev"][:2], [15, 87])

    def test_exclude_holdout_even_without_qid(self):
        import json, tempfile
        from run import load

        q = questions("locomo", "dev")[0]
        with tempfile.NamedTemporaryFile("w") as f:
            print(
                json.dumps(
                    dict(
                        question=q["question"].upper(),
                        source="synthetic",
                        docs={"1": "probe"},
                        gold=[1],
                        k=20,
                    )
                ),
                file=f,
                flush=True,
            )
            with self.assertRaisesRegex(ValueError, "holdout"):
                load([f.name])

    def test_learning(self):
        import torch
        from policy import Policy
        from transformers import Qwen3Config, Qwen3ForCausalLM

        pol = Policy.__new__(Policy)
        pol.device = "cpu"
        pol.model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
            )
        )
        pol.symbols = {str(i): i for i in range(10)}
        pol.symbols.update({",": 10, "end": 11})
        pol.encode = lambda s: [13]
        pol.supervised([21, 22], [13, 1, 11]).backward()
        pol.model.zero_grad()
        ids, tr = pol.sample([21, 22], 100, 10)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(set(ids) <= set(range(1, 101)))
        loss = pol.objective(tr, 1.0)
        self.assertAlmostEqual(loss.item(), -1.0, places=4)
        loss.backward()
        self.assertGreater(
            torch.nn.utils.clip_grad_norm_(pol.model.parameters(), 1).item(), 0
        )


if __name__ == "__main__":
    unittest.main()
