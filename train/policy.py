"""Qwen3 list selection with a token grammar shared by sampling and policy gradients."""

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def display(q, pool, rng):
    order = list(pool)
    rng.shuffle(order)
    labels = list(range(1, len(order) + 1))
    rng.shuffle(labels)
    mapping = dict(zip(labels, order))
    lines = [f"[{i}] {q['docs'][d]}" for i, d in mapping.items()]
    prompt = (
        f"Select evidence needed to answer the question. Include indirect links and all relevant events. "
        f"List at most {q['k']} IDs in reasoning order. Return only <ids>17,4</ids> or <ids></ids> if none.\n"
        f"Question: {q['question']}\n"
        + "\n".join(lines)
        + f"\nQuestion: {q['question']}"
    )
    return prompt, mapping


def target(gold, mapping, k):
    rev = {d: i for i, d in mapping.items()}
    return "<ids>" + ",".join([str(rev[d]) for d in gold if d in rev][:k]) + "</ids>"


def cpu_base(path):
    """Stream one local Qwen3 block at a time to limit peak RSS on CPU."""
    import json
    from pathlib import Path

    from safetensors import safe_open

    class FrozenLinear(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.register_buffer("weight", w)

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight.float())

    from transformers import AutoConfig

    path = Path(path)
    config = AutoConfig.from_pretrained(path)
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        base = AutoModelForCausalLM.from_config(config)
    index = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def read(name):
        with safe_open(path / index[name], framework="pt") as f:
            return f.get_tensor(name).clone()

    for i, layer in enumerate(base.model.layers):
        for n, p in list(layer.named_parameters()):
            module_name, _, attr = n.rpartition(".")
            module = layer.get_submodule(module_name)
            w = read(f"model.layers.{i}." + n)
            if i < len(base.model.layers) - 1 and isinstance(module, torch.nn.Linear):
                parent, _, child = module_name.rpartition(".")
                setattr(layer.get_submodule(parent), child, FrozenLinear(w))
            else:
                setattr(
                    module, attr, torch.nn.Parameter(w.float(), requires_grad=False)
                )
    base.model.norm.weight = torch.nn.Parameter(
        read("model.norm.weight").float(), requires_grad=False
    )
    base.model.embed_tokens.weight = torch.nn.Parameter(
        read("model.embed_tokens.weight"), requires_grad=False
    )
    base.model.embed_tokens.register_forward_hook(lambda mod, inp, out: out.float())

    class Head(torch.nn.Module):
        def __init__(self, w):
            super().__init__()
            self.weight = w

        def forward(self, x):
            return torch.cat(
                [
                    torch.nn.functional.linear(x, w.float())
                    for w in self.weight.split(4096)
                ],
                -1,
            )

    base.lm_head = Head(base.model.embed_tokens.weight)
    base.model.rotary_emb = type(base.model.rotary_emb)(config=config, device="cpu")
    return base


class Policy:
    def __init__(self, a, train=True):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.context = a.context
        self.tok = AutoTokenizer.from_pretrained(a.model)
        if self.device == "cpu" and getattr(a, "cpu_stream", False):
            if train and not a.last_layer:
                raise ValueError("CPU streaming needs --last-layer")
            base = cpu_base(a.model)
        else:
            dtype = (
                torch.float32
                if self.device == "cpu"
                else (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )
            )
            base = AutoModelForCausalLM.from_pretrained(
                a.model, dtype=dtype, attn_implementation="sdpa"
            )
        if a.context > base.config.max_position_embeddings:
            raise ValueError("context exceeds model")
        if a.adapter:
            self.model = PeftModel.from_pretrained(base, a.adapter, is_trainable=train)
        elif train:
            config = LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.0,
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "v_proj"],
                layers_to_transform=[base.config.num_hidden_layers - 1]
                if a.last_layer
                else None,
            )
            self.model = get_peft_model(base, config)
        else:
            self.model = base
        self.model.to(self.device)
        if train and not a.last_layer:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.symbols = {s: self.encode(s)[0] for s in "0123456789,"}
        self.symbols["end"] = self.encode("</ids>")[0]
        assert all(len(self.encode(s)) == 1 for s in "0123456789,")
        self.model.eval()

    def encode(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def prompt(self, q, pool, rng):
        text, m = display(q, pool, rng)
        p = self.tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return p, m

    def tensor(self, x):
        return torch.tensor([x], device=self.device)

    def supervised(self, p, y):
        self.model.train()
        ids = self.tensor(p + y)
        logits = (
            self.model(ids[:, :-1], use_cache=False, logits_to_keep=len(y))
            .logits[0]
            .float()
        )
        return torch.nn.functional.cross_entropy(logits, ids[0, -len(y) :])

    @torch.no_grad()
    def sample(self, p, n, k, greedy=False):
        # Only branch tokens have nonzero log-probability. Forced prefix/suffix are deterministic.
        self.model.eval()
        x = p + self.encode("<ids>")
        opts = {str(i) for i in range(1, n + 1)}
        prefix = ""
        chosen = []
        trace = []
        cache = None
        start = 0
        while True:
            allowed = {
                s[len(prefix)]
                for s in opts
                if s.startswith(prefix) and len(s) > len(prefix)
            }
            if prefix in opts:
                allowed.add("end")
                if len(chosen) + 1 < min(n, k):
                    allowed.add(",")
            if not prefix and not chosen:
                allowed.add("end")
            names = sorted(allowed)
            tokens = [self.symbols[t] for t in names]
            j = 0
            if len(tokens) > 1:
                out = self.model(
                    self.tensor(x[start:]),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = out.past_key_values
                start = len(x)
                lp = out.logits[0, -1, tokens].float().log_softmax(0)
                j = int(
                    lp.argmax() if greedy else torch.multinomial(lp.exp(), 1).item()
                )
                trace.append(
                    (len(x) - 1, tokens, j, lp[j].item(), -(lp * lp.exp()).sum().item())
                )
            sym = names[j]
            if sym == "end":
                if prefix:
                    chosen.append(int(prefix))
                break
            x.append(tokens[j])
            if sym == ",":
                opts.remove(prefix)
                chosen.append(int(prefix))
                prefix = ""
            else:
                prefix += sym
        return chosen, (x, trace)

    def objective(self, rollout, adv):
        self.model.train()
        x, tr = rollout
        pos, sets, j, old, _ = zip(*tr)
        # Compute the vocabulary projection only for completion tokens.
        logits = self.model(
            self.tensor(x), use_cache=False, logits_to_keep=len(x) - pos[0]
        ).logits[0]
        lp = torch.stack(
            [
                logits[t - pos[0], s].float().log_softmax(0)[i]
                for t, s, i in zip(pos, sets, j)
            ]
        )
        ratio = (lp - lp.new_tensor(old)).exp()
        return -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()

    def predict(self, q, pool, rng):
        p, m = self.prompt(q, pool, rng)

        def choose(p, m):
            if len(p) + 128 > self.context:
                raise ValueError("Context too small even for carry and one block")
            ids, _ = self.sample(p, len(m), q["k"], True)
            return [m[i] for i in ids]

        if len(p) + 128 <= self.context:
            return choose(p, m), 1
        todo = list(pool)
        rng.shuffle(todo)
        selected = []
        windows = 0
        while todo:
            count = min(28, len(todo))
            while True:
                p, m = self.prompt(q, selected + todo[:count], rng)
                if len(p) + 128 <= self.context or count == 1:
                    break
                count = max(1, count // 2)
            selected = choose(p, m)
            del todo[:count]
            windows += 1
        return selected, windows
