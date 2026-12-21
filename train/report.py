"""Append full, paired evaluation runs to an experiment report."""

import json
import sys
from pathlib import Path


def report(root):
    raw = {}
    lines = [
        "## 模型实测（自动汇总）",
        "",
        "AE 和 Recall 单位为 %。配对列依次为模型独赢、独输和双侧精确 p 值。维基 K=20 的 JEV 参照仅有 10 条。",
        "",
        "|阶段|数据|划分|池|K|题数|AE|Recall|对 JEV|对 RRF|GPU|秒/题|题/秒|窗口题数|",
        "|---|---|---|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|",
    ]
    for file in sorted(root.glob("*/*.metrics.json")):
        d = json.loads(file.read_text())
        name = file.parent.name
        n = d["n"]
        dataset = d["dataset"]
        if n != {"dev": 68, "test": 533, "all": 1000}[d["split"]]:
            continue
        ae, rec = d["selector"]

        def test(key):
            b, c, p = d[key]
            return f"{b}/{c} p={p:.3g}"

        lines.append(
            f"|{name}|{dataset}|{d['split']}|{d['pool']}|{d['k']}|{n}|{ae:.2f}|{rec:.2f}|{test('vs_jev')}|{test('vs_rrf')}|{d['device']}|{d['seconds']:.3f}|{d['qps']:.3f}|{d['windowed']}|"
        )
        if dataset == "locomo" and d["split"] == "test":
            raw.setdefault((d["pool"], d["k"]), {})[name] = ae
    for (pool, k), values in raw.items():
        if "wiki" in values and "mixed" in values:
            lines.extend(
                [
                    "",
                    f"LoCoMo {pool} K={k} 加入对话后 AE 变化 {values['mixed'] - values['wiki']:+.2f} 个百分点。",
                ]
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    path = Path(sys.argv[2])
    path.parent.mkdir(parents=True, exist_ok=True)
    base = (
        path.read_text().split("## 模型实测（自动汇总）")[0]
        if path.exists()
        else "# 挑选器实验\n\n"
    )
    path.write_text(base + report(Path(sys.argv[1])))
