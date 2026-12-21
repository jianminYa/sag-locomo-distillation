"""Count source questions and normalized overlaps before any train-time sampling."""

import sys
from collections import Counter
from pathlib import Path

from build import source
from common import forbidden, key

if __name__ == "__main__":
    holdout = forbidden()
    seen = set()
    for file in sys.argv[1:]:
        stats = Counter()
        for q, docs, gold, typ in source(Path(file)):
            k = key(q)
            stats["total"] += 1
            if k in holdout:
                stats["holdout"] += 1
            elif k in seen:
                stats["duplicate"] += 1
            elif not gold or not set(gold) <= docs.keys():
                stats["missing"] += 1
            else:
                seen.add(k)
                stats["usable"] += 1
        print(Path(file).name, stats, flush=True)
