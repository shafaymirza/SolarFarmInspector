"""Count labels per split/class in a YOLO dataset (and whether they are boxes or polygons)."""
import sys
from collections import Counter
from pathlib import Path

import yaml

root = Path(sys.argv[1])
names = yaml.safe_load(open(root / "data.yaml"))["names"]
for s in ["train", "valid", "test"]:
    c, n, kinds = Counter(), 0, Counter()
    for f in (root / s / "labels").glob("*.txt"):
        n += 1
        for l in f.read_text().splitlines():
            p = l.split()
            if p:
                c[names[int(p[0])]] += 1
                kinds["box" if len(p) == 5 else "poly"] += 1
    print(s, n, dict(c), dict(kinds))
