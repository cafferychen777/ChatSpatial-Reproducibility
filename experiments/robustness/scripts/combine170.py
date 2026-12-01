#!/usr/bin/env python3
"""Fill the 1.7.0 stages with the unchanged rows of the old stages.

Only SpaGCN and BANKSY changed between the benchmark release and 1.7.0, so the
task CSVs of leiden, louvain, stagate and graphst are copied (CSV only, no labels)
from OLD to NEW at the same relative path; the analysis scripts then read one
combined stage.  Usage: combine170.py OLD NEW   (e.g. dlpfc155 dlpfc170)
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

AFFECTED = {"spagcn", "banksy"}
old, new = sys.argv[1], sys.argv[2]
src, dst = C.ROOT / "results" / old, C.ROOT / "results" / new
n = 0
for f in sorted(src.rglob("task_*.csv")):
    if f.parent.name in AFFECTED:
        continue
    out = dst / f.relative_to(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(f, out)
    n += 1
print(f"{old} -> {new}: copied {n} unchanged task CSVs")
