#!/bin/bash
# Final evaluation of the 1.7.0 stages (compute node). -> results/eval_v170.txt, results/figA_export170/
set -uo pipefail
ROOT=$CHATSPATIAL_WORK_DIR/chatspatial_expA
cd $ROOT/scripts
for s in dlpfc170 noise170 platforms170; do python incomplete_tasks.py $s; done
python combine170.py platforms155 platforms170
python combine170.py noise155 noise170
python evaluate.py dlpfc170 noise170 platforms170 > ../results/eval_v170.txt 2>&1
python pooled.py dlpfc170 platforms170 >> ../results/eval_v170.txt 2>&1
python export170.py dlpfc170 noise170 platforms170 figA_export170 _v170
python seeds170_summary.py dlpfc170 ../results/figA_export170/seeds_default_v170.csv > ../results/figA_export170/seeds_summary_v170.txt 2>&1
python - <<'PY'
# the frozen rule must select the same configurations for the unchanged methods
import pandas as pd
a = pd.read_csv("../results/dlpfc155/selection.csv"); b = pd.read_csv("../results/dlpfc170/selection.csv")
k = ["dataset", "section", "method", "strategy", "call_id", "config"]
for m in ["leiden", "louvain", "stagate", "graphst"]:
    x = a[a.method == m][k].sort_values(k).reset_index(drop=True); y = b[b.method == m][k].sort_values(k).reset_index(drop=True)
    print("selection unchanged for", m, x.equals(y))
PY
cat ../results/eval_v170.txt
