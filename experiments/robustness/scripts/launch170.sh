#!/bin/bash
# ChatSpatial 1.7.0 rerun of experiment A, SpaGCN and BANKSY units only (arseven login node).
# Same conda env as dlpfc155 (chatspatial_expA_155: spagcn-modern 1.4.0, scikit-learn 1.9.1),
# with the 1.7.0 source (fix/audit-2026-11 6cfea3c) first on PYTHONPATH.
# Task files: make_tasks170.py (copy of the dlpfc155/platforms155 spagcn/banksy tasks; seeds).
set -euo pipefail
ROOT=$CHATSPATIAL_WORK_DIR/chatspatial_expA
export EXPA_ENV=$CHATSPATIAL_WORK_DIR/conda_envs/chatspatial_expA_155
export EXPA_PYTHONPATH_PREFIX=$ROOT/overlays/chatspatial170
export EXPA_CACHE=$ROOT/cache/train170
export EXPA_TIMEOUT=3600
cd "$ROOT/scripts"
J1=$(sbatch --parsable --export=ALL --array=0-143%48 -c 4 --mem=24G --time=08:00:00 --job-name=expA_dlpfc170 run_array.sbatch dlpfc170)
J2=$(sbatch --parsable --export=ALL --array=0-21%22 -c 4 --mem=48G --time=1-00:00:00 --job-name=expA_platforms170 run_array.sbatch platforms170)
J3=$(sbatch --parsable --export=ALL --dependency=afterany:$J1 noise170.sbatch)
J4=$(sbatch --parsable --export=ALL --array=0-11 -c 4 --mem=24G --time=08:00:00 --job-name=expA_seeds170_spagcn run_array.sbatch seeds170_spagcn)
for s in 7 2026; do
  EXPA_PYTHONPATH_PREFIX=$ROOT/overlays/chatspatial170:$ROOT/scripts/seed_hook EXPA_BANKSY_SEED=$s \
    sbatch --parsable --export=ALL,EXPA_BANKSY_SEED=$s,EXPA_PYTHONPATH_PREFIX=$ROOT/overlays/chatspatial170:$ROOT/scripts/seed_hook \
    --array=0-11 -c 4 --mem=24G --time=08:00:00 --job-name=expA_seeds170_banksy$s run_array.sbatch seeds170_banksy$s
done
echo "dlpfc170 $J1 | platforms170 $J2 | select+noise170 $J3 | seeds spagcn $J4"
