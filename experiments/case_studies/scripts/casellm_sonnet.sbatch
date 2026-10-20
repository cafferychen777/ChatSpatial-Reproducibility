#!/bin/bash
#SBATCH -J casellm_sonnet
#SBATCH -p medium
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 20:00:00
#SBATCH -o logs/%x_%j.out
# One Claude Sonnet 5.5-driven case-study run on an arseven compute node: the ChatSpatial MCP server (env
# chatspatial_v157 with R/CellChat/spacexr, working-tree snapshot on PYTHONPATH) over stdio, the Anthropic client
# (anthropic 0.97.0 from expBX/pylib, as the benchmark) in the same process tree. Then table collection and statistics.
# Outputs go straight to scratch (a job killed at the time limit keeps its transcript); temporary files on /tmp.
# Usage: sbatch casellm_sonnet.sbatch {oscc|hgsoc} TAG
set -uo pipefail
STUDY=${1:?study}; TAG=${2:?tag}
S=${CHATSPATIAL_WORK_DIR:?set CHATSPATIAL_WORK_DIR to the cluster work directory}
B=$S/casellm
source ~/miniconda3/etc/profile.d/conda.sh
conda activate $S/conda_envs/chatspatial_v157
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export R_LIBS_USER=$S/expB/no_user_rlib R_LIBS= R_ENVIRON_USER=/dev/null R_PROFILE_USER=/dev/null
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMBA_NUM_THREADS=16
R=$B/runs/${STUDY}_sonnet_${TAG}
[ -e $R ] && { echo "EXISTS $R (not overwritten)"; exit 1; }
L=/tmp/casellm_${SLURM_JOB_ID}
mkdir -p $R/exports $L/tmp/numba
export TMPDIR=$L/tmp NUMBA_CACHE_DIR=$L/tmp/numba CHATSPATIAL_OUTPUT_DIR=$L/chatspatial_output CHATSPATIAL_CACHE_DIR=$L/tmp/cs_cache
export CASELLM_SERVER_PYTHONPATH=$B/code
REQ=$B/requests/requests_${STUDY}.json; [ -f $B/requests/requests_${STUDY}_${TAG}.json ] && REQ=$B/requests/requests_${STUDY}_${TAG}.json
sed -e "s#{DATA}#$B/data#g" -e "s#{OUT}#$R/exports#g" $REQ > $R/requests_rendered.json
echo "job=$SLURM_JOB_ID host=$(hostname) start=$(date -Is) study=$STUDY tag=$TAG requests=$REQ code_snapshot=$(cat $B/code/SNAPSHOT_TIME)"
PYTHONPATH=$B/code:$S/expBX/pylib python $B/scripts/casellm_sonnet.py --requests $R/requests_rendered.json \
  --out_dir $R --ledger $B/spend_ledger.jsonl > $R/client.log 2>&1
tail -3 $R/client.log
PYTHONPATH=$B/code python -W ignore $B/scripts/casellm_collect.py $STUDY $R $R/tables > $R/collect.log 2>&1 && \
  PYTHONPATH=$B/code python -W ignore $B/scripts/casellm_stats.py $STUDY $R/tables $R/tables/stats > $R/stats.log 2>&1
tail -2 $R/collect.log $R/stats.log
rm -rf $L
echo "RUN_DONE $(date -Is)"
