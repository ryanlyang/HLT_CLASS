#!/usr/bin/env bash
set -euo pipefail
[[ $# == 5 && "$1" == /* && "$2" == /* && "$3" =~ ^[a-zA-Z0-9_]+$ && "$4" =~ ^[0-9a-f]{64}$ ]]
export PROJECT_DIR="$1"
cd -- "$PROJECT_DIR"
echo "$4  SHA256SUMS" | sha256sum -c -
sha256sum --quiet -c SHA256SUMS
source "$PROJECT_DIR/sbatch/run3_hydra_environment.sh"
export CONDA_PREFIX="${BASE_PY%/bin}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export PYTHONNOUSERSITE=1 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo TMPDIR=/tmp
echo "Public JetClass-II $3 job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
for ((i=0; i<90; i++)); do
    if [[ -f "$2/jobs/$3.json" ]]; then
        exec "$PY" -I -u -B "$PROJECT_DIR/scripts/jetclass2_six_worker.py" "$2" "$3" "$4" "$5"
    fi
    sleep 1
done
echo 'No registered Slurm job receipt' >&2
exit 1
