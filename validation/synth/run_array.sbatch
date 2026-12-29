#!/bin/bash
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -J chronos-synth
#SBATCH --array=0-79
#SBATCH -c 1
#SBATCH --mem=3G
#SBATCH -t 12:00:00
#SBATCH -o logs/%A_%a.log
# 700 cases split over 80 tasks (~9 cases each, ~4 min per case)
export PYTHONNOUSERSITE=1
export PYTHONPATH=$HOME/projects/dlnpyutils:/home/group/davidnidever/chronos/repo
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /home/group/davidnidever/chronos/synth
N=$(grep -vc '^#' cases.txt)
PER=$(( (N + 79) / 80 ))
I0=$(( SLURM_ARRAY_TASK_ID * PER ))
I1=$(( I0 + PER ))
${PYTHON:-python3} run_case.py cases.txt out $I0 $I1
