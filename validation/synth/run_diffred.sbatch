#!/bin/bash
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -J chronos-dr
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%A_%a.log
export PYTHONNOUSERSITE=1
export PYTHONPATH=$HOME/projects/dlnpyutils:/home/group/davidnidever/chronos/repo_dev
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /home/group/davidnidever/chronos/synth
/home/group/davidnidever/doppler_validation/env/bin/python test_diffred.py out_dr $SLURM_ARRAY_TASK_ID $((SLURM_ARRAY_TASK_ID+1))
