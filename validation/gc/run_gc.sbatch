#!/bin/bash
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -J chronos-gc
#SBATCH --array=0-46
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 8:00:00
#SBATCH -o logs/%A_%a.log
export PYTHONNOUSERSITE=1
export PYTHONPATH=$HOME/projects/dlnpyutils:/home/group/davidnidever/chronos/repo
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
cd /home/group/davidnidever/chronos/gc
CL=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" clusters.txt)
/home/group/davidnidever/doppler_validation/env/bin/python run_gc.py cats out $CL
