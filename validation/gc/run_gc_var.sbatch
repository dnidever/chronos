#!/bin/bash
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -J chronos-gcv
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 8:00:00
#SBATCH -o logs/%x_%A_%a.log
# env: LIST (cluster list file), OUTDIR, plus CHRONOS_GMAX / CHRONOS_BINARIES
export PYTHONNOUSERSITE=1
export PYTHONPATH=$HOME/projects/dlnpyutils:/home/group/davidnidever/chronos/repo_dev
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
cd /home/group/davidnidever/chronos/gc
CL=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" $LIST)
/home/group/davidnidever/doppler_validation/env/bin/python run_gc.py cats $OUTDIR $CL
