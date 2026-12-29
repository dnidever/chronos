#!/bin/bash
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -J chronos-mis
#SBATCH --array=0-49
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 24:00:00
#SBATCH -o logs/%A_%a.log
export PYTHONNOUSERSITE=1
export PYTHONPATH=$HOME/projects/dlnpyutils:/home/group/davidnidever/chronos/repo_dev
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /home/group/davidnidever/chronos/mismatch
PY=/home/group/davidnidever/doppler_validation/env/bin/python
if [ ! -s mist_decam_grid.fits ]; then echo "no MIST grid"; exit 1; fi
for ((i=SLURM_ARRAY_TASK_ID; i<400; i+=50)); do
  $PY run_mismatch.py cases.txt mist_decam_grid.fits out $i $((i+1))
done
