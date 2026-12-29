#!/bin/bash
#SBATCH -A group-davidnidever
#SBATCH -p unsafe
#SBATCH --requeue
#SBATCH -J chronos-synth2
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 24:00:00
#SBATCH -o logs/%x_%A_%a.log
# Generic runner: env OUTDIR, I0, I1 (case id range), NT (number of array tasks),
# plus CHRONOS_BINARIES / CHRONOS_MCMC / CHRONOS_KINDS / CHRONOS_BANDSETS.
# Each task takes every NT-th case in [I0,I1) so slow cases spread out.
export PYTHONNOUSERSITE=1
export PYTHONPATH=$HOME/projects/dlnpyutils:/home/group/davidnidever/chronos/${REPO:-repo}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /home/group/davidnidever/chronos/synth
PY=/home/group/davidnidever/doppler_validation/env/bin/python
for ((i=I0+SLURM_ARRAY_TASK_ID; i<I1; i+=NT)); do
  $PY run_case.py cases.txt $OUTDIR $i $((i+1))
done
