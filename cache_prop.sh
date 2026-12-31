#!/bin/bash
#SBATCH --job-name=cache_prop
#SBATCH --partition=cpu_backfill
#SBATCH --exclude=gpu-380-13
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs/ghome/live/zamanke/FD-CME/logs/%x_%j.out
#SBATCH --error=/nfs/ghome/live/zamanke/FD-CME/logs/%x_%j.err
#SBATCH --mail-type=END,FAIL,TIME_LIMIT
#SBATCH --mail-user=zaman.keinath-esmail.25@ucl.ac.uk

# Set up the environment, stopping if anything fails
module load miniconda || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh" || exit 1
conda activate FD-CME || { echo "conda activate failed" >&2; exit 1; }

# One thread per worker process
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cd /nfs/ghome/live/zamanke/FD-CME || exit 1

# Check the packages import, and record the versions used
python -c "import sys, sklearn, jax, joblib; print(sys.executable, sklearn.__version__)" || exit 1

python cache_propensities.py --DGP univariate \
    --n_list 1000 2000 4000 8000 --n_seeds 200 \
    --n_jobs $((SLURM_CPUS_PER_TASK / 2)) \
    "$@"
