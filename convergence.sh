#!/bin/bash
#SBATCH --job-name=convergence
#SBATCH --partition=gpu_lowp
#SBATCH --exclude=gpu-sr675-[31-33]
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/nfs/ghome/live/zamanke/FD-CME/logs/%x_%j.out
#SBATCH --error=/nfs/ghome/live/zamanke/FD-CME/logs/%x_%j.err
#SBATCH --mail-type=END,FAIL,REQUEUE,TIME_LIMIT
#SBATCH --mail-user=zaman.keinath-esmail.25@ucl.ac.uk

# The excluded nodes have L40S GPUs (45 GB), too small for n=16000 and slow in double precision.
# Finished seeds are checkpointed, so a preempted or timed-out job continues where it stopped.
# Usage: sbatch convergence.sh --exp 1 --KRR_rates 1 --u_scales 0 --kw my_name
#        sbatch convergence.sh --exp 1 --KRR_rates 1 --estimators nystrom --n_landmarks 300 450 650 900 1300 --kw my_name
# Use a different --kw for each job, as it names the checkpoint and results files.
# The propensities must be cached first, with cache_prop.sh. If any are missing, this job stops straight away and writes
# the commands that cache them to its .err file. "python run_convergence_experiment.py ..." does the same without a job.

# Set up the environment, stopping if anything fails
module load miniconda || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh" || exit 1
conda activate FD-CME || { echo "conda activate failed" >&2; exit 1; }

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Let JAX use most of the GPU's memory (the default is 75%)
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95

cd /nfs/ghome/live/zamanke/FD-CME || exit 1

# Stop if JAX cannot see the GPU, rather than silently running on the CPU
python -c "import jax, sklearn; d = jax.devices()[0]; print(d.device_kind, jax.__version__, sklearn.__version__); assert d.platform == 'gpu', 'JAX cannot see a GPU'" || exit 1

python run_convergence_experiment.py --DGP univariate \
    --n_list 1000 2000 4000 8000 16000 --n_seeds 200 \
    "$@"

