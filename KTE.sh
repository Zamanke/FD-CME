#!/bin/bash
#SBATCH --job-name=KTE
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

# The excluded nodes have L40S GPUs, which are slow in double precision.
# Finished seeds are checkpointed, so a preempted or timed-out job continues where it stopped.
#
# Usage: sbatch KTE.sh --exp calibration --DGPs null_AM null_MY null_none --effects 1 --kw my_name
#        sbatch KTE.sh --exp power --DGPs mean --effects 0.125 0.25 0.5 --kw mean
#        sbatch KTE.sh --exp confounding --DGPs mean --effects 0.25 --u_scales 0 0.5 1 2 --kw mean
#        sbatch KTE.sh --exp 4 --DGPs mean --effects 0.25 --KRR_rates 1 0.5 --prop_rates 1 0.5 --kw mean
# Add --n_folds 5 --within_halves to crossfit inside each half of the data separately, as submit_experiments.sh does.
# Run "python run_KTE_experiment.py --help" for all options. Options given here override the ones below.
# --exp and --kw name the checkpoint and results files, so no two jobs may share both.
#
# The propensities must be cached first, with cache_prop.sh. If any are missing, this job stops straight away and writes
# the commands that cache them to its .err file. "python run_KTE_experiment.py ..." does the same without a job.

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

python run_KTE_experiment.py \
    --n_list 250 500 1000 2000 4000 --n_seeds 500 \
    "$@"
