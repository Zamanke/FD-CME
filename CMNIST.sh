#!/bin/bash
#SBATCH --job-name=CMNIST
#SBATCH --partition=gpu,gpu_lowp
#SBATCH --exclude=gpu-380-[10,12-14],gpu-350-04
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/nfs/ghome/live/zamanke/FD-CME/logs/%x_%j.out
#SBATCH --error=/nfs/ghome/live/zamanke/FD-CME/logs/%x_%j.err
#SBATCH --mail-type=END,FAIL,REQUEUE,TIME_LIMIT
#SBATCH --mail-user=zaman.keinath-esmail.25@ucl.ac.uk

# The job runs on whichever partition can start it first. It needs about 10 GB of GPU memory, and the flow is in single precision,
# so any GPU will do except those on the excluded nodes: the P5000s, which are too old for recent versions of JAX, and the
# RTX 2080s, which only have 8 GB. gpu-380-13 is a bad node.
# Finished runs are checkpointed, so a preempted or timed-out job continues where it stopped.
#
# Usage: sbatch CMNIST.sh --DGPs cmnist_scalar --method histgbm --kw my_name
#        sbatch CMNIST.sh --DGPs cmnist_image --sampler imq_euler --kw my_name
#        sbatch CMNIST.sh --DGPs cmnist_image --sampler riesz_adamw --plugin --kw my_name
# Run "python run_CMNIST_experiment.py --help" for all options. Options given here override the ones below.
# --kw names the checkpoint, results and image files, so no two jobs may share it.
#
# MNIST must be downloaded first, by running "python image_DGPs.py" once on a machine with internet access.
# The propensities must be cached first, with cache_prop.sh. If any are missing, this job stops straight away and writes
# the commands that cache them to its .err file. "python run_CMNIST_experiment.py ..." does the same without a job.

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

python run_CMNIST_experiment.py \
    --n 10000 --n_seeds 10 \
    "$@"
