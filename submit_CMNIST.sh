#!/bin/bash
# Submits every CMNIST experiment as separate jobs that run in parallel. For each DGP:
#     the MMD flow for Y(1) and Y(0), one job for each sampler
#     the KTE under the null, and the KTE with an effect
# Run on the login node, from the repository:
#     bash submit_CMNIST.sh a100                       every DGP, with the KTE jobs on the a100 partition
#     bash submit_CMNIST.sh gpu_lowp cmnist_scalar     only this DGP, with the KTE jobs on gpu_lowp
#     bash submit_CMNIST.sh a100,gpu_lowp              each KTE job on whichever partition can start it first
# The KTE is in double precision, so it needs an A100, H100 or H200. The flow can use slower GPUs: CMNIST.sh chooses its
# partitions.
#
# The caching jobs run in parallel, as they write to different files. Each experiment starts once its own caching jobs have
# finished. If a job fails or times out, cancel whatever is still queued or running for that DGP and run this script again
# for that DGP only. Cached propensities are reused, unfinished experiments continue from their checkpoints, and
# experiments that already have a results file are skipped. Delete that file to run one again.
set -e

N=10000                                 # sample size n: there are 2n = 20000 data points
SEEDS=10
NULL_SEEDS=100                          # of the KTE under the null: 10 are too few to tell whether it rejects 5% of the time
U=3                                     # u_scale
EFFECT=1                                # of every experiment except the KTE under the null
NULL=MY                                 # A does not affect M. The alternatives are AM and none, see image_DGPs.py
SAMPLERS="riesz_euler imq_euler riesz_adamw"

# Every experiment uses the Nystrom estimator. More landmarks than these hardly change the results at n=10000
FLOW_LANDMARKS="--n_landmarks 1000"
KTE_LANDMARKS="--n_landmarks 500 --n_landmarks_Y 500"

FLOW_FOLDS="--n_folds 1"                # no crossfitting
KTE_FOLDS="--n_folds 5 --within_halves" # as in submit_experiments.sh

# The first argument is the partition for the KTE jobs, and the rest are DGPs
partition=$1
case $partition in
    a100|a100,gpu_lowp|gpu_lowp,a100) time=05:00:00 ;;
    gpu_lowp) time=03:00:00 ;;          # H100s and H200s: KTE.sh excludes the L40S nodes
    *) echo "usage: bash submit_CMNIST.sh a100|gpu_lowp|a100,gpu_lowp [DGPs]"; exit 1 ;;
esac
shift                                   # drop the partition, leaving only the DGPs

selected=${*:-cmnist_scalar cmnist_image}
for DGP in $selected; do
    case $DGP in cmnist_scalar|cmnist_image) ;; *) echo "unknown DGP $DGP"; exit 1 ;; esac
done

# The jobs may have no internet access, and must not all download it at once
if [ ! -e data/mnist.npz ]; then echo "MNIST is missing: run \"python image_DGPs.py\" first"; exit 1; fi

cache() {
    sbatch --parsable --mem=$memory cache_prop.sh --n_list $N --u_scales $U --x_method $method --mx_method $method "$@"
}
gpu() {         # usage: gpu results_file [sbatch options] script arguments
    if [ -e "$1" ]; then echo "skipped, results exist: $1"; else sbatch --dependency=afterok:$after "${@:2}"; fi
}

for DGP in $selected; do
    case $DGP in
        cmnist_scalar) method=histgbm;  memory=16G; null_memory=16G ;;
        cmnist_image)  method=logistic; memory=32G; null_memory=64G ;;  # boosted trees are too slow on pixels
    esac

    # ---------- The flow ----------
    after=$(cache --DGP $DGP --effects $EFFECT --n_seeds $SEEDS $FLOW_FOLDS)
    flow="CMNIST.sh --DGPs $DGP --effect $EFFECT --u_scale $U --n $N --a0s 0 1 --n_seeds $SEEDS --method $method $FLOW_FOLDS"
    flow="$flow --estimator nystrom $FLOW_LANDMARKS"
    for sampler in $SAMPLERS; do
        options=""
        if [ $sampler = riesz_euler ]; then options="--plugin"; fi      # compare with the plug-in target for one sampler
        gpu results/CMNIST/${DGP}_$sampler.pkl $flow --sampler $sampler --kw ${DGP}_$sampler $options
    done

    # ---------- The KTE ----------
    kte="--partition=$partition --time=$time KTE.sh --tests nystrom --n_list $N --u_scales $U --x_method $method --mx_method $method $KTE_FOLDS $KTE_LANDMARKS"
    null=${DGP}_null_$NULL
    after=$(memory=$null_memory cache --DGP $null --n_seeds $NULL_SEEDS --no_full $KTE_FOLDS)
    gpu results/KTE/ecalibration_$null.pkl $kte --exp calibration --DGPs $null --n_seeds $NULL_SEEDS --kw $null

    after=$(cache --DGP $DGP --effects $EFFECT --n_seeds $SEEDS --no_full $KTE_FOLDS)
    gpu results/KTE/epower_$DGP.pkl $kte --exp power --DGPs $DGP --effects $EFFECT --n_seeds $SEEDS --kw $DGP
done
