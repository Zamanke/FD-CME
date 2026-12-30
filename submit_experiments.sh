#!/bin/bash
# Submits every convergence and KTE experiment. Run on the login node, from the repository:
#     bash submit_experiments.sh a100                     every DGP, with the GPU jobs on the a100 partition
#     bash submit_experiments.sh gpu_lowp mean null_AM    only these DGPs, with the GPU jobs on gpu_lowp
#     bash submit_experiments.sh a100,gpu_lowp mean       each GPU job on whichever partition can start it first
#
# For each DGP, the caching jobs run one after the other, as they can write to the same files. Its experiments start once
# they have all finished. If a job fails or times out, cancel whatever is still queued or running for that DGP and run this
# script again for that DGP only. Cached propensities are reused, unfinished experiments continue from their checkpoints,
# and experiments that already have a results file are skipped. Delete that file to run one again.
set -e

LARGE="1000 2000 4000 8000"             # convergence and misspecification
SMALL="250 500 1000 2000 4000"          # calibration and power
U=0.5                                   # u_scale of every experiment that does not vary it
CONFOUNDING="0 0.5 1 2"                 # u_scales of the experiments that do; must include U
SEEDS=500                               # KTE experiments
CONV_SEEDS=200                          # convergence experiments

# Crossfitting of the KTE experiments: 5 folds inside each half of the data. TAG is added to the names of the results files.
# For the original version, where each half's nuisances are fitted on the other half, use CROSSFIT="--n_folds 2" and TAG=""
CROSSFIT="--n_folds 5 --within_halves"
TAG="_within"

# The first argument is the partition for the GPU jobs, and the rest are DGPs
partition=$1
case $partition in
    a100|a100,gpu_lowp|gpu_lowp,a100) time=05:00:00 ;;
    gpu_lowp) time=03:00:00 ;;          # H100s and H200s: KTE.sh and convergence.sh exclude the L40S nodes
    *) echo "usage: bash submit_experiments.sh a100|gpu_lowp|a100,gpu_lowp [DGPs]"; exit 1 ;;
esac
shift                                   # drop the partition, leaving only the DGPs

cache() { sbatch --parsable ${after:+--dependency=afterok:$after} cache_prop.sh "$@"; }
gpu() {         # usage: gpu results_file script arguments
    if [ -e "$1" ]; then echo "skipped, results exist: $1"; else sbatch --partition=$partition --time=$time --dependency=afterok:$after "${@:2}"; fi
}

selected=${*:-mean variance skewness kurtosis null_AM null_MY null_none}
for DGP in $selected; do
    case $DGP in mean|variance|skewness|kurtosis|null_AM|null_MY|null_none) ;; *) echo "unknown DGP $DGP"; exit 1 ;; esac
done
chosen() { [[ " $selected " == *" $1 "* ]]; }

# ---------- DGP_mean: convergence, power and confounding ----------
if chosen mean; then
    after=""
    after=$(cache --DGP mean --effects 0.25 --n_list $LARGE --n_seeds $CONV_SEEDS --u_scales $CONFOUNDING)
    after=$(cache --DGP mean --effects 0.25 --n_list $LARGE --n_seeds $CONV_SEEDS --u_scales $U --a_x_rate 0.5 --a_mx_rate 0.5)
    for e in 0.125 0.25 0.5; do     # one job for each effect size and u_scale keeps them within the time limit
        after=$(cache --DGP mean --effects $e --n_list $SMALL --n_seeds $SEEDS --u_scales $U --no_full $CROSSFIT)
    done
    for u in $CONFOUNDING; do
        after=$(cache --DGP mean --effects 0.25 --n_list $SMALL --n_seeds $SEEDS --u_scales $u --no_full $CROSSFIT)
    done

    res=results/DGP_mean_effect0.25_d1
    conv="convergence.sh --DGP mean --effect 0.25 --n_list $LARGE --n_seeds $CONV_SEEDS --estimators KRR nystrom"
    gpu $res/e1_misspec.pkl $conv --exp 1 --KRR_rates 1 0.1 --u_scales $U --kw misspec            # rate 1 is the well-specified baseline for all four
    gpu $res/e2_misspec.pkl $conv --exp 2 --KRR_rates 0.1 --prop_rates 0.5 --u_scales $U --kw misspec
    gpu $res/e3_misspec.pkl $conv --exp 3 --prop_rates 0.5 --u_scales $U --kw misspec
    gpu $res/e4_misspec.pkl $conv --exp 4 --KRR_rates 0.1 --prop_rates 0.5 --u_scales $U --kw misspec
    gpu $res/e1_confounding.pkl $conv --exp 1 --KRR_rates 1 --u_scales 0 1 2 --kw confounding           # u_scale 0.5 is the baseline above

    kte="KTE.sh --DGPs mean --n_list $SMALL --n_seeds $SEEDS --kw mean$TAG $CROSSFIT"
    gpu results/KTE/epower_mean$TAG.pkl $kte --exp power --effects 0.125 0.25 0.5 --u_scales $U
    gpu results/KTE/econfounding_mean$TAG.pkl $kte --exp confounding --effects 0.25 --u_scales $CONFOUNDING
fi

# ---------- The other alternatives: power and confounding ----------
for DGP in variance skewness kurtosis; do
    if ! chosen $DGP; then continue; fi          # skip DGPs that were not selected
    case $DGP in
        variance) effects="0.2 0.4 0.8";   effect=0.8 ;;
        skewness) effects="0.15 0.3 0.6";  effect=0.3 ;;
        kurtosis) effects="0.2 0.4 0.8";   effect=0.4 ;;
    esac
    after=""
    for e in $effects; do
        after=$(cache --DGP $DGP --effects $e --n_list $SMALL --n_seeds $SEEDS --u_scales $U --no_full $CROSSFIT)
    done
    for u in $CONFOUNDING; do
        after=$(cache --DGP $DGP --effects $effect --n_list $SMALL --n_seeds $SEEDS --u_scales $u --no_full $CROSSFIT)
    done

    kte="KTE.sh --DGPs $DGP --n_list $SMALL --n_seeds $SEEDS --kw $DGP$TAG $CROSSFIT"
    gpu results/KTE/epower_$DGP$TAG.pkl $kte --exp power --effects $effects --u_scales $U
    gpu results/KTE/econfounding_$DGP$TAG.pkl $kte --exp confounding --effects $effect --u_scales $CONFOUNDING
done

# ---------- The nulls: calibration, with and without confounding, and under misspecification ----------
for DGP in null_AM null_MY null_none; do
    if ! chosen $DGP; then continue; fi          # skip DGPs that were not selected
    effects=""
    if [ $DGP = null_AM ]; then effects="--effects 1"; fi       # the only null with an effect size (of A on M)
    after=""
    for u in $CONFOUNDING; do
        after=$(cache --DGP $DGP $effects --n_list $SMALL --n_seeds $SEEDS --u_scales $u --no_full $CROSSFIT)
    done
    after=$(cache --DGP $DGP $effects --n_list $LARGE --n_seeds $SEEDS --u_scales $U --no_full $CROSSFIT)
    after=$(cache --DGP $DGP $effects --n_list $LARGE --n_seeds $SEEDS --u_scales $U --a_x_rate 0.5 --a_mx_rate 0.5 --no_full $CROSSFIT)

    kte="KTE.sh --DGPs $DGP $effects --n_seeds $SEEDS --kw $DGP$TAG $CROSSFIT"
    gpu results/KTE/ecalibration_$DGP$TAG.pkl $kte --exp calibration --n_list $SMALL --u_scales $CONFOUNDING
    gpu results/KTE/e1_$DGP$TAG.pkl $kte --exp 1 --u_scales $U --n_list $LARGE --KRR_rates 1 0.1          # rate 1 is the well-specified baseline for all four
    gpu results/KTE/e2_$DGP$TAG.pkl $kte --exp 2 --u_scales $U --n_list $LARGE --KRR_rates 0.1 --prop_rates 0.5
    gpu results/KTE/e3_$DGP$TAG.pkl $kte --exp 3 --u_scales $U --n_list $LARGE --prop_rates 0.5
    gpu results/KTE/e4_$DGP$TAG.pkl $kte --exp 4 --u_scales $U --n_list $LARGE --KRR_rates 0.1 --prop_rates 0.5
done
