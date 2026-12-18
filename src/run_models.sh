#!/usr/bin/env bash
# The per-peak linear models and the network, with their evaluation, for both tumor splits (fold = held-out
# patients, type_fold = held-out cancer types). For each split it runs, in order:
#   08_linear_baselines.py, 09_shared_linear.py, and 10_probe_masking.py
#   11_train_network.py for the full network and its three ablations (noprobe, nopc, noseq), 5 folds each
#   for held-out patients only: 11_train_network.py and 12_network_copy_number.py with --train-on-test-peaks
#   (models fullseen and fullcnseen, 5 folds each)
#   13_evaluate.py
#   12_network_copy_number.py (the network with local copy number, 5 folds) and 14_evaluate_copy_number_network.py
# Then it trains two more seeds of the full and no-probes networks on fold 0 of each split (8 runs) and runs
# 15_checks.py. The other models and analyses (20_kernel_ridge.py and later) are run by hand, script by script.
# Needs the outputs of scripts 02 to 07.
# Run from the repo root: bash src/run_models.sh   (about 2 hours on one 16 GB GPU)
# EPOCHS defaults to 1. The learning rate is the default of 11_train_network.py.
# Resumable: finished steps are skipped. JOBS training runs share the GPU (about 3 GB each).
# Stops with an error if a step fails, if any training run leaves no predictions, or if a split's directory already
# holds runs trained with a different EPOCHS.
set -uo pipefail
EPOCHS=${EPOCHS:-1}
JOBS=${JOBS:-2}
PY=${PY:-.venv/bin/python}
LOG=data/processed/logs
VARIANTS="full noprobe nopc noseq"
mkdir -p $LOG
die() { echo "ERROR: $*" >&2; exit 1; }
test -f data/processed/enformer/emb_mean.npy || die "emb_mean.npy missing (04_enformer_embeddings.py has not finished)"
test -f data/processed/atac_qc.tsv || die "atac_qc.tsv missing (05_arrays.py)"
test -f data/processed/arrays/cn.npy || die "arrays/cn.npy missing (06_copy_number_arrays.py)"
test -f data/processed/rna.parquet || die "rna.parquet missing (07_rna.py)"

for split in fold type_fold; do
    out=data/processed/preds/$split
    mkdir -p $out
    if [ -f $out/epochs.txt ] && [ "$(cat $out/epochs.txt)" != "$EPOCHS" ]; then
        die "$out holds runs trained with EPOCHS=$(cat $out/epochs.txt), not $EPOCHS. Move or delete $out and data/processed/models/$split first."
    fi
    echo "$EPOCHS" > $out/epochs.txt

    for step in 08_linear_baselines 09_shared_linear 10_probe_masking; do
        if [ ! -f $out/$step.done ]; then
            $PY -u src/$step.py $split > $LOG/${step}_$split.log 2>&1 || die "$step failed for $split, see $LOG/${step}_$split.log"
            touch $out/$step.done
        fi
    done

    for variant in $VARIANTS; do
        for f in 0 1 2 3 4; do
            test -f $out/$variant.f$f.npy || echo "$variant $split $f"
        done
    done | xargs -r -P $JOBS -L 1 bash -c \
        "$PY"' -u src/11_train_network.py --variant $0 --split $1 --fold $2 --epochs '"$EPOCHS"' > '"$LOG"'/11_train_network_$1_$0_f$2.log 2>&1 || echo "FAILED $0 $1 $2"'

    missing=""
    for variant in $VARIANTS; do
        for f in 0 1 2 3 4; do
            test -f $out/$variant.f$f.npy || missing="$missing $variant.f$f"
        done
    done
    [ -z "$missing" ] || die "training runs without predictions for $split:$missing. See $LOG/11_train_network_${split}_*.log"

    # held-out patients only: both networks fit with the test peaks among the training peaks (tumors still held out)
    if [ $split = fold ]; then
        for f in 0 1 2 3 4; do
            test -f $out/fullseen.f$f.npy || $PY -u src/11_train_network.py --variant full --fold $f --epochs $EPOCHS --train-on-test-peaks > $LOG/11_train_network_fold_fullseen_f$f.log 2>&1 \
                || die "fullseen failed for fold $f, see $LOG/11_train_network_fold_fullseen_f$f.log"
            test -f $out/fullcnseen.f$f.npy || $PY -u src/12_network_copy_number.py --fold $f --epochs $EPOCHS --train-on-test-peaks > $LOG/12_network_copy_number_fold_seen_f$f.log 2>&1 \
                || die "fullcnseen failed for fold $f, see $LOG/12_network_copy_number_fold_seen_f$f.log"
        done
    fi

    $PY -u src/13_evaluate.py $split > $LOG/13_evaluate_$split.log 2>&1 || die "evaluation failed for $split, see $LOG/13_evaluate_$split.log"

    # the network with local copy number as an explicit input, and its scores
    for f in 0 1 2 3 4; do
        test -f $out/fullcn.f$f.npy || $PY -u src/12_network_copy_number.py --split $split --fold $f > $LOG/12_network_copy_number_${split}_f$f.log 2>&1 \
            || die "12_network_copy_number failed for $split fold $f, see $LOG/12_network_copy_number_${split}_f$f.log"
    done
    $PY -u src/14_evaluate_copy_number_network.py $split > $LOG/14_evaluate_copy_number_network_$split.log 2>&1 || die "14_evaluate_copy_number_network failed for $split, see $LOG/14_evaluate_copy_number_network_$split.log"
    echo "$split done"
done

# Training-noise check: two more seeds of the full and no-probes networks on fold 0 of each split
for split in fold type_fold; do
    for variant in full noprobe; do
        for s in 1 2; do
            test -f data/processed/preds/$split/$variant.f0.s$s.npy || echo "$variant $split $s"
        done
    done
done | xargs -r -P $JOBS -L 1 bash -c \
    "$PY"' -u src/11_train_network.py --variant $0 --split $1 --fold 0 --seed $2 --epochs '"$EPOCHS"' > '"$LOG"'/11_train_network_$1_$0_f0_s$2.log 2>&1 || echo "FAILED $0 $1 seed $2"'
for split in fold type_fold; do
    for variant in full noprobe; do
        for s in 1 2; do
            test -f data/processed/preds/$split/$variant.f0.s$s.npy || die "seed run without predictions: $variant $split seed $s. See $LOG/11_train_network_${split}_${variant}_f0_s$s.log"
        done
    done
done
$PY -u src/15_checks.py > $LOG/15_checks.log 2>&1 || die "checks failed, see $LOG/15_checks.log"
echo "all done"
