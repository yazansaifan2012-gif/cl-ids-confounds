#!/usr/bin/env bash
# =============================================================================
# v10 experiments (response to the rejection reviews)            LINUX server
#
#   bash run_v10.sh --data      # check that the six v4 data files are found (runs nothing)
#   bash run_v10.sh --regress   # 0. v10 code must equal v4 code (TON_IoT, seed 42)
#   bash run_v10.sh --main      # 1. leak-free prep, 10 seeds, 12 v4 arms + FixW/HardSel/CADENCE-HR, score dumps
#   bash run_v10.sh --natural   # 2. same, natural class priors
#   bash run_v10.sh --timing    # 3. label-delay curve and update-granularity curve
#   bash run_v10.sh --guard     # 4. guard fraction x admission rule, bootstrap stability
#   bash run_v10.sh --labels    # 5. partial labels and label-flip poisoning
#   bash run_v10.sh --gatelab   # 6. offline: replay check + leave-one-stream-out beta/alpha tuning
#   bash run_v10.sh --chrono    # 7. chronological streams (needs the raw timestamped files, see DATA_v10.md)
#
# Long runs:  nohup bash run_v10.sh --main > v10_main.log 2>&1 &
# Every mode writes its own CSV under ../results_v10/ ; send back ../results_v10/ and the logs.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
SRC=${SRC:-./data}
# Pin the exact six files used in v4. The loader takes the first *.csv of each folder, so any
# extra CSV (e.g. the raw UNSW-NB15 files) would silently replace the intended one.
DATA=./data_v10
for f in TON_IoT/train_test_network.csv CICIDS2017/cicids2017_cleaned.csv \
         Edge_IIoTset/DNN-EdgeIIoT-dataset.csv UNSW_NB15/unsw_nb15.csv \
         IoT23/iot23.csv MQTTset/mqttset.csv; do
    [[ -s "$SRC/$f" ]] || { echo "STOP: missing data file $SRC/$f"; exit 1; }
    d="$DATA/$(dirname "$f")"; rm -rf "$d"; mkdir -p "$d"; ln -s "$(realpath "$SRC/$f")" "$d/"
done
f=CICIDS2017_chrono/cicids2017_chrono.csv
if [[ -s "$SRC/$f" ]]; then mkdir -p "$DATA/CICIDS2017_chrono"; ln -sfn "$(realpath "$SRC/$f")" "$DATA/$f"; fi
[[ "${1:-}" == "--data" ]] && { ls -lL "$DATA"/*/*.csv; echo "DATA OK"; exit 0; }
SEEDS10=${SEEDS10:-"42 123 456 789 1011 1213 1415 1617 1819 2021"}
SEEDS5=${SEEDS5:-"42 123 456 789 1011"}
OUTD=../results_v10; mkdir -p "$OUTD"
BASE="--data-root $DATA --beta 30 --gate prequential"
V4ARMS="Static-XGB Naive-XGB CADENCE-B ER-XGB CADENCE-R ARF PWPAE-fair CADENCE-H CADENCE-H-ng PWPAE-interleaved CADENCE-R-leaky DWM"
NEWARMS="FixW-0.3 FixW-0.5 HardSel CADENCE-HR"

case "${1:-}" in
--regress)
    # library versions of this run (ARF results depend on them; report in the paper)
    $PY -c "import sys,xgboost,river,sklearn,numpy,scipy,pandas; print('python',sys.version.split()[0]); [print(m.__name__,m.__version__) for m in (xgboost,river,sklearn,numpy,scipy,pandas)]" | tee $OUTD/versions.txt
    $PY v4_ref/cadence_hybrid.py --temporal v4_ref/cadence_temporal.py $BASE --datasets TON_IoT --seeds 42 --methods $V4ARMS --out $OUTD/regress_v4code.csv
    $PY cadence_hybrid.py $BASE --prep legacy --datasets TON_IoT --seeds 42 --methods $V4ARMS --out $OUTD/regress_legacy.csv
    echo; echo "=== CHECK 1 (must PASS): v10 code vs v4 code, both run now ==="
    $PY compare_runs.py --a $OUTD/regress_v4code.csv --b $OUTD/regress_legacy.csv
    echo; echo "=== CHECK 2 (information): this environment vs the published v4 results ==="
    REF="../results/results_main_12arms.csv"
    $PY compare_runs.py --a "$REF" --b $OUTD/regress_legacy.csv ;;
--main)
    $PY cadence_hybrid.py $BASE --seeds $SEEDS10 --methods $V4ARMS $NEWARMS --dump-scores $OUTD/dumps_main --out $OUTD/main_balanced.csv ;;
--natural)
    $PY cadence_hybrid.py $BASE --sampling natural --seeds $SEEDS10 --methods $V4ARMS $NEWARMS --dump-scores $OUTD/dumps_natural --out $OUTD/main_natural.csv ;;
--timing)
    TM="CADENCE-R CADENCE-H ARF PWPAE-fair"
    for L in 0 1 2 4 8; do
        $PY cadence_hybrid.py $BASE --seeds $SEEDS5 --substages 8 --label-delay $L --methods $TM --out $OUTD/timing_delay_L$L.csv
    done
    for K in 1 2 4 8 16; do
        $PY cadence_hybrid.py $BASE --seeds $SEEDS5 --substages $K --label-delay 0 --methods $TM PWPAE-interleaved --out $OUTD/timing_gran_K$K.csv
    done ;;
--guard)
    for GF in 0.10 0.25 0.40; do for AD in strict margin bootstrap; do
        $PY cadence_hybrid.py $BASE --seeds $SEEDS5 --guard-frac $GF --admit $AD --guard-boot 200 \
            --methods CADENCE-B CADENCE-R CADENCE-H --out $OUTD/guard_gf${GF}_${AD}.csv
    done; done ;;
--labels)
    LM="CADENCE-R CADENCE-H CADENCE-HR ARF PWPAE-fair"
    for P in 0.5 0.2 0.1; do
        $PY cadence_hybrid.py $BASE --seeds $SEEDS5 --label-frac $P --methods $LM --out $OUTD/labels_frac$P.csv
    done
    for R in 0.05 0.10 0.20; do
        $PY cadence_hybrid.py $BASE --seeds $SEEDS5 --poison-rate $R --methods $LM CADENCE-R-leaky --out $OUTD/poison_r$R.csv
    done ;;
--gatelab)
    $PY gate_lab.py --dumps $OUTD/dumps_main --method CADENCE-H --check $OUTD/main_balanced.csv --nested --out $OUTD/gatelab_main.csv
    [[ -d $OUTD/dumps_natural ]] && $PY gate_lab.py --dumps $OUTD/dumps_natural --method CADENCE-H --check $OUTD/main_natural.csv --nested --out $OUTD/gatelab_natural.csv || true ;;
--chrono)
    CDS=${CHRONO_DS:-"CICIDS2017_chrono"}
    $PY cadence_hybrid.py $BASE --order time --seeds $SEEDS10 --datasets $CDS --methods $V4ARMS $NEWARMS --dump-scores $OUTD/dumps_chrono --out $OUTD/chrono.csv ;;
*)
    sed -n 2,20p "$0"; exit 1 ;;
esac
echo "done: $1  -> $OUTD/"
