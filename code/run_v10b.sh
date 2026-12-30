#!/usr/bin/env bash
# v10 part 3.  --prep   build the time-ordered files and describe the streams (safe while other runs are active)
#              --queue  wait for run_v10.sh to finish, then: repeat main/natural with confusion matrices, then chronological runs
#              --repeat | --chrono   the two halves of --queue
set -euo pipefail
cd "$(dirname "$0")"; PY=${PY:-python3}; O=../results_v10; mkdir -p $O
S="42 123 456 789 1011 1213 1415 1617 1819 2021"
A="Static-XGB Naive-XGB CADENCE-B ER-XGB CADENCE-R ARF PWPAE-fair CADENCE-H CADENCE-H-ng PWPAE-interleaved CADENCE-R-leaky DWM FixW-0.3 FixW-0.5 HardSel CADENCE-HR"
present() { for d in UNSW_NB15_chrono TON_IoT_chrono CICIDS2017_chrono; do compgen -G "data/$d/*.csv" >/dev/null && echo $d || true; done; }
case "${1:-}" in
--prep)
    [[ -s data/UNSW_NB15_chrono/unsw_chrono.csv ]] || nice -n 19 $PY prepare_chrono.py unsw data/UNSW_NB15_full data/UNSW_NB15_chrono/unsw_chrono.csv
    [[ -s data/TON_IoT_chrono/ton_chrono.csv ]] || nice -n 19 $PY prepare_chrono.py ton ${TON_RAW:-data/TON_IoT_raw} data/TON_IoT_chrono/ton_chrono.csv
    if [[ -d data/CICIDS2017_raw && ! -s data/CICIDS2017_chrono/cicids2017_chrono.csv ]]; then
        nice -n 19 $PY prepare_cicids_raw.py --raw-dir data/CICIDS2017_raw --out data/CICIDS2017_chrono/cicids2017_chrono.csv --reference data/CICIDS2017/cicids2017_cleaned.csv; fi
    for d in $(present); do echo "=== $d"; nice -n 19 $PY nochange_baseline.py $d data $O/nochange_$d.csv time | grep -E "STREAM| 42 "; done ;;
--repeat)
    for m in balanced natural; do
        $PY cadence_hybrid.py --data-root data_v10 --beta 30 --sampling $m --seeds $S --methods $A --out $O/main_${m}_cm.csv
        $PY compare_runs.py --a $O/main_$m.csv --b $O/main_${m}_cm.csv
    done ;;
--chrono)
    D=$(present); [[ -n "$D" ]] || { echo "STOP: run --prep first"; exit 1; }
    for m in natural balanced; do $PY cadence_hybrid.py --data-root data --order time --beta 30 --sampling $m --datasets $D --seeds $S --methods $A --out $O/chrono_$m.csv; done ;;
--queue)
    while pgrep -f "run_v10[.]sh" >/dev/null; do sleep 120; done
    bash "$0" --repeat; bash "$0" --chrono ;;
*) sed -n 2,5p "$0"; exit 1 ;;
esac
echo "done: $1"
