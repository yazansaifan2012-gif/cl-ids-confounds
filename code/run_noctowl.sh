#!/usr/bin/env bash
# NOCTOWL (authors' code) with labels after each chunk or one stage later, natural class proportions.   --quick | --full
set -uo pipefail
cd "$(dirname "$0")"; PY=${PY:-python3}; W=${WORKERS:-6}; O=../results_v10/noctowl; mkdir -p $O logs_noc; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D="TON_IoT CICIDS2017 Edge_IIoTset UNSW_NB15 IoT23 MQTTset"; S="42 123 456 789 1011 1213 1415 1617 1819 2021"; CH=""
for d in CICIDS2017_chrono TON_IoT_chrono UNSW_NB15_chrono; do compgen -G "data/$d/*.csv" >/dev/null && CH="$CH $d"; done
one() { nice -n 10 $PY noctowl_runner.py --noctowl NOCTOWL-main --data-root $1 --datasets $2 --orders $3 --mix natural --delays 0 8 --sampling 0.1 0 --seeds ${4} --out $5/noc_$2_$3.csv > logs_noc/$2_$3.log 2>&1; }; export -f one; export PY
jobs_() { for d in $D; do for o in $1; do echo "data_v10 $d $o"; done; done; for d in $CH; do echo "data $d time"; done; }
case "${1:-}" in
--quick)
    $PY noctowl_fidelity.py NOCTOWL-main data_v10 | grep -E "CHECK|FIDELITY|Error"; [[ ${PIPESTATUS[0]} -eq 0 ]] || { echo "STOP: fidelity test failed"; exit 1; }
    T=$(mktemp -d); jobs_ blocks_fix | xargs -P $W -L 1 bash -c 'one $1 $2 $3 42 '$T' ' _
    grep -h "^NOC" logs_noc/*.log | grep "labels 10%"; n=$(cat $T/*.csv | grep -c natural); e=$((4*$(jobs_ blocks_fix | wc -l))); rm -r $T
    [[ $n -eq $e ]] && ! grep -qE "FAILED|Error" logs_noc/*.log && echo "QUICK TEST OK ($n of $e)" || { grep -hE "FAILED|Error" logs_noc/*.log | head; echo "STOP: $n of $e runs"; exit 1; } ;;
--full)
    rm -f logs_noc/*.log; jobs_ "file mixed blocks_fix blocksbg_fix blocks blocksbg" | S="$S" O="$O" xargs -P $W -L 1 bash -c 'one $1 $2 $3 "$S" $O' _
    echo "runs: $(cat $O/*.csv | grep -c natural) of $((40*$(jobs_ "a b c d e f" | wc -l)))"; echo "errors: $(cat logs_noc/*.log | grep -cE 'FAILED|Error')"; echo "done: --noctowl" ;;
*) sed -n 2p "$0"; exit 1 ;;
esac
