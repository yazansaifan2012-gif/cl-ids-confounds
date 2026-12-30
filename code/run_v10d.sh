#!/usr/bin/env bash
# v10 part 5: fixed initial set, identical evaluated records (those of order_mixed.csv), only the stream part re-sequenced.   --quick  3-minute check   --full
set -euo pipefail
cd "$(dirname "$0")"; PY=${PY:-python3}; O=../results_v10
M="PWPAE-fair PWPAE-interleaved ARF CADENCE-B CADENCE-R CADENCE-H"
case "${1:-}" in
--quick)
    for o in blocks_fix blocksbg_fix; do $PY cadence_hybrid.py --data-root data_v10 --order $o --datasets IoT23 MQTTset --seeds 42 --budget 1200 --rounds 5 --arf-models 2 --methods $M --out /tmp/quick_order.csv > quick_order.log 2>&1 || true
        if grep -qE "FAILED|Error|SKIP" quick_order.log || [[ $(grep -c "CL-F1=" quick_order.log) -ne 12 ]]; then tail -20 quick_order.log; echo "STOP: quick test failed ($o)"; exit 1; fi; grep "order=" quick_order.log | cut -c1-150; done
    $PY check_fixed_init.py data_v10 | grep CHECK
    echo "QUICK TEST OK" ;;
--full)
    for o in blocks_fix blocksbg_fix; do
        $PY cadence_hybrid.py --data-root data_v10 --beta 30 --order $o --seeds 42 123 456 789 1011 1213 1415 1617 1819 2021 --methods $M --out $O/order_$o.csv
        for d in TON_IoT CICIDS2017 Edge_IIoTset UNSW_NB15 IoT23 MQTTset; do $PY nochange_baseline.py $d data_v10 $O/nochange_${o}_$d.csv $o | grep -E "STREAM"; done
        echo "done: order $o"
    done; echo "done: --orders" ;;
*) sed -n 2p "$0"; exit 1 ;;
esac
