#!/usr/bin/env bash
# SSF under two prediction orders.   --quick  2-minute check   --full  waits for run_v10b.sh, then 60 runs   --score  tables
set -euo pipefail
cd "$(dirname "$0")"; PY=${PY:-python3}; J=${J:-12}
$PY -c "import torch,sklearn,scipy,pandas,matplotlib; print('python OK, torch',torch.__version__)" || { echo "STOP: this python has no torch. Run: conda activate ai_lab   and try again"; exit 1; }
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PY
[[ -d ssf_src ]] || $PY - <<'P'
import zipfile,os
z=zipfile.ZipFile("SSF.zip")
for i in z.infolist():
    p=i.filename.split("/",1)[1] if "/" in i.filename else ""
    if not p or i.is_dir() or ".." in p.split("/"): continue
    q=os.path.join("ssf_src",p); os.makedirs(os.path.dirname(q),exist_ok=True); open(q,"wb").write(z.read(i))
P
$PY make_instrumented.py ssf_src
nsl="--dataset nsl --epochs 200 --epoch_1 20 --sample_interval 5000 --num_labeled_sample 50 --opt_old_lr 100 --opt_new_lr 8 --new_sample_weight 3"          # README settings
unsw="--dataset unsw --epochs 200 --epoch_1 180 --sample_interval 20000 --num_labeled_sample 200 --opt_old_lr 24 --opt_new_lr 50 --new_sample_weight 60"    # README settings
case "${1:-}" in
--quick)
    rm -rf quick; mkdir quick
    for a in "$nsl" "$unsw"; do (cd ssf_src && $PY ssf_i.py $a --epochs 3 --epoch_1 1 --seed_count 1 --out ../quick > ../quick/log.txt 2>&1) || { tail -5 quick/log.txt; echo "STOP: quick test failed"; exit 1; }; done
    $PY score_ssf.py quick | head -3; echo "QUICK TEST OK" ;;
--full)
    while pgrep -f "run_v10b?[.]sh" >/dev/null; do sleep 120; done
    mkdir -p runs logs
    for s in 5011 5012 5013 5014 5015 5016 5017 5018 5019 5020; do for c in "" "--train_scaler" "--no_shuffle"; do for a in "$unsw" "$nsl"; do
        echo "$a $c --seed_start $s --seed_count 1 --out ../runs"; done; done; done > jobs.txt
    nl -ba -w1 -s' ' jobs.txt | xargs -P "$J" -L 1 bash -c 'n=$1; shift; cd ssf_src && $PY ssf_i.py "$@" > ../logs/job_$n.log 2>&1 && echo "finished job $n" || echo "FAILED job $n"' _
    $PY score_ssf.py runs | tee ssf_result.txt; echo "done: ssf" ;;
--score) $PY score_ssf.py runs | tee ssf_result.txt ;;
*) sed -n 2p "$0"; exit 1 ;;
esac
