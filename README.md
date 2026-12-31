# Label timing, attack order, and F1 averaging in continual intrusion detection

Code, settings and per-seed results for the manuscript *Label Timing, Attack Order, and F1 Averaging Change Conclusions in Continual Intrusion Detection*.

The study changes three evaluation choices, one at a time, while the sampled records, the detectors and the seeds stay fixed: when labels arrive, how the stream is ordered, and how macro-F1 is averaged.

## Reproduce the numbers without running any detector

```
pip install -r requirements.txt
cd code
python3 audit_v10.py              # recomputes the main numbers of the text and compares them with the paper
python3 make_paper_v10.py         # rows of the result tables, figures delay and order -> ../paper_out/
python3 make_figs2_v10.py data    # remaining figures (figure "streams" needs data/TON_IoT/train_test_network.csv)
python3 analyze_v10_order.py      # controlled orders; the other analyze_v10_*.py scripts work the same way
```

The printed output of every analysis is stored in `results_v10/analysis_*.txt`.

## Files

| Path | Content |
| --- | --- |
| `code/cadence_hybrid.py` | all detectors, label delay, guard rules, label noise |
| `code/cadence_temporal.py` | streams, orders (see below), sampling, leak-free scaling |
| `code/cadence_core.py`, `code/cadence_runner.py` | batch learner, dataset loading |
| `code/prepare_cicids_raw.py`, `code/prepare_chrono.py` | capture-ordered streams from the raw releases |
| `code/nochange_baseline.py` | the no-change rule |
| `code/run_v10.sh`, `run_v10b.sh`, `run_v10c.sh`, `run_v10d.sh` | all experiments (each script lists its options) |
| `code/check_fixed_init.py` | checks that `mixed`, `blocks_fix` and `blocksbg_fix` evaluate the same records |
| `code/ssf/` | SSF under two prediction orders |
| `code/tests/test_causality.py` | checks that no detector uses a label before its release |
| `code/v4_ref/` | earlier code, used only by the regression check |
| `results_v10/` | one row per seed, stage and detector; column `cm` is the confusion matrix (rows = true class) |
| `code/noctowl_runner.py`, `run_noctowl.sh`, `noctowl_fidelity.py` | NOCTOWL with the authors' code under two label delays; the fidelity test compares the adapter with their `main.py` |
| `results_numeric/` | three result files obtained with numeric columns only (robustness check) |
| `logs/` | run logs; `v10_*.log` belong to the earlier runs with numeric columns only |
| `results/` | results of an earlier three-seed version, used only by the regression check |

## Text columns

Text columns (protocol, service, connection state, ...) become integer codes that are fitted on training and calibration records only; an unseen value is coded -1. Two details matter for anyone who reuses these files:

- `dtype == object` does not find text columns in pandas 3. The loader tests for non-numeric columns instead and gives the same arrays in pandas 2 and 3. Commits before January 2027 used numeric columns only.
- The Edge-IIoTset file writes zero as `0` for some classes and `0.0` for others. Coding these strings as text would reveal the class, so numbers are read as numbers first.

## Stream orders

| Paper | Code | Initial set and evaluated records |
| --- | --- | --- |
| File, capture | `file`, `time` | the first 45% of the sequence form the initial set |
| Mixed | `mixed` | random initial set that contains every class |
| Blocks, background (known attacks) | `blocks_fix`, `blocksbg_fix` | the same initial set and the same evaluated records as `mixed`; only the sequence differs |
| Blocks, background (new attacks) | `blocks`, `blocksbg` | sequenced before the initial set is separated, so some attacks first appear in the stream and the evaluated records differ from `mixed` |

## Detector names

| Paper | Code | Paper | Code |
| --- | --- | --- | --- |
| Static | `Static-XGB` | Gate | `CADENCE-H` |
| Batch | `Naive-XGB` | Gate, no guard | `CADENCE-H-ng` |
| Batch+Guard | `CADENCE-B` | Retention gate | `CADENCE-HR` |
| Batch+Replay | `ER-XGB` | Fixed 0.3, Fixed 0.5 | `FixW-0.3`, `FixW-0.5` |
| Batch+Replay+Guard | `CADENCE-R` | Hard selection | `HardSel` |
| PWPAE, labels at stage end | `PWPAE-fair` | PWPAE, immediate labels | `PWPAE-interleaved` |
| Guard drawn from its own training records | `CADENCE-R-leaky` | ARF, DWM | `ARF`, `DWM` |

PWPAE is reimplemented from its published description.

## Run the experiments

1. Download the datasets from their providers and place them in `code/data/`: `TON_IoT/train_test_network.csv`, `CICIDS2017/cicids2017_cleaned.csv`, `Edge_IIoTset/DNN-EdgeIIoT-dataset.csv`, `UNSW_NB15/unsw_nb15.csv`, `IoT23/iot23.csv`, `MQTTset/mqttset.csv`. Check with `bash run_v10.sh --data`.
2. `bash run_v10.sh --main`, `--natural`, `--gatelab`, `--guard`, `--labels`, `--timing`
3. `bash run_v10b.sh --repeat` (second run with confusion matrices)
4. Capture order: place the raw UNSW-NB15 files in `data/UNSW_NB15_full/`, the CICIDS2017 GeneratedLabelledFlows files in `data/CICIDS2017_raw/`, and set `TON_RAW` to the folder with `Network_dataset_1.csv` to `Network_dataset_23.csv`. Then `bash run_v10b.sh --prep` and `--chrono`.
5. Controlled orders: `bash run_v10c.sh --full` (mixed order and new attacks), then `bash run_v10d.sh --full` (known attacks)
6. NOCTOWL: download the authors' repository (https://github.com/dtalab-unimore/NOCTOWL) as `code/NOCTOWL-main/`, then `bash run_noctowl.sh --quick` and `--full`. Their code is not redistributed here.
7. SSF: download the [authors' repository](https://github.com/xinchen930/SSF-Strategic-Selection-and-Forgetting) as `code/ssf/SSF.zip`, then `bash run_ssf.sh --quick` and `--full`. Their code is not redistributed here.

Main experiments: seeds 42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021. Experiments on delay, update frequency, guard and labels: the first five.

Results depend on the library versions in `requirements.txt` (Python 3.11.9); ARF scores in particular differ between river versions.

## License

MIT for the code (see `LICENSE`). The datasets and SSF remain under their owners' terms and are not included.
