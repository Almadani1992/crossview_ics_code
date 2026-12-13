# Command-aware cross-view consistency for intrusion detection in industrial cyber-physical systems

Code and logged results for the paper

> A. M. Al-madani, X. Ying. *Command-aware cross-view consistency for intrusion detection in industrial cyber-physical systems.* Manuscript, 2026.

The detector ties the network view and the process view of an industrial plant together with three checks:

1. **Command-aware network check** - traffic that a legitimate command explains is excused; commands from unknown hosts are flagged.
2. **Command-response check** - measurements that stop responding without a legitimate command are flagged.
3. **Cross-device consistency check** - every process variable is predicted from the other devices; the check is applied only in plant configurations seen during the warm-up.

Each check is calibrated on a short attack-free warm-up of the monitored plant (99.9th percentile), an alarm is raised when any check
exceeds its threshold, and every alarm names the check and the devices or hosts that caused it.

## Datasets

All three datasets are public. They are **not** redistributed here; download them from their providers and place them under `raw/`:

| Dataset | Source | Licence | Path |
|---|---|---|---|
| Data4Cyber | Zenodo 19965384 | CC BY 4.0 | `raw/d4c/data4cyber_dataset/` |
| ProvICS (multimodal ICS provenance) | Hugging Face `trucyberlab/multimodal-ICS-provenance` | CC BY-NC 4.0 | `raw/provics/` |
| Sherlock 01-Basic | Zenodo 18467070 | CC BY 4.0 | `raw/sherlock/01-Basic/` |

## Repository layout

| Path | Content |
|---|---|
| `code/d4c_build.py`, `code/d4c_net.py` | Data4Cyber: process table and per-second network features from the tap capture |
| `code/prov_build.py`, `code/prov_modbus.py` | ProvICS: physical measurements and per-second Modbus semantic features |
| `code/sher_build.py`, `code/sher_net.py`, `code/sher_cmds.py` | Sherlock: IEC-104 process state, per-second network features, command sources per vantage point |
| `code/common.py` | Detectors (network view, Isolation Forest, cross-device consistency) and event-level metrics |
| `code/explain.py` | Command-response check |
| `code/final_lib.py`, `code/final_eval.py` | Unified evaluation of all detectors on the three datasets |
| `code/sweep.py`, `code/sweep_oc.py` | Robustness sweeps (threshold, clock offset, warm-up length) and operating characteristic |
| `code/make_tables.py`, `code/make_family.py`, `code/make_figures.py`, `code/make_oc_fig.py`, `code/make_explain_fig.py` | Tables and figures of the paper |
| `code/` (other scripts) | Exploratory and diagnostic scripts used during the study (alternative evaluations, identity search, Sherlock diagnostics) |
| `work/final_eval_v3.csv`, `work/final_eval_n302.csv` | Logged runs behind the main and ablation tables |
| `work/final_eval_v1.csv`, `work/final_eval_v2.csv` | Earlier runs of the unified evaluation |
| `work/sweep_*.csv` | Robustness sweeps and operating characteristic |
| `work/alarm_eval_*.csv`, `work/eval_v3.csv`, `work/sher_eval_*.csv` | Logs of the preliminary evaluations |
| `work/event_lists.pkl`, `work/d4c_phase_map_v1.csv` | Attack events and phase timing used by the metrics |
| `paper/figs/framework_src.tex` | TikZ source of the framework figure |

## Reproduce

Run everything from the repository root.

```
pip install -r requirements.txt
python code/d4c_build.py && python code/d4c_net.py       # Data4Cyber
python code/prov_build.py && python code/prov_modbus.py  # ProvICS
python code/sher_build.py && python code/sher_net.py && python code/sher_cmds.py  # Sherlock
python code/final_eval.py                                # main evaluation -> work/final_eval_v1.csv
python code/sweep.py q 99 99.5 99.9 99.95                # threshold sweep (likewise: shift, warmup)
python code/sweep_oc.py                                  # operating characteristic
python code/make_tables.py && python code/make_figures.py
```

Everything runs on a two-core CPU.

## License

MIT, see LICENSE.
