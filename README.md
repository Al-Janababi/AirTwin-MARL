# AirTwin-MARL — code and results
# Author :Samaher Al-Janabi¹,*
¹ Department of Computer Science, Faculty of Science for Women (SCIW), University of Babylon, Babylon, Iraq. *Corresponding author: samaher@itnet.uobabylon.edu.iq

Physics-guided federated multi-agent reinforcement learning for urban air-quality control in a data-assimilated digital twin of the twelve
Beijing monitoring stations of the UCI *Beijing Multi-Site Air-Quality Data* (DOI 10.24432/C5RK5G, CC BY 4.0).
Companion code of the manuscript NCAA-D-26-03962 (*Neural Computing and Applications*). **Simulation study only.**

## Headline results (5 seeds, 20 held-out test windows per seed, paired tests, Holm correction)
| Method | PM2.5 red. (%) | NO2 red. (%) | Common cost-adjusted loss (lower = better) |
|---|---|---|---|
| AirTwin-MARL (physics residual + federation) | 34.0 ± 1.5 | 27.7 ± 1.1 | 0.719 ± 0.063 |
| MAPPO, default weights | 15.5 ± 1.5 | 9.1 ± 0.9 | 0.779 ± 0.085 |
| **MAPPO, tuned concentration weight (w_c = 5, selected on validation), no physics, no federation** | 33.9 ± 1.7 | 27.3 ± 0.9 | **0.702 ± 0.069** |
| Forecast + rule (no learning) | 30.4 ± 2.2 | 21.3 ± 1.9 | 0.711 ± 0.067 |
| Centralized PPO | 24.0 ± 1.3 | 17.8 ± 0.4 | 0.727 ± 0.077 |

**Main finding (negative):** a tuned physics-free MAPPO matches AirTwin-MARL (difference -0.017, Holm p = 0.08, not significant), so neither the transport-residual reward nor federation is shown to be necessary.
AirTwin-MARL beats baselines run with unmatched reward weights; that is a reward-scale/effort effect. A transport-aware twin (-15.4 points without it) and the multi-agent decomposition (-8.4 points) matter.
See `report/` (tables, statistics) and `report/table_common_objective.csv`.

## Layout
| Path | Content |
|---|---|
| `data.py` | loads/preprocesses the 12 station CSVs, station graph (official coordinates), optional download |
| `twin.py` | finite-volume digital twin (upwind advection, diffusion, removal; Lie splitting), data assimilation of the nominal source, actions |
| `env.py` | batched environment, reward (with action-independent baseline), metrics PRE/TMI, chronological split |
| `marl_np.py` | NumPy PPO/A2C agents with hand-derived gradients, CTDE critic, clipped (noisy) FedAvg |
| `run_experiment_np.py` | all 12 methods x seeds (resumable) |
| `analyze.py`, `stats_and_figures.py` | tables, paired t-tests + Holm + Cohen dz, quick-look figures |
| `plots_final.py` | publication figures (uniform style, panel letters, individual seeds, 95% CIs; PNG + vector PDF) -> `figures_final/` |
| `pareto_eval.py` | effort-concentration points of all stored policies (Fig. 7) |
| `cost_adjusted_eval.py`, `common_objective_table.py`, `scripts/wc_sweep.sh` | common cost-adjusted evaluation of all stored policies; MAPPO concentration-weight sweep and Table 7 |
| `privacy_np.py`, `privacy_accounting.py` | analytic gradient-inversion attack; Renyi-DP accounting (Table 2) |
| `metrics_reference.py` | reference PRE/PCE/TMI with edge-case tests |
| `figure_scripts/make_figures.py` | redraws Fig. 1, Fig. 11 (graphical abstract), TMI figure, equation images |
| `test_*.py` | unit tests (twin conservation, environment, gradient check) |
| `results_np/`, `sweep/`, `report/` | per-seed results, validation sweep for `w_p`, final tables/figures/statistics |
| `discarded_first_run/` | log and table of the first, INVALID run (policies did not learn); kept for transparency |

## Quick start
```bash
pip install -r requirements.txt
# data: download UCI dataset 501, unzip until the 12 PRSA_Data_*.csv are in ./beijing_csv  (or: python -c "import data; data.download('beijing_csv')" with internet)
python test_twin.py && python test_env.py && python test_marl_np.py && python metrics_reference.py     # no data needed (synthetic stand-in)
python run_experiment_np.py --data_dir beijing_csv --methods "AirTwin-MARL" --seeds 1 --episodes 3 --n_test 2 --out smoke   # smoke test, numbers meaningless
bash scripts/run_all.sh        # full reproduction, ~2.5 h on one CPU core
bash scripts/wc_sweep.sh && python common_objective_table.py     # tuned-baseline sweep (~45 min) and Table 7
python analyze.py --results results_np --out report            # regenerate tables/statistics from the stored per-seed results (minutes)
python plots_final.py --results results_np --report report --out figures_final   # publication figures
```

## Protocol in one paragraph
Zone = station (12 agents/clients). Twin on the 3-nearest-neighbour station graph (25 edges); the nominal signed source is inferred so that the no-control twin
reproduces the measured series exactly (assimilation identity, **not** a validation). Actions per zone: emission cut (<= 50% of the controllable 30% of the positive source),
purification (<= 0.02 1/h extra sink), displacement of emissions to the downwind neighbour (mass-conserving). Reward = -(w_c L_conc + w_e L_cost + w_p L_PDE + w_b L_BC), every term except the cost
expressed relative to the no-control trajectory (pure baseline). Chronological split 72/8/20 %; w_p chosen on validation from {0,3,30,300} (selected 300, grid edge).
200 episodes x 4 windows of 168 h, PPO (clip 0.2, 6 epochs, lr 3e-4, gamma = lambda = 0.9), FedAvg every 10 episodes (20 rounds), client-update clip 1.0, noise z = 0 in main runs.

## Things you should know before reusing this code
* **Assumptions drive the attainable reduction**: removal rates, diffusivity, controllable share (30%) and control authority are assumed, not fitted (see `twin.py` constants).
* **Methods are compared by pollutant reduction**, but their rewards induce different reduction/cost trade-offs; on the common cost-adjusted reward none improved measurably beyond seed variability.
* **PRE** is a Crank-Nicolson residual of the realised step; here it tracks concentration. **TMI** saturates at 1 for all learned policies (it is 0 for pure displacement, see manuscript Table 7).
* **Privacy**: main runs use no noise; z = 0.05 corresponds to eps ~ 4.4e3 (no guarantee); the attack is a single-sample worst case; secure aggregation is not implemented; the utility cost of noise was not measured.
* A first complete run used a plain reward, gamma = 0.99 and sigma0 = 0.37; the policies did not learn (parameters ~ unchanged) and the results were discarded (`discarded_first_run/`).
* The control entries "MAPPO (matched reward scale)" and "Centralized DRL (matched reward scale)" in `run_experiment_np.py` were added after the first control had been run; they were run with the same `w_p` = 300.
* Station coordinates come from the official Beijing monitoring-station list (dataset station "Changping" = "pingchang_aq").
* PyTorch is not required. The NumPy gradients are verified against finite differences (`test_marl_np.py`).

## Citation
Please cite the manuscript (see the journal page) 


