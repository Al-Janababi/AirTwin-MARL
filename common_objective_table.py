"""Table 7 of the manuscript: common cost-adjusted loss (lower is better) of AirTwin-MARL, MAPPO at several concentration weights, a forecast+rule baseline and centralized PPO; paired differences vs AirTwin-MARL with Holm correction. Also prints the VALIDATION losses used to select w_c."""
import json, glob, numpy as np, pandas as pd
from scipy import stats
import stats_and_figures as SF
def load(pat): return {json.load(open(f))["seed"]: json.load(open(f)) for f in sorted(glob.glob(pat))}
cfgs = {"AirTwin-MARL (w_p = 300)": "results_np/AirTwin_MARL/seed*/result.json", "MAPPO, w_c = 1": "results_np/MAPPO/seed*/result.json", "MAPPO, w_c = 5": "sweep_wc/wc5/MAPPO/seed*/result.json",
        "MAPPO, w_c = 20": "sweep_wc/wc20/MAPPO/seed*/result.json", "MAPPO, w_c = 80": "sweep_wc/wc80/MAPPO/seed*/result.json", "MAPPO, w_c = 195 (matched)": "results_np/MAPPO_matched_reward_scale/seed*/result.json",
        "Forecast + rule": "results_np/AR_forecaster_rule/seed*/result.json", "Centralized PPO": "results_np/Centralized_DRL_PPO/seed*/result.json"}
R = {k: load(v) for k, v in cfgs.items()}
print("VALIDATION common loss (selection set):")
for k, v in R.items(): print(f"  {k:28s} {np.mean([-v[s]['val']['reward_common'] for s in v]):.4f}")
ref = R["AirTwin-MARL (w_p = 300)"]; rl = np.array([-ref[s]["test"]["reward_common"] for s in sorted(ref)]); rows, ps = [], []
for k, v in R.items():
    tl = np.array([-v[s]["test"]["reward_common"] for s in sorted(v)]); pm = np.array([v[s]["test"]["pm25_red"] for s in sorted(v)]); no2 = np.array([v[s]["test"]["no2_red"] for s in sorted(v)])
    if k.startswith("AirTwin"): rows.append((k, pm, no2, tl, None)); continue
    t, p = stats.ttest_rel(tl, rl); rows.append((k, pm, no2, tl, (tl - rl, p))); ps.append(p)
adj = SF.holm(ps); j = 0; out = []
for k, pm, no2, tl, x in rows:
    d = dict(config=k, pm25=f"{pm.mean():.1f} ± {pm.std(ddof=1):.1f}", no2=f"{no2.mean():.1f} ± {no2.std(ddof=1):.1f}", loss=f"{tl.mean():.3f} ± {tl.std(ddof=1):.3f}")
    if x is None: d.update(diff="—", dz="—", p_holm="—")
    else: dd = x[0]; d.update(diff=f"{dd.mean():+.3f}", dz=f"{dd.mean() / dd.std(ddof=1):+.2f}", p_holm=f"{adj[j]:.4f}"); j += 1
    out.append(d)
pd.DataFrame(out).to_csv("report/table_common_objective.csv", index=False); print(pd.DataFrame(out).to_string(index=False))
