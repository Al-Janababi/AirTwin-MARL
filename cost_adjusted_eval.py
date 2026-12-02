"""Re-evaluates every stored policy (no retraining) on the SAME 20 test windows per seed with a COMMON objective, so that methods with different reward weights become comparable.
Common objective per zone-hour: L_conc + 0.5 * L_cost (lower is better), where L_conc = mean normalised concentration, L_cost = (r^2+p^2+0.5 q^2)/2.5. Also reports the mean control effort L_cost."""
import json, os, glob, numpy as np, pandas as pd
import data, twin as TW, env as ENV, marl_np as M
from run_experiment_np import METHODS, slug
D = data.load("beijing_csv", cache="beijing_cache.npz"); G = data.graph(3); n = len(D["C"]); tr, va, te = ENV.split_bounds(n); tr = (max(tr[0], 24), tr[1])
T = TW.BoxTwin(G, D); T.set_reference(D["C"][tr[0]:tr[1]]); S = T.infer_source(D["C"].astype(float), D["u"].astype(float), D["v"].astype(float)); H = 168
rows = []
for name, cfg in METHODS.items():
    for seed in range(5):
        d = f"results_np/{slug(name)}/seed{seed}"; erng = np.random.default_rng(10_000 + seed); starts = erng.integers(te[0], te[1] - H - 1, 20)
        env = ENV.UrbanEnv(T, D, S, G, *te, H=H, weights={}); rng = np.random.default_rng(seed + 77)
        if cfg["kind"] == "ar":
            import run_experiment_np as R
            ctl = R.ARController(R.train_ar(D, T.CREF, tr[0], tr[1], seed), T.CREF); M.rollout(env, None, starts, rng, controller=ctl)
        else:
            pol = M.Policy(cfg["kind"], h=64, rng=np.random.default_rng(seed)); z = np.load(f"{d}/ckpt.npz")
            for i, p in enumerate(pol.fed_params()): p[...] = z[f"arr_{i}"]
            M.rollout(env, pol, starts, rng, deterministic=True)
        m = env.metrics(); Lc = float((env.acc_ctrl / env.cref).mean() / H); common = -m["reward_common"]; cost = (common - Lc) / 0.5
        rows.append(dict(method=name, seed=seed, pm25_red=m["pm25_red"], L_conc=Lc, L_cost=cost, common_loss=common))
df = pd.DataFrame(rows); os.makedirs("report", exist_ok=True); df.to_csv("report/cost_adjusted_eval.csv", index=False)
# no-control reference
env = ENV.UrbanEnv(T, D, S, G, *te, H=H, weights={}); res = []
for seed in range(5):
    erng = np.random.default_rng(10_000 + seed); starts = erng.integers(te[0], te[1] - H - 1, 20); M.rollout(env, None, starts, np.random.default_rng(0), controller=lambda e, o: np.zeros((e.E, 12, 3))); m = env.metrics(); res.append(-m["reward_common"])
print("no-control common loss: %.4f ± %.4f" % (np.mean(res), np.std(res, ddof=1)))
g = df.groupby("method").agg(pm25=("pm25_red", "mean"), Lc=("L_conc", "mean"), cost=("L_cost", "mean"), loss=("common_loss", "mean"), loss_sd=("common_loss", lambda x: x.std(ddof=1)))
print(g.sort_values("loss").round(4).to_string())
from scipy import stats
piv = df.pivot(index="seed", columns="method", values="common_loss"); R = "AirTwin-MARL"
for o in ["MAPPO", "Centralized DRL (PPO)", "AR forecaster + rule", "AirTwin-MARL (reward-scale control)", "MAPPO (matched reward scale)", "Physics-guided MARL (no federation)"]:
    t, p = stats.ttest_rel(piv[R], piv[o]); print(f"common loss AirTwin minus {o:38s} diff {np.mean(piv[R]-piv[o]):+.4f}  p_raw {p:.4f}")
