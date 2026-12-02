"""Control effort vs. concentration for every stored policy on the SAME 20 test windows per seed (deterministic actions); no retraining. -> report/pareto_points.csv"""
import numpy as np, pandas as pd, glob, os
import data, twin as TW, env as ENV, marl_np as M, run_experiment_np as R
D = data.load("beijing_csv", cache="beijing_cache.npz"); G = data.graph(3); n = len(D["C"]); tr, va, te = ENV.split_bounds(n); tr = (max(tr[0], 24), tr[1])
T = TW.BoxTwin(G, D); T.set_reference(D["C"][tr[0]:tr[1]]); S = T.infer_source(D["C"].astype(float), D["u"].astype(float), D["v"].astype(float)); H = 168
CF = [("AirTwin-MARL", "results_np/AirTwin_MARL", "marl"), ("MAPPO (w_c=1)", "results_np/MAPPO", "marl"), ("MAPPO (w_c=5)", "sweep_wc/wc5/MAPPO", "marl"), ("MAPPO (w_c=20)", "sweep_wc/wc20/MAPPO", "marl"),
      ("MAPPO (w_c=80)", "sweep_wc/wc80/MAPPO", "marl"), ("MAPPO (w_c=195, matched)", "results_np/MAPPO_matched_reward_scale", "marl"), ("AirTwin control (w_c=195)", "results_np/AirTwin_MARL_reward_scale_control", "marl"),
      ("Centralized PPO", "results_np/Centralized_DRL_PPO", "central"), ("AirTwin w/o federation", "results_np/Physics_guided_MARL_no_federation", "marl"), ("Forecast + rule", None, "ar")]
rows = []
for lab, d, kind in CF:
    for seed in range(5):
        erng = np.random.default_rng(10_000 + seed); starts = erng.integers(te[0], te[1] - H - 1, 20); env = ENV.UrbanEnv(T, D, S, G, *te, H=H); rng = np.random.default_rng(seed + 77)
        if kind == "ar": M.rollout(env, None, starts, rng, controller=R.ARController(R.train_ar(D, T.CREF, tr[0], tr[1], seed), T.CREF))
        else:
            pol = M.Policy(kind, h=64, rng=np.random.default_rng(seed)); z = np.load(f"{d}/seed{seed}/ckpt.npz")
            for i, p in enumerate(pol.fed_params()): p[...] = z[f"arr_{i}"]
            M.rollout(env, pol, starts, rng, deterministic=True)
        m = env.metrics(); Lc = float((env.acc_ctrl / env.cref).mean() / H); cost = (-m["reward_common"] - Lc) / 0.5
        rows.append(dict(config=lab, seed=seed, L_conc=Lc, L_cost=cost, pm25_red=m["pm25_red"]))
env = ENV.UrbanEnv(T, D, S, G, *te, H=H); L0 = []
for seed in range(5):
    erng = np.random.default_rng(10_000 + seed); starts = erng.integers(te[0], te[1] - H - 1, 20); M.rollout(env, None, starts, np.random.default_rng(0), controller=lambda e, o: np.zeros((e.E, 12, 3))); L0.append(float((env.acc_ctrl / env.cref).mean() / H))
df = pd.DataFrame(rows); df.to_csv("report/pareto_points.csv", index=False); pd.DataFrame(dict(L_conc0=L0)).to_csv("report/pareto_nocontrol.csv", index=False)
print(df.groupby("config")[["L_conc", "L_cost", "pm25_red"]].mean().round(3).to_string()); print("no-control L_conc", np.mean(L0).round(3))
