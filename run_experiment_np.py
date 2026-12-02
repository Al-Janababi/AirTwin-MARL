"""NumPy version of run_experiment.py (identical protocol; PyTorch-free). LSTM baseline replaced by a ridge-regression AR(24h) forecaster + threshold rule.
   python run_experiment_np.py --data_dir beijing_csv --seeds 5 --out results_np"""
import argparse, json, os, time, re, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
import data, twin as TW, env as ENV, marl_np as M
METHODS = {
 "AirTwin-MARL": dict(kind="marl", algo="ppo", fed=True, phys=True, transport=True),
 "MAPPO": dict(kind="marl", algo="ppo", fed=False, phys=False, transport=True),
 "Federated DRL (no physics)": dict(kind="marl", algo="ppo", fed=True, phys=False, transport=True),
 "Physics-guided MARL (no federation)": dict(kind="marl", algo="ppo", fed=False, phys=True, transport=True),
 "Physics-guided DRL (central)": dict(kind="central", algo="ppo", fed=False, phys=True, transport=True),
 "Centralized DRL (PPO)": dict(kind="central", algo="ppo", fed=False, phys=False, transport=True),
 "MA2C": dict(kind="ma2c", algo="a2c", fed=False, phys=False, transport=True),
 "AirTwin-MARL w/o digital twin": dict(kind="marl", algo="ppo", fed=True, phys=True, transport=False),
 "AirTwin-MARL (reward-scale control)": dict(kind="marl", algo="ppo", fed=True, phys=False, transport=True, scale_ctrl=True),
 "MAPPO (matched reward scale)": dict(kind="marl", algo="ppo", fed=False, phys=False, transport=True, scale_ctrl=True),
 "Centralized DRL (matched reward scale)": dict(kind="central", algo="ppo", fed=False, phys=False, transport=True, scale_ctrl=True),
 "AR forecaster + rule": dict(kind="ar"),
}
slug = lambda s: re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")

def train_ar(D, cref, lo, hi, seed):
    rng = np.random.default_rng(seed); X = (D["C"] / cref).reshape(len(D["C"]), 24); st = rng.integers(max(lo, 24), hi - 1, 6000)
    Xi = np.stack([X[s - 24:s].reshape(-1) for s in st]); return Ridge(alpha=1.0).fit(Xi, X[st])
class ARController:
    def __init__(s, model, cref): s.m, s.cref = model, cref
    def __call__(s, env, obs):
        if env.k == 0: s.hist = np.stack([env.C_obs[env.t0 - 23 + j] / s.cref for j in range(24)], 1).reshape(env.E, 24, 24)
        else: s.hist = np.concatenate([s.hist[:, 1:], (env.C / s.cref).reshape(env.E, 1, 24)], 1)
        pred = s.m.predict(s.hist.reshape(env.E, -1)).reshape(env.E, 12, 2) * s.cref
        r = np.clip((pred / TW.LIMIT).max(-1) - 0.5, 0, None) * 2.0; a = np.zeros((env.E, 12, 3)); a[..., 0] = np.clip(r, 0, 1); return a

def evaluate(env, pol, starts, rng, controller=None):
    if controller is not None: M.rollout(env, None, starts, rng, controller=controller)
    else: M.rollout(env, pol, starts, rng, deterministic=True)
    m = env.metrics(); m["pce"] = M.pce_from_sigma(pol.sigma_mean()) if pol is not None else float("nan"); return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True); ap.add_argument("--out", default="results_np"); ap.add_argument("--methods", default="all")
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--seed0", type=int, default=0); ap.add_argument("--episodes", type=int, default=200); ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=168); ap.add_argument("--fed_every", type=int, default=10); ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--clip", type=float, default=1.0); ap.add_argument("--z", type=float, default=0.0); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--w_c", type=float, default=1.0); ap.add_argument("--w_e", type=float, default=0.5); ap.add_argument("--w_p", type=float, default=30.0); ap.add_argument("--w_b", type=float, default=1.0)
    ap.add_argument("--n_test", type=int, default=20); ap.add_argument("--k_graph", type=int, default=3); a = ap.parse_args()
    D = data.load(a.data_dir, cache="beijing_cache.npz"); G = data.graph(a.k_graph); n = len(D["C"]); tr, va, te = ENV.split_bounds(n); tr = (max(tr[0], 24), tr[1])
    Tf, Tl = TW.BoxTwin(G, D, transport=True), TW.BoxTwin(G, D, transport=False)
    for t_ in (Tf, Tl): t_.set_reference(D["C"][tr[0]:tr[1]])
    C64, u64, v64 = D["C"].astype(np.float64), D["u"].astype(np.float64), D["v"].astype(np.float64); Sf, Sl = Tf.infer_source(C64, u64, v64), Tl.infer_source(C64, u64, v64)
    os.makedirs(a.out, exist_ok=True); json.dump(dict(neg_source_share=float((Sf < 0).mean()), mean_pos_source=np.maximum(Sf, 0).mean((0, 1)).tolist(), mean_neg_source=np.minimum(Sf, 0).mean((0, 1)).tolist(),
        missing_share_per_station=D["missing"].tolist(), cref=Tf.CREF.tolist(), n_hours=n, splits=dict(train=tr, val=va, test=te), args=vars(a)), open(os.path.join(a.out, "setup.json"), "w"), indent=1)
    names = list(METHODS) if a.methods == "all" else [m.strip() for m in a.methods.split("|")]
    for name in names:
        cfg = METHODS[name]
        for seed in range(a.seed0, a.seed0 + a.seeds):
            d = os.path.join(a.out, slug(name), f"seed{seed}"); os.makedirs(d, exist_ok=True)
            if os.path.exists(os.path.join(d, "result.json")): continue
            rng = np.random.default_rng(seed); t0 = time.time(); H = a.horizon
            w = dict(w_c=a.w_c, w_e=a.w_e, w_p=a.w_p if cfg.get("phys") else 0.0, w_b=a.w_b if cfg.get("phys") else 0.0)
            if cfg.get("scale_ctrl"):   # control for reward re-scaling: replace the PDE term by an equivalent extra weight on concentration (ratio measured on no-control training windows)
                e0 = ENV.UrbanEnv(Tf, D, Sf, G, *tr, H=H, weights=dict(w_p=1.0, w_b=0.0, w_e=0.0, w_c=0.0)); r0 = np.random.default_rng(5); st0 = e0.sample_starts(r0, 16); e0.reset(st0)
                for _ in range(H): e0.step(np.zeros((16, 12, 3)))
                lc = e0.acc_obs.sum() / (16 * H * 12 * 2) / Tf.CREF.mean(); ratio = e0.metrics()["pre"] / lc; w = dict(w_c=a.w_c + a.w_p * ratio, w_e=a.w_e, w_p=0.0, w_b=a.w_b)
                print("reward-scale control: ratio", round(float(ratio), 3), "-> w_c =", round(w["w_c"], 2), flush=True)
            erng = np.random.default_rng(10_000 + seed); te_starts = erng.integers(te[0], te[1] - H - 1, a.n_test); va_starts = erng.integers(va[0], va[1] - H - 1, max(2, a.n_test // 2))
            mk = lambda lo, hi, flip=False: ENV.UrbanEnv(Tf, D, Sf, G, lo, hi, H=H, weights=w, flip_wind=flip); erng2 = np.random.default_rng(seed + 77)
            if cfg["kind"] == "ar":
                ctl = ARController(train_ar(D, Tf.CREF, tr[0], tr[1], seed), Tf.CREF); curves = []
                res = dict(test=evaluate(mk(*te), None, te_starts, erng2, ctl), val=evaluate(mk(*va), None, va_starts, erng2, ctl), windrev=evaluate(mk(*te, True), None, te_starts, erng2, ctl))
            else:
                train_env = ENV.UrbanEnv(Tf if cfg["transport"] else Tl, D, Sf if cfg["transport"] else Sl, G, *tr, H=H, weights=w, baseline=True)
                pol = M.Policy(cfg["kind"], h=a.hidden, rng=np.random.default_rng(seed), lr=a.lr); gstate = [p[0:1].copy() for p in pol.fed_params()] if cfg["fed"] else None; curves = []
                for ep in range(1, a.episodes + 1):
                    B = M.rollout(train_env, pol, train_env.sample_starts(rng, a.envs), rng); m = train_env.metrics(); M.update(pol, B, rng, algo=cfg["algo"])
                    if cfg["fed"] and ep % a.fed_every == 0: gstate, _ = M.fed_round(pol, gstate, a.clip, a.z, rng)
                    curves.append(dict(episode=ep, reward_train=m["reward_train"], reward_common=m["reward_common"], pm25_red=m["pm25_red"], no2_red=m["no2_red"], pre=m["pre"], tmi=m["tmi"], pce=M.pce_from_sigma(pol.sigma_mean())))
                res = dict(test=evaluate(mk(*te), pol, te_starts, erng2), val=evaluate(mk(*va), pol, va_starts, erng2), windrev=evaluate(mk(*te, True), pol, te_starts, erng2))
                np.savez(os.path.join(d, "ckpt.npz"), *pol.fed_params(), *pol.critic.params())
            zero = lambda env, obs: np.zeros((env.E, 12, 3)); res["nocontrol"] = evaluate(mk(*te), None, te_starts, erng2, zero); res["windrev_nocontrol"] = evaluate(mk(*te, True), None, te_starts, erng2, zero)
            res.update(method=name, seed=seed, minutes=(time.time() - t0) / 60); json.dump(res, open(os.path.join(d, "result.json"), "w"), indent=1, default=float)
            if curves: pd.DataFrame(curves).to_csv(os.path.join(d, "curves.csv"), index=False)
            t = res["test"]; print(f"{name:38s} seed{seed} PM2.5 {t['pm25_red']:.1f}%  NO2 {t['no2_red']:.1f}%  PRE {t['pre']:.4f}  TMI {t['tmi']:.3f}  ({res['minutes']:.2f} min)", flush=True)
if __name__ == "__main__": main()
