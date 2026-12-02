"""Analytic gradient-inversion attack (first-layer leakage, cf. Phong et al. 2018; DLG family) on the actor update of a zone, NumPy, no autodiff needed.
For a fully-connected first layer with bias and ONE sample: dL/dW1 = x (dL/db1)^T, so x = dL/dW1[:, j] / dL/db1[j] for any neuron j with dL/db1[j] != 0.
Attacker: honest-but-curious server that knows the architecture and the global model. Worst case: update = single-sample gradient (real FedAvg updates average ~700 samples x 6 epochs).
Scenarios: plain; clipped (norm c; the ratio is scale-invariant); clipped+noise (distributed noise N(0, z^2 c^2/K) per coordinate per client); secure aggregation of K=12 zones (+ optional noise).
Metric: nMSE = ||x_hat - x||^2 / E||x - mean(x)||^2   (1 = no better than guessing the average observation; larger = safer)."""
import numpy as np, sys, json, data, twin as TW, env as ENV, marl_np as M
rng = np.random.default_rng(0); c, K = 1.0, 12
D = data.load("beijing_csv", cache="beijing_cache.npz"); G = data.graph(3); T = TW.BoxTwin(G, D); n = len(D["C"]); tr, va, te = ENV.split_bounds(n); T.set_reference(D["C"][24:tr[1]])
S = T.infer_source(D["C"].astype(float), D["u"].astype(float), D["v"].astype(float)); env = ENV.UrbanEnv(T, D, S, G, *te, H=24)
pol = M.Policy("marl", h=64, rng=np.random.default_rng(0)); z = np.load("results_np/AirTwin_MARL/seed0/ckpt.npz"); allp = pol.fed_params() + pol.critic.params()
for i, p in enumerate(allp): p[...] = z[f"arr_{i}"]
obs = np.stack([env.reset(env.sample_starts(rng, 1))[0] for _ in range(300)]); var = ((obs.reshape(-1, 14) - obs.reshape(-1, 14).mean(0)) ** 2).sum(1).mean()
def client_grads(o12, act12):                                   # per-zone actor gradients from a single sample each (zone k's own observation)
    g1 = []
    for k in range(K):
        ok = np.repeat(o12[None], 1, 0); mean, std, acts = pol.dist(ok, True)
        lp_old = pol.logp(mean, std, act12[None]); A = np.ones((1, K)); loss, g = M.loss_and_grads(pol, ok, act12[None], lp_old, A, np.zeros((1, K)), "ppo")
        g1.append((g[0][k], g[3][k]))                                # first-layer W grad [14,h] and b grad [h] of zone k's actor (only zone k's own sample is used below)
    return g1
def invert(gW, gb): j = np.argmax(np.abs(gb)); return gW[:, j] / gb[j]
rows = []; trials = 100
def run(label, z_noise, secure):
    errs = []
    for t in range(trials):
        o12 = obs[rng.integers(len(obs))]; mean, std = pol.dist(o12[None]); act = mean[0] + std[0] * rng.standard_normal(mean[0].shape)
        # per-zone single-sample update of zone k's actor computed on zone k's own observation
        ups = []
        for k in range(K):
            mean_k, std_k, acts_k = pol.dist(o12[None], True); lp_old = pol.logp(mean_k, std_k, act[None]); A = np.ones((1, K))
            _, g = M.loss_and_grads(pol, o12[None], act[None], lp_old, A, np.zeros((1, K)), "ppo"); ups.append(np.concatenate([g[0][k].reshape(-1), g[3][k].reshape(-1)]))
        ups = np.stack(ups); nrm = np.linalg.norm(ups, axis=1, keepdims=True); ups = ups * np.minimum(1.0, c / (nrm + 1e-12))
        if z_noise > 0: ups = ups + rng.standard_normal(ups.shape) * z_noise * c / np.sqrt(K)
        v = ups.sum(0) if secure else ups[0]; gW = v[:14 * 64].reshape(14, 64); gb = v[14 * 64:14 * 64 + 64]
        xh = invert(gW, gb); errs.append(((xh - o12[0]) ** 2).sum() / var)
    rows.append(dict(defence=label, z=z_noise, secure_aggregation=secure, nMSE_median=float(np.median(errs)), nMSE_mean=float(np.mean(errs)), nMSE_sd=float(np.std(errs, ddof=1))))
run("plain / clip only (scale-invariant)", 0.0, False)
for zz in (0.05, 0.5, 1.0, 2.0, 4.0): run(f"clip + noise z={zz}", zz, False)
run("secure aggregation of 12 updates", 0.0, True); run("secure aggregation + noise z=1", 1.0, True)
import pandas as pd; pd.DataFrame(rows).to_csv("report/table_privacy.csv", index=False); print(pd.DataFrame(rows).to_string(index=False))
