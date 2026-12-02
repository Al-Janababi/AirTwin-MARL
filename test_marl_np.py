import numpy as np, marl_np as M
rng = np.random.default_rng(0)
for kind in ("marl", "central", "ma2c"):
    pol = M.Policy(kind, h=8, rng=rng); m = 6
    # perturb away from the trivial init so every gradient is non-zero
    for p in pol.opt.p: p += 0.05 * rng.standard_normal(p.shape)
    o = rng.standard_normal((m, M.NA, M.OBS)); mean, std = pol.dist(o); x = mean + std * rng.standard_normal(mean.shape)
    lp_old = pol.logp(mean, std, x) + 0.01 * rng.standard_normal(pol.logp(mean, std, x).shape)
    nprime = lp_old.shape[1]; A = rng.standard_normal((m, nprime)); Rt = rng.standard_normal((m, nprime))
    for algo in (("ppo", "a2c") if kind != "central" else ("ppo",)):
        loss, grads = M.loss_and_grads(pol, o, x, lp_old, A, Rt, algo); worst = 0.0
        for gi, (p, g) in enumerate(zip(pol.opt.p, grads)):
            for _ in range(3):
                idx = tuple(rng.integers(0, s) for s in p.shape); old = p[idx]; eps = 1e-6
                p[idx] = old + eps; lp_ = M.loss_and_grads(pol, o, x, lp_old, A, Rt, algo)[0]; p[idx] = old - eps; lm = M.loss_and_grads(pol, o, x, lp_old, A, Rt, algo)[0]; p[idx] = old
                num = (lp_ - lm) / (2 * eps); worst = max(worst, abs(num - g[idx]) / (abs(num) + abs(g[idx]) + 1e-8))
        print(f"{kind:8s}{algo:5s} max relative gradient error over {3*len(grads)} sampled params: {worst:.2e}"); assert worst < 1e-4, (kind, algo, worst)
print("gradient checks passed")
