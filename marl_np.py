"""NumPy implementation (manual back-propagation) of the agents used when PyTorch is unavailable. Same algorithms as marl.py:
batched per-agent tanh MLPs, PPO (clipped) / A2C, CTDE critic, client-level DP-FedAvg. Hidden width is a parameter (default 64)."""
import numpy as np
OBS, NA, ADIM = 14, 12, 3
def sigmoid(z): return 1.0 / (1.0 + np.exp(-z))

class BMLP:
    """N independent MLPs, tanh hidden units. x:[B,N,i] -> [B,N,o]."""
    def __init__(s, N, i, h, o, nh=2, out_gain=1.0, out_bias=0.0, rng=None):
        rng = rng or np.random.default_rng(0); dims = [i] + [h] * nh + [o]; s.W, s.b = [], []
        for li, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            g = out_gain if li == len(dims) - 2 else np.sqrt(2.0); w = rng.normal(size=(a, b)); q, r = np.linalg.qr(w if a >= b else w.T); q = q * np.sign(np.diag(r)); w = (q if a >= b else q.T) * g
            s.W.append(np.repeat(w[None], N, 0).copy()); s.b.append(np.full((N, b), out_bias if li == len(dims) - 2 else 0.0))
    def params(s): return s.W + s.b
    def forward(s, x, cache=False):
        acts = [x]
        for li, (W, b) in enumerate(zip(s.W, s.b)):
            x = np.einsum("bni,nio->bno", x, W) + b[None]
            if li < len(s.W) - 1: x = np.tanh(x)
            acts.append(x)
        return (x, acts) if cache else x
    def backward(s, acts, dout):
        """returns grads in the order of params(): W grads then b grads; dout:[B,N,o]"""
        gW, gb = [None] * len(s.W), [None] * len(s.W); d = dout
        for li in reversed(range(len(s.W))):
            a_in = acts[li]; gW[li] = np.einsum("bni,bno->nio", a_in, d); gb[li] = d.sum(0)
            if li > 0: d = np.einsum("bno,nio->bni", d, s.W[li]) * (1.0 - acts[li] ** 2)
        return gW + gb

class Adam:
    def __init__(s, params, lr): s.p, s.lr, s.m, s.v, s.t = params, lr, [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params], 0
    def step(s, grads, clip=0.5):
        gn = np.sqrt(sum((g ** 2).sum() for g in grads)); sc = min(1.0, clip / (gn + 1e-12)); s.t += 1
        for p, g, m, v in zip(s.p, grads, s.m, s.v):
            g = g * sc; m *= 0.9; m += 0.1 * g; v *= 0.999; v += 0.001 * g * g
            p -= s.lr * (m / (1 - 0.9 ** s.t)) / (np.sqrt(v / (1 - 0.999 ** s.t)) + 1e-8)

class Policy:
    """kind: 'marl' (12 actors + CTDE critic with 12 heads) | 'central' (one actor, 36 actions) | 'ma2c' (12 actors + 12 local critics)."""
    def __init__(s, kind, h=64, rng=None, lr=3e-4):
        rng = rng or np.random.default_rng(0); s.kind = kind
        if kind == "central":
            s.actor = BMLP(1, NA * OBS, h, NA * ADIM, out_gain=0.01, out_bias=-1.0, rng=rng); s.log_std = np.full((1, NA * ADIM), -1.6); s.critic = BMLP(1, NA * OBS, h, 1, rng=rng)
        else:
            s.actor = BMLP(NA, OBS, h, ADIM, out_gain=0.01, out_bias=-1.0, rng=rng); s.log_std = np.full((NA, ADIM), -1.6)
            s.critic = BMLP(1, NA * OBS, h, NA, rng=rng) if kind == "marl" else BMLP(NA, OBS, h, 1, rng=rng)
        s.opt = Adam(s.actor.params() + [s.log_std] + s.critic.params(), lr)     # in-place updates keep array identity
    def fed_params(s): return s.actor.params() + [s.log_std]
    def _in(s, o): return o.reshape(o.shape[0], 1, -1) if s.kind == "central" else o
    def dist(s, o, cache=False):
        B = o.shape[0]; z, acts = s.actor.forward(s._in(o), True); mean = sigmoid(z)
        if s.kind == "central": mean = mean.reshape(B, NA, ADIM)
        std = np.broadcast_to(np.exp(s.log_std).reshape(-1, NA, ADIM) if s.kind == "central" else np.exp(s.log_std)[None], mean.shape)
        return (mean, std, acts) if cache else (mean, std)
    def logp(s, mean, std, x):
        lp = -0.5 * ((x - mean) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)
        return lp.sum((1, 2))[:, None] if s.kind == "central" else lp.sum(-1)
    def value(s, o, cache=False):
        B = o.shape[0]
        if s.kind == "central": v, a = s.critic.forward(o.reshape(B, 1, -1), True); v = v.reshape(B, 1)
        elif s.kind == "marl": v, a = s.critic.forward(o.reshape(B, 1, -1), True); v = v.reshape(B, NA)
        else: v, a = s.critic.forward(o, True); v = v[..., 0]
        return (v, a) if cache else v
    def sigma_mean(s): return np.exp(s.log_std)

def pce_from_sigma(sig): return float(np.minimum(1.0, sig * np.sqrt(2 * np.pi * np.e)).mean())

def rollout(env, pol, starts, rng, deterministic=False, controller=None):
    obs = env.reset(starts); O, X, LP, R, V = [], [], [], [], []
    while True:
        if controller is not None: a = controller(env, obs); x = None
        else:
            mean, std = pol.dist(obs); x = mean if deterministic else mean + std * rng.standard_normal(mean.shape); a = x
            O.append(obs); X.append(x); LP.append(pol.logp(mean, std, x)); V.append(pol.value(obs))
        obs2, rew, done = env.step(a)
        if controller is None: R.append(rew if pol.kind != "central" else rew.mean(-1, keepdims=True))
        if done: break
        obs = obs2
    if controller is not None: return None
    V = np.stack(V); return dict(O=np.stack(O), X=np.stack(X), LP=np.stack(LP), R=np.stack(R), V=V, last_v=np.zeros_like(V[-1]))

def gae(R, V, last_v, gamma=0.9, lam=0.9):
    T = R.shape[0]; adv = np.zeros_like(R); g = np.zeros_like(last_v)
    for t in reversed(range(T)):
        nv = last_v if t == T - 1 else V[t + 1]; g = R[t] + gamma * nv - V[t] + gamma * lam * g; adv[t] = g
    return adv, adv + V

def loss_and_grads(pol, o, x, lp_old, A, Rt, algo="ppo", clip=0.2):
    m = o.shape[0]; mean, std, aacts = pol.dist(o, True); lp = pol.logp(mean, std, x); v, cacts = pol.value(o, True); nprime = lp.shape[1]
    if algo == "ppo":
        ratio = np.exp(lp - lp_old); s1 = ratio * A; s2 = np.clip(ratio, 1 - clip, 1 + clip) * A; la = -np.minimum(s1, s2).mean()
        active = ((A >= 0) & (ratio < 1 + clip)) | ((A < 0) & (ratio > 1 - clip)); dlp = -(A * ratio * active) / (m * nprime)
    else: la = -(lp * A).mean(); dlp = -A / (m * nprime)
    loss = la + 0.5 * ((v - Rt) ** 2).mean()
    coef = dlp[:, 0][:, None, None] if pol.kind == "central" else dlp[:, :, None]
    dmean = coef * (x - mean) / std ** 2; shp = (m, 1, NA * ADIM) if pol.kind == "central" else (m, NA, ADIM)
    dz = (dmean * mean * (1 - mean)).reshape(shp); gA = pol.actor.backward(aacts, dz)
    g_ls = (coef * (((x - mean) / std) ** 2 - 1.0)).sum(0).reshape(pol.log_std.shape)
    dv = (v - Rt) / (m * v.shape[1]); dv = dv.reshape(m, 1, -1) if pol.kind in ("central", "marl") else dv[..., None]
    gC = pol.critic.backward(cacts, dv)
    return loss, gA + [g_ls] + gC

def update(pol, B, rng, algo="ppo", epochs=6, mbs=256, clip=0.2):
    adv, ret = gae(B["R"], B["V"], B["last_v"]); T, E = adv.shape[:2]; n = T * E
    O = B["O"].reshape(n, NA, OBS); X = B["X"].reshape(n, NA, ADIM); LP = B["LP"].reshape(n, -1); A = adv.reshape(n, -1); Rt = ret.reshape(n, -1)
    A = (A - A.mean(0, keepdims=True)) / (A.std(0, keepdims=True) + 1e-8)
    for _ in range(1 if algo == "a2c" else epochs):
        idx = rng.permutation(n) if algo == "ppo" else np.arange(n); step = mbs if algo == "ppo" else n
        for k in range(0, n, step):
            j = idx[k:k + step]; _, g = loss_and_grads(pol, O[j], X[j], LP[j], A[j], Rt[j], algo, clip); pol.opt.step(g)

def fed_round(pol, global_state, c, z, rng):
    """Client-level DP-FedAvg with distributed Gaussian noise: clip each client's update to L2 norm c, add N(0, z^2 c^2 / K) per coordinate, average. Equal weights."""
    P = pol.fed_params(); K = P[0].shape[0]; deltas = [p - g for p, g in zip(P, global_state)]
    norms = np.sqrt(sum((d.reshape(K, -1) ** 2).sum(1) for d in deltas)); scale = np.minimum(1.0, c / (norms + 1e-12)); new = []
    for d, g, p in zip(deltas, global_state, P):
        d = d * scale.reshape(-1, *([1] * (d.ndim - 1)))
        if z > 0: d = d + rng.standard_normal(d.shape) * (z * c / np.sqrt(K))
        gn = g + d.mean(0, keepdims=True); p[...] = np.broadcast_to(gn, p.shape); new.append(gn.copy())
    return new, float(norms.mean())
