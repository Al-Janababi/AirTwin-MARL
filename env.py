"""Gym-like batched environment (numpy only) around the BoxTwin. E parallel windows of H hours; 12 agents; 3 actions each."""
import numpy as np
import twin as TW
OBS = 14
W_DEFAULT = dict(w_c=1.0, w_e=0.5, w_p=100.0, w_b=1.0)   # tuned on the validation split (see sweep in README)

class UrbanEnv:
    def __init__(self, T, D, S, G, lo, hi, H=168, weights=None, flip_wind=False, baseline=False):
        self.T, self.D, self.S, self.G, self.lo, self.hi, self.H = T, D, S, G, lo, hi, H
        self.w = dict(W_DEFAULT, **(weights or {})); self.flip = -1.0 if flip_wind else 1.0
        self.C_obs = D["C"].astype(np.float64); self.u = D["u"].astype(np.float64) * self.flip; self.v = D["v"].astype(np.float64) * self.flip
        self.temp = D["temp"].astype(np.float64); self.hour = D["hour"].astype(np.float64)
        deg = np.maximum(G["A"].sum(1, keepdims=True), 1); self.Anorm = G["A"] / deg; self.cref = T.CREF; self.baseline = baseline
        if baseline: self._precompute_baseline()
    def _precompute_baseline(self):
        """Action-independent per-hour reference values of the three loss terms along the NO-CONTROL trajectory (= the observed series).
        Subtracting them from the reward is a pure baseline (it does not depend on the agents' actions), so the optimal policy is unchanged
        while the variance caused by exogenous weather/emission swings is removed."""
        n = len(self.S); self.Lc0 = np.zeros((n, 12)); self.Lp0 = np.zeros((n, 12)); self.Lb0 = np.zeros((n, 12)); z = np.zeros((1, 12, 3))
        for a in range(0, n, 3000):
            b = min(n, a + 3000); zz = np.broadcast_to(z, (b - a, 12, 3)); C = self.C_obs[a:b]
            Cn, Sa, phi, lam, M = self.T.step(C, self.S[a:b], self.u[a:b], self.v[a:b], zz); r = self.T.residual(C, Cn, Sa, M, lam)
            self.Lc0[a:b] = (Cn / self.cref).mean(-1); self.Lp0[a:b] = (r ** 2).mean(-1); self.Lb0[a:b] = (np.maximum(Cn / TW.LIMIT - 1.0, 0.0) ** 2).mean(-1)
    def sample_starts(self, rng, E): return rng.integers(self.lo, self.hi - self.H - 1, size=E)
    def reset(self, starts):
        self.t0 = np.asarray(starts); self.k = 0; E = len(self.t0); self.E = E
        self.C = self.C_obs[self.t0].copy(); self.prev = np.zeros((E, 12, 3))
        self.acc_ctrl = np.zeros((E, 12, 2)); self.acc_obs = np.zeros((E, 12, 2)); self.acc_r2 = np.zeros((E, 12)); self.acc_rew = np.zeros((E, 12)); self.acc_common = np.zeros((E, 12))
        return self._obs()
    def _obs(self):
        t = self.t0 + self.k; c = self.C / self.cref; nb = np.einsum("ij,ejs->eis", self.Anorm, c)
        hr = self.hour[t] / 24.0 * 2 * np.pi; E_nom = np.maximum(self.S[t], 0.0) / self.cref
        f = lambda x: np.broadcast_to(x[:, :, None], (self.E, 12, 1))
        return np.concatenate([c, nb, f(self.u[t] / 5.0), f(self.v[t] / 5.0), f((self.temp[t] - 12.0) / 15.0),
                               np.broadcast_to(np.sin(hr)[:, None, None], (self.E, 12, 1)), np.broadcast_to(np.cos(hr)[:, None, None], (self.E, 12, 1)),
                               E_nom, self.prev], -1).astype(np.float32)          # 2+2+2+1+2+2+3 = 14
    def step(self, a):
        a = np.clip(a, 0.0, 1.0); t = self.t0 + self.k
        Cn, Sa, phi, lam, M = self.T.step(self.C, self.S[t], self.u[t], self.v[t], a)
        r = self.T.residual(self.C, Cn, Sa, M, lam)
        Lc = (Cn / self.cref).mean(-1); Lcost = (a[..., 0] ** 2 + a[..., 1] ** 2 + 0.5 * a[..., 2] ** 2) / 2.5
        Lp = (r ** 2).mean(-1); Lb = (np.maximum(Cn / TW.LIMIT - 1.0, 0.0) ** 2).mean(-1)
        w = self.w
        if self.baseline: rew = -(w["w_c"] * (Lc - self.Lc0[t]) + w["w_e"] * Lcost + w["w_p"] * (Lp - self.Lp0[t]) + w["w_b"] * (Lb - self.Lb0[t]))
        else: rew = -(w["w_c"] * Lc + w["w_e"] * Lcost + w["w_p"] * Lp + w["w_b"] * Lb)
        self.acc_rew += rew; self.acc_common += -(Lc + 0.5 * Lcost)
        self.acc_ctrl += Cn; self.acc_obs += self.C_obs[t + 1]; self.acc_r2 += (r ** 2).mean(-1)
        self.C = Cn; self.prev = a; self.k += 1
        return (self._obs() if self.k < self.H else None), rew, self.k >= self.H
    def metrics(self, sigma_mean=None):
        """Pooled over the E windows of this rollout."""
        H, E = self.H, self.E; sc, so = self.acc_ctrl.sum((0, 1)), self.acc_obs.sum((0, 1))
        red = 100.0 * (1.0 - sc / so)                                                      # [PM2.5, NO2] % reduction
        # TMI on zonal integrated normalised mass (pooled over windows)
        M0 = (self.acc_obs / self.cref).sum((0, 2)); Mp = (self.acc_ctrl / self.cref).sum((0, 2)); d = M0 - Mp
        G_, R_ = d[d > 0].sum(), -d[d < 0].sum(); rem, red_ = max(0.0, G_ - R_), min(G_, R_)
        tmi, defined = (rem / (rem + red_), True) if G_ > 0 else (0.0, False)
        return dict(pm25_red=red[0], no2_red=red[1], pre=float(self.acc_r2.sum() / (E * H * 12)), tmi=float(tmi), tmi_defined=bool(defined),
                    reward_train=float(self.acc_rew.sum() / (E * H * 12)), reward_common=float(self.acc_common.sum() / (E * H * 12)),
                    zone_red_pm25=(100.0 * (1.0 - self.acc_ctrl[..., 0].sum(0) / self.acc_obs[..., 0].sum(0))).tolist(),
                    zone_mean_pm25_ctrl=(self.acc_ctrl[..., 0].sum(0) / (E * H)).tolist(), zone_mean_pm25_obs=(self.acc_obs[..., 0].sum(0) / (E * H)).tolist())
def split_bounds(n):  # train 72% / validation 8% / test 20% of the time axis (chronological)
    a, b = int(0.72 * n), int(0.80 * n); return (0, a), (a, b), (b, n - 1)
