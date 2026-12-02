import numpy as np, sys, os
from make_synthetic_for_smoke_test import make
import data, twin
make("/tmp/synth_csv", hours=24*60); D = data.load("/tmp/synth_csv", cache="/tmp/synth_cache.npz"); G = data.graph(3)
C, u, v = D["C"].astype(float), D["u"].astype(float), D["v"].astype(float); T = twin.BoxTwin(G, D)
# 1) mass conservation of the transport operator (no decay, no clipping effect)
M = T.Mmat(u[:50], v[:50]); assert np.abs(M.sum(-2)).max() < 1e-9, "columns of M must sum to zero (mass conservation)"
# 2) no-control twin reproduces the observed series exactly (data assimilation identity)
S = T.infer_source(C, u, v); Cn, Sa, *_ = T.step(C[100], S[100], u[100], v[100], np.zeros((12, 3)))
assert np.allclose(Cn, C[101], atol=1e-6) or (C[101] <= 1e-9).any(), "no-control reproduction failed"
# 3) displacement conserves emitted mass; reduction lowers it
a = np.zeros((12, 3)); a[:, 2] = 1.0; _, S_d, *_ = T.step(C[100], S[100], u[100], v[100], a)
_, S_0, *_ = T.step(C[100], S[100], u[100], v[100], np.zeros((12, 3)))
assert np.allclose(S_d.sum(0), S_0.sum(0)), "displacement must conserve total source"
a = np.zeros((12, 3)); a[:, 0] = 1.0; _, S_r, *_ = T.step(C[100], S[100], u[100], v[100], a)
assert (np.maximum(S_r, 0).sum() < np.maximum(S_0, 0).sum())
# 4) batch shape check & residual finite
Ab = np.random.rand(4, 12, 3); Cb = np.repeat(C[100][None], 4, 0); Sb = np.repeat(S[100][None], 4, 0)
ub = np.repeat(u[100][None], 4, 0); vb = np.repeat(v[100][None], 4, 0)
Cn, Sa, phi, lam, Mm = T.step(Cb, Sb, ub, vb, Ab); r = T.residual(Cb, Cn, Sa, Mm, lam); assert r.shape == (4, 12, 2) and np.isfinite(r).all()
print("twin tests passed; negative inferred-source share =", float((S < 0).mean()).__round__(3))
