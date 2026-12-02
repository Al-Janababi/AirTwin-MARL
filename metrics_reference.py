"""Reference implementations of PRE, PCE and TMI with explicit edge-case handling (reviewer R3-3).
Run `python metrics_reference.py` to execute the property tests."""
import numpy as np

def pre(residual, cell_area, dt):
    """PRE = 1/(T|Omega|) * sum_t sum_cells r^2 * area * dt.  residual: array [T, n_cells] of finite-volume residuals."""
    r = np.asarray(residual, float); T = r.shape[0] * dt; area = np.asarray(cell_area, float)
    return float((r**2 * area[None, :]).sum() * dt / (T * area.sum()))

def pce_discrete(probs):
    """probs: [T, N, |A|] action probabilities. Normalised Shannon entropy in [0,1]."""
    p = np.clip(np.asarray(probs, float), 1e-12, 1.0)
    H = -(p * np.log(p)).sum(-1) / np.log(p.shape[-1])
    return float(H.mean())

def pce_gaussian(sigma, a_range):
    """Gaussian policies on a bounded action range: effective-width ratio sigma*sqrt(2*pi*e)/range, clipped to [0,1]."""
    s = np.asarray(sigma, float)
    return float(np.minimum(1.0, s * np.sqrt(2 * np.pi * np.e) / a_range).mean())

def tmi(M0_zone, Mpi_zone, eps=0.0):
    """True Mitigation Index from per-zone integrated pollutant mass (baseline M0 vs controlled Mpi).
    d_i = M0_i - Mpi_i ; G = sum d_i^+ (zonal improvement), R = sum d_i^- (zonal deterioration).
    removed = max(0, G-R) ; redistributed = min(G, R) ; removed + redistributed = G  => TMI = removed/G in [0,1].
    Returns (value, defined). If G == 0 (no zone improved) TMI is defined as 0 and flagged as 'undefined window'."""
    d = np.asarray(M0_zone, float) - np.asarray(Mpi_zone, float)
    G = d[d > 0].sum(); R = -d[d < 0].sum()
    removed, redistributed = max(0.0, G - R), min(G, R)
    if G + eps <= 0:
        return 0.0, False
    return float(removed / (removed + redistributed + eps)), True

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # 1) bounds: TMI in [0,1] for 100k random zonal configurations
    vals = []
    for _ in range(100000):
        M0 = rng.uniform(0, 10, 12); Mp = M0 + rng.normal(0, 3, 12)
        v, ok = tmi(M0, np.maximum(Mp, 0)); vals.append(v)
    assert min(vals) >= 0 and max(vals) <= 1, "bounds violated"
    # 2) pure redistribution -> 0 ; pure removal -> 1 ; no change -> flagged undefined
    M0 = np.array([5., 5., 5.]); assert tmi(M0, np.array([3., 7., 5.]))[0] == 0.0
    assert tmi(M0, np.array([3., 4., 4.]))[0] == 1.0
    assert tmi(M0, M0) == (0.0, False)
    # 3) PRE: zero for an exact solution, positive otherwise ; PCE: uniform -> 1, deterministic -> 0
    assert pre(np.zeros((10, 12)), np.ones(12), 1.0) == 0.0 and pre(np.ones((10, 12)), np.ones(12), 1.0) == 1.0
    assert abs(pce_discrete(np.full((5, 3, 4), .25)) - 1) < 1e-9
    assert pce_discrete(np.tile([1, 0, 0, 0], (5, 3, 1))) < 1e-6
    print("all metric property tests passed (TMI in [0,1]; undefined case flagged; PRE>=0; PCE in [0,1])")
