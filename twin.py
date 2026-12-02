"""Physics-guided urban digital twin: finite-volume 'box' discretisation of
 dC/dt + div(uC) - div(K grad C) + lambda*C = S   on the 12-station graph (equal-volume cells, upwind advection).
Lie splitting per hour: n sub-steps of transport/decay, then the source S*dt is added.
Data assimilation: the nominal source S_nom is inferred from observations so the NO-CONTROL twin reproduces the observed series."""
import numpy as np
LAM = np.array([0.03, 0.08])      # 1/h removal of PM2.5, NO2  (assumption; see Table A1)
K_DIFF = 500.0                    # m2/s horizontal eddy diffusivity (assumption)
LAM_P = 0.02                      # 1/h additional sink at full purification (local devices act on a small part of the zone volume)
CTRL_SHARE = 0.3                  # share of the inferred positive source that is controllable (local anthropogenic part); the rest is regional/uncontrollable
RHO_R, RHO_Q = 0.5, 0.5           # max emission cut / max displaced fraction
NSUB = 6; DT = 1.0                # hours
CREF = np.array([70.0, 50.0])     # placeholder; overwritten with training means by BoxTwin.set_reference
LIMIT = np.array([75.0, 80.0])    # GB 3095-2012 24-h grade-II limits (ug/m3), used in the boundary/limit penalty L_BC

class BoxTwin:
    def __init__(self, G, data, k_diff=K_DIFF, transport=True):
        self.G, self.data, self.transport = G, data, transport
        self.d = G["d"]; self.A = G["A"]; self.k = k_diff
        self.invd = np.where(self.A, 1.0 / self.d, 0.0); self.invd2 = self.invd ** 2
        self.CREF = CREF.copy()
    def set_reference(self, C_train): self.CREF = C_train.reshape(-1, 2).mean(0)
    # ---- transport matrix for a batch of wind fields: u,v shape [...,12] -> M shape [...,12,12] (per hour, 1/h)
    def Mmat(self, u, v):
        if not self.transport: return np.zeros(u.shape + (12,), np.float64)
        ui = u[..., :, None] + u[..., None, :]; vi = v[..., :, None] + v[..., None, :]
        vij = 0.5 * (ui * self.G["ex"] + vi * self.G["ey"])              # m/s along i->j (zero where no edge)
        vij = vij * 3600.0                                              # m/h
        inflow = np.maximum(-vij, 0.0) * self.invd                       # j -> i
        outflow = np.maximum(vij, 0.0) * self.invd
        diff = self.k * 3600.0 * self.invd2
        M = inflow + diff                                               # off-diagonal: gain of i from j
        diag = -(outflow + diff).sum(-1)
        idx = np.arange(12); M[..., idx, idx] = diag
        return M
    def transport_step(self, C, M, lam_vec):
        """C [...,12,2]; M [...,12,12]; lam_vec [...,12,2] removal rate (1/h). n sub-steps of explicit Euler."""
        h = DT / NSUB
        for _ in range(NSUB):
            C = C + h * (np.einsum("...ij,...js->...is", M, C) - lam_vec * C)
            C = np.maximum(C, 0.0)
        return C
    # ---- data assimilation: infer nominal source for every hour t -> t+1 from observations
    def infer_source(self, C, u, v):
        T = C.shape[0] - 1; S = np.zeros((T, 12, 2))
        for a in range(0, T, 4000):
            b = min(T, a + 4000); M = self.Mmat(u[a:b].astype(np.float64), v[a:b].astype(np.float64))
            lam = np.broadcast_to(LAM, (b - a, 12, 2))
            phi = self.transport_step(C[a:b].astype(np.float64), M, lam)
            S[a:b] = (C[a + 1:b + 1] - phi) / DT
        return S                                                         # signed: +emission, -unmodelled sink
    # ---- one controlled step. a: [...,12,3] in [0,1]  (reduce, purify, displace). Returns C_next, S_applied, mass bookkeeping
    def step(self, C, Sn, u, v, a):
        r, p, q = a[..., 0], a[..., 1], a[..., 2]
        M = self.Mmat(u, v)
        lam = LAM[None, :] + LAM_P * p[..., None] * np.array([1.0, 1.0])
        phi = self.transport_step(C, M, lam)
        E = np.maximum(Sn, 0.0); sink = np.minimum(Sn, 0.0); Ec = CTRL_SHARE * E; Eu = E - Ec
        Er = Ec * (1.0 - RHO_R * r[..., None]); disp = RHO_Q * q[..., None] * Er
        # downwind neighbour: largest positive along-edge velocity
        vij = 0.5 * ((u[..., :, None] + u[..., None, :]) * self.G["ex"] + (v[..., :, None] + v[..., None, :]) * self.G["ey"])
        vij = np.where(self.A, vij, -np.inf); jstar = vij.argmax(-1); has = np.take_along_axis(vij, jstar[..., None], -1)[..., 0] > 0
        disp = disp * has[..., None]
        recv = np.zeros_like(disp)
        for i in range(12):                                              # scatter displaced mass (loop over 12 zones; cheap)
            tgt = jstar[..., i]
            oh = np.eye(12)[tgt]                                         # [...,12]
            recv += oh[..., :, None] * disp[..., i:i + 1, :]
        S = Er - disp + recv + Eu + sink
        Cn = np.maximum(phi + S * DT, 0.0)
        return Cn, S, phi, lam, M
    # ---- independent (Crank-Nicolson) residual of the transport law on the realised step; dimensionless per zone
    def residual(self, C, Cn, S, M, lam):
        Cm = 0.5 * (C + Cn)
        rhs = np.einsum("...ij,...js->...is", M, Cm) - lam * Cm + S
        r = (Cn - C) / DT - rhs
        return r / self.CREF                                             # [...,12,2]
