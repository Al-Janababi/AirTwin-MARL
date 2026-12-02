"""Statistical reporting + regenerated result figures from YOUR raw per-seed logs (reviewer R1-5, R1-8, R2-1, R2-5).

INPUT 1  final_metrics.csv   columns: method, seed, pm25_red, no2_red, pre, pce, tmi, episodes_to_converge
INPUT 2  curves.csv          columns: method, seed, episode, reward, pre, pce, tmi       (optional, for figures)
Seeds must match across methods (same seed -> same meteorology/emission realisation) so paired tests are valid.
Usage:  python stats_and_figures.py final_metrics.csv [curves.csv] --ref AirTwin-MARL
"""
import sys, argparse, itertools, numpy as np, pandas as pd
from scipy import stats
METRICS = {"pm25_red": "PM2.5 reduction (%)", "no2_red": "NO2 reduction (%)", "pre": "PRE", "pce": "PCE", "tmi": "TMI", "pre_rel": "PRE / PRE(no control)", "windrev_pm25_red": "PM2.5 reduction, reversed wind (%)",
           "episodes_to_converge": "Episodes to converge"}

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for rank, idx in enumerate(o):
        run = max(run, (m - rank) * p[idx]); adj[idx] = min(1.0, run)
    return adj

def boot_ci(d, n=20000, seed=0):
    rng = np.random.default_rng(seed); b = rng.choice(d, (n, len(d)), replace=True).mean(1)
    return np.percentile(b, [2.5, 97.5])

def summarise(df, ref):
    rows = []
    for met, label in METRICS.items():
        if met not in df: continue
        piv = df.pivot(index="seed", columns="method", values=met)
        ps, others = [], [m for m in piv.columns if m != ref]
        for o in others:
            d = piv[ref] - piv[o]; n = len(d)
            t, p = stats.ttest_rel(piv[ref], piv[o]); dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.inf
            lo, hi = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(n))
            blo, bhi = boot_ci(d.values)
            rows.append(dict(metric=label, comparison=f"{ref} vs {o}", n_seeds=n, mean_ref=piv[ref].mean(), sd_ref=piv[ref].std(ddof=1),
                             mean_other=piv[o].mean(), sd_other=piv[o].std(ddof=1), mean_diff=d.mean(), ci95_t=f"[{lo:.3f}, {hi:.3f}]",
                             ci95_boot=f"[{blo:.3f}, {bhi:.3f}]", cohen_dz=dz, p_raw=p)); ps.append(p)
        adj = holm(ps)
        for r, a in zip(rows[-len(ps):], adj): r["p_holm"] = a; r["sig"] = "***" if a < .001 else "**" if a < .01 else "*" if a < .05 else "n.s."
    return pd.DataFrame(rows)

def mean_sd_table(df):
    g = df.groupby("method")[[m for m in METRICS if m in df]].agg(["mean", "std"])
    out = pd.DataFrame(index=g.index)
    for m in METRICS:
        if m in df: out[METRICS[m]] = g[m].apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1)
    return out

def curves(cdf, ref, out="fig_"):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    for met, lab in [("reward", "Cumulative reward"), ("pre", "PRE"), ("pce", "PCE"), ("tmi", "TMI")]:
        if met not in cdf: continue
        fig, ax = plt.subplots(figsize=(6.4, 4))
        for m, g in cdf.groupby("method"):
            s = g.groupby("episode")[met].agg(["mean", "std"]); lw = 2.6 if m == ref else 1.6
            ax.plot(s.index, s["mean"], lw=lw, label=m); ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], alpha=.15)
        ax.set_xlabel("Training episode"); ax.set_ylabel(lab); ax.grid(alpha=.3); ax.legend(fontsize=8)
        if met in ("pre",): ax.set_yscale("log")
        fig.tight_layout(); fig.savefig(f"{out}{met}.png", dpi=300); plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("final"); ap.add_argument("curves", nargs="?"); ap.add_argument("--ref", default="AirTwin-MARL")
    a = ap.parse_args(); df = pd.read_csv(a.final)
    assert df.groupby("method").seed.nunique().nunique() == 1, "all methods must have identical seed sets"
    if df.seed.nunique() < 10: print("WARNING: <10 seeds - consider 10-20 seeds (Henderson 2018; Agarwal 2021); with n=5 the t-test has low power.")
    mean_sd_table(df).to_csv("table_mean_sd.csv"); summarise(df, a.ref).to_csv("table_significance.csv", index=False)
    print(mean_sd_table(df).to_string()); print(summarise(df, a.ref)[["metric", "comparison", "mean_diff", "cohen_dz", "p_raw", "p_holm", "sig"]].to_string())
    if a.curves: curves(pd.read_csv(a.curves), a.ref)
