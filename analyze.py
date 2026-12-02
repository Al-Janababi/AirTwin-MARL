"""Collects results/ -> final_metrics.csv, curves.csv, significance tables and ALL result figures (legends use the name AirTwin-MARL).
   python analyze.py --results results --out report"""
import argparse, glob, json, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; sys.path.insert(0, os.path.dirname(__file__)); import stats_and_figures as SF
REF = "AirTwin-MARL"
CTRL = "AirTwin-MARL (reward-scale control)"; MM = "MAPPO (matched reward scale)"; CM = "Centralized DRL (matched reward scale)"; AR = "AR forecaster + rule"
FIG_T5 = [AR, "Centralized DRL (PPO)", "MAPPO", REF, CTRL]
CMP = ["Centralized DRL (PPO)", "MA2C", "MAPPO", "Federated DRL (no physics)", "Physics-guided DRL (central)", "AirTwin-MARL (reward-scale control)", REF]
ABL = [REF, "AirTwin-MARL (reward-scale control)", "Federated DRL (no physics)", "Physics-guided MARL (no federation)", "Physics-guided DRL (central)", "AirTwin-MARL w/o digital twin"]
ABL_LABEL = {REF: "Full AirTwin-MARL", "AirTwin-MARL (reward-scale control)": "PDE term replaced by equal concentration weight", "Federated DRL (no physics)": "w/o physics-guided reward", "Physics-guided MARL (no federation)": "w/o federated learning",
             "Physics-guided DRL (central)": "w/o multi-agent (central policy)", "AirTwin-MARL w/o digital twin": "w/o digital twin (no inter-zone transport in training)"}

def convergence(c):
    """first episode where the 10-episode moving average of the common reward reaches 95% of the way from its initial to its final level (<= episodes)."""
    r = c.sort_values("episode")["reward_common"].rolling(10, min_periods=1).mean().values; r0, rf = r[9] if len(r) > 9 else r[0], r[-10:].mean()
    thr = r0 + 0.95 * (rf - r0); hit = np.where(r >= thr)[0] if rf >= r0 else np.where(r <= thr)[0]; return int(hit[0] + 1) if len(hit) else len(r)

def load(results):
    rows, cur = [], []
    for f in sorted(glob.glob(os.path.join(results, "*", "seed*", "result.json"))):
        r = json.load(open(f)); t, w, v = r["test"], r["windrev"], r["val"]
        row = dict(method=r["method"], seed=r["seed"], pm25_red=t["pm25_red"], no2_red=t["no2_red"], pre=t["pre"], pce=t["pce"], tmi=t["tmi"], tmi_defined=t["tmi_defined"],
                   windrev_pm25_red=100.0*(1.0-np.mean(w["zone_mean_pm25_ctrl"])/np.mean(r["windrev_nocontrol"]["zone_mean_pm25_ctrl"])) if "windrev_nocontrol" in r else np.nan, windrev_pre=w["pre"]/r["windrev_nocontrol"]["pre"] if "windrev_nocontrol" in r else np.nan, windrev_tmi=w["tmi"], pre_nocontrol=r.get("nocontrol", {}).get("pre", np.nan), pre_rel=t["pre"]/r["nocontrol"]["pre"] if "nocontrol" in r else np.nan, val_pre=v["pre"], val_tmi=v["tmi"], val_pm25_red=v["pm25_red"], minutes=r["minutes"])
        cf = os.path.join(os.path.dirname(f), "curves.csv")
        if os.path.exists(cf):
            c = pd.read_csv(cf); row["episodes_to_converge"] = convergence(c); c.insert(0, "seed", r["seed"]); c.insert(0, "method", r["method"]); cur.append(c)
        row.update({f"zone_{i}": x for i, x in enumerate(t["zone_red_pm25"])}); row["zone_mean_pm25_ctrl"] = t["zone_mean_pm25_ctrl"]; row["zone_mean_pm25_obs"] = t["zone_mean_pm25_obs"]; rows.append(row)
    return pd.DataFrame(rows), (pd.concat(cur) if cur else pd.DataFrame())

def ms(g, k): return f"{g[k].mean():.3f} ± {g[k].std(ddof=1):.3f}"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); ap.add_argument("--out", default="report"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df, cur = load(a.results); flat = df.drop(columns=["zone_mean_pm25_ctrl", "zone_mean_pm25_obs"]); flat.to_csv(f"{a.out}/final_metrics.csv", index=False); cur.to_csv(f"{a.out}/curves.csv", index=False)
    seeds = df.groupby("method").seed.nunique(); print("seeds per method:\n", seeds.to_string())
    metrics = ["pm25_red", "no2_red", "pre", "pre_rel", "pce", "tmi", "episodes_to_converge", "windrev_pm25_red", "windrev_pre"]
    T = pd.DataFrame({m: {k: ms(g, k) for k in metrics if k in g and g[k].notna().any()} for m, g in df.groupby("method")}).T; T.to_csv(f"{a.out}/table_mean_sd.csv")
    sig = []
    keep = ["method", "seed", "pm25_red", "no2_red", "pre", "pre_rel", "pce", "tmi", "episodes_to_converge", "windrev_pm25_red"]
    for name, grp, ref in (("comparison", CMP + [AR], REF), ("ablation", ABL, REF), ("scale-control", [CTRL, REF, MM, CM], CTRL), ("matched-scale", [MM, CM, "MAPPO", "Centralized DRL (PPO)"], MM)):
        sub = flat[flat.method.isin(grp)]
        if ref in sub.method.values and sub.method.nunique() > 1:
            s = SF.summarise(sub[[c for c in sub.columns if c in keep]], ref); s.insert(0, "family", name); sig.append(s)
    if sig: pd.concat(sig).to_csv(f"{a.out}/table_significance.csv", index=False)
    # spearman between TMI and PM2.5 reduction across all runs (requested in Sec 5.6)
    from scipy.stats import spearmanr; ok = flat.dropna(subset=["tmi", "pm25_red"]); rho, p = spearmanr(ok.tmi, ok.pm25_red); open(f"{a.out}/spearman_tmi_vs_pm25.txt", "w").write(f"rho={rho:.3f}, p={p:.3g}, n={len(ok)}\n")
    col = {m: plt.cm.tab20.colors[i % 20] for i, m in enumerate(sorted(df.method.unique()))}
    # Fig 3/6/7/8: training curves (mean +- SD over seeds), common reward
    for fig, (k, lab, ylog) in {"fig3_learning_curves": ("pm25_red", "PM2.5 reduction in training rollouts (%)", False), "fig6_pre": ("pre", "PRE (training rollouts)", True), "fig7_pce": ("pce", "PCE", False), "fig8_tmi": ("tmi", "TMI (training rollouts)", False)}.items():
        if cur.empty: break
        f, ax = plt.subplots(figsize=(6.4, 4))
        for m in [x for x in CMP + [MM] if x in cur.method.unique()]:
            g = cur[cur.method == m].groupby("episode")[k].agg(["mean", "std"]); sm = g["mean"].rolling(5, min_periods=1).mean()
            ax.plot(g.index, sm, lw=2.6 if m == REF else 1.4, color=col[m], label=m); ax.fill_between(g.index, sm - g["std"], sm + g["std"], color=col[m], alpha=.12)
        ax.set_xlabel("Training episode"); ax.set_ylabel(lab); ax.grid(alpha=.3); ax.legend(fontsize=7)
        if ylog: ax.set_yscale("log")
        f.tight_layout(); f.savefig(f"{a.out}/{fig}.png", dpi=300); plt.close(f)
    # Fig 5: reductions with SD
    f, ax = plt.subplots(figsize=(6.4, 4)); present = [m for m in FIG_T5 if m in df.method.unique()]; x = np.arange(len(present)); wd = .38
    for j, (k, lab) in enumerate((("pm25_red", "PM2.5"), ("no2_red", "NO$_2$"))):
        ax.bar(x + (j - .5) * wd, [df[df.method == m][k].mean() for m in present], wd, yerr=[df[df.method == m][k].std(ddof=1) for m in present], capsize=3, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(present, fontsize=7, rotation=20, ha='right'); ax.set_ylabel("Reduction vs. no control (%)"); ax.legend(); ax.grid(axis="y", alpha=.3); f.tight_layout(); f.savefig(f"{a.out}/fig5_reductions.png", dpi=300); plt.close(f)
    # Fig 4: spatial map (station coordinates) no control vs AirTwin-MARL, mean over seeds
    import data as DT; r = df[df.method == REF]
    if len(r):
        obs = np.mean(np.stack(r.zone_mean_pm25_obs.values), 0); ctl = np.mean(np.stack(r.zone_mean_pm25_ctrl.values), 0); lat = [DT.COORDS[s][0] for s in DT.STATIONS]; lon = [DT.COORDS[s][1] for s in DT.STATIONS]
        f, axs = plt.subplots(1, 2, figsize=(9, 3.9), sharex=True, sharey=True); vmax = max(obs.max(), ctl.max())
        for ax, vals, t in zip(axs, (obs, ctl), ("No control (observed series)", "AirTwin-MARL")):
            sc = ax.scatter(lon, lat, c=vals, s=260, cmap="YlOrRd", vmin=0, vmax=vmax, edgecolor="k"); ax.set_title(t, fontsize=10); ax.set_xlabel("Longitude (°E)")
            for i, s in enumerate(DT.STATIONS): ax.annotate(str(i + 1), (lon[i], lat[i]), ha="center", va="center", fontsize=7)
        axs[0].set_ylabel("Latitude (°N)"); f.colorbar(sc, ax=axs, label="Mean PM2.5 (µg m$^{-3}$), test windows"); f.savefig(f"{a.out}/fig4_spatial.png", dpi=300, bbox_inches="tight"); plt.close(f)
    # Fig 9: ablation TMI bars; Fig 10: wind reversal; Fig 11: per-zone reduction heatmap
    pa = [m for m in ABL if m in df.method.unique()]
    if pa:
        f, ax = plt.subplots(figsize=(6.6, 3.8)); ax.barh([ABL_LABEL[m] for m in pa][::-1], [df[df.method == m].pm25_red.mean() for m in pa][::-1], xerr=[df[df.method == m].pm25_red.std(ddof=1) for m in pa][::-1], capsize=3, color="#1F4E79")
        ax.set_xlabel("PM2.5 reduction (%)"); ax.grid(axis="x", alpha=.3); f.tight_layout(); f.savefig(f"{a.out}/fig9_ablation_tmi.png", dpi=300); plt.close(f)
    pm = [m for m in CMP + [MM] if m in df.method.unique()]
    if pm:
        f, ax = plt.subplots(figsize=(6.6, 4)); x = np.arange(len(pm)); wd = .38
        for j, (k, lab) in enumerate((("pm25_red", "Original wind"), ("windrev_pm25_red", "Reversed wind (counterfactual)"))):
            ax.bar(x + (j - .5) * wd, [df[df.method == m][k].mean() for m in pm], wd, yerr=[df[df.method == m][k].std(ddof=1) for m in pm], capsize=3, label=lab)
        ax.set_xticks(x); ax.set_xticklabels(pm, rotation=25, ha="right", fontsize=7); ax.set_ylabel("PM2.5 reduction (%)"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3); f.tight_layout(); f.savefig(f"{a.out}/fig10_wind_reversal.png", dpi=300); plt.close(f)
        Z = np.array([[df[df.method == m][f"zone_{i}"].mean() for i in range(12)] for m in pm]); f, ax = plt.subplots(figsize=(8, 3.4)); im = ax.imshow(Z, aspect="auto", cmap="viridis")
        ax.set_yticks(range(len(pm))); ax.set_yticklabels(pm, fontsize=7); ax.set_xticks(range(12)); ax.set_xticklabels([str(i + 1) for i in range(12)]); ax.set_xlabel("Zone (station index)"); f.colorbar(im, label="PM2.5 reduction (%)"); f.savefig(f"{a.out}/fig11_zone_heterogeneity.png", dpi=300, bbox_inches="tight"); plt.close(f)
    print(T.to_string()); print("written to", a.out)
if __name__ == "__main__": main()
