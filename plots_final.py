"""Publication figures (uniform style, colour-blind-safe palette, panel letters, individual seeds and 95% CIs). Writes PNG (300/600 dpi) and PDF (vector).
   python plots_final.py --results results_np --report report --out figures_final"""
import argparse, os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
import analyze as AN, data as DT
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9, "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 100})
REF = "AirTwin-MARL"
SHORT = {"AR forecaster + rule": "Forecast + rule (no learning)", "Centralized DRL (PPO)": "Centralized PPO", "MA2C": "MA2C", "MAPPO": "MAPPO", "Federated DRL (no physics)": "Federated, no physics",
         "Physics-guided MARL (no federation)": "AirTwin-MARL w/o federation", "Physics-guided DRL (central)": "Central policy + physics", REF: "AirTwin-MARL", "AirTwin-MARL w/o digital twin": "AirTwin-MARL w/o twin transport",
         "AirTwin-MARL (reward-scale control)": "Control: AirTwin, equal conc. weight", "MAPPO (matched reward scale)": "Control: MAPPO, equal conc. weight", "Centralized DRL (matched reward scale)": "Control: PPO, equal conc. weight"}
COL = {REF: "#D55E00", "AirTwin-MARL (reward-scale control)": "#0072B2", "MAPPO (matched reward scale)": "#56B4E9", "Physics-guided MARL (no federation)": "#E69F00", "MAPPO": "#009E73",
       "Centralized DRL (PPO)": "#CC79A7", "MA2C": "#7F7F7F", "Federated DRL (no physics)": "#AA4499", "Physics-guided DRL (central)": "#882255", "AirTwin-MARL w/o digital twin": "#999933",
       "AR forecaster + rule": "#000000", "Centralized DRL (matched reward scale)": "#44AA99"}
def save(f, out, name, w_dpi=300):
    os.makedirs(out, exist_ok=True); f.savefig(f"{out}/{name}.png", dpi=w_dpi, bbox_inches="tight"); f.savefig(f"{out}/{name}.pdf", bbox_inches="tight"); plt.close(f)
def letter(ax, s): ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")
def ci(x):
    x = np.asarray(x, float); n = len(x); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n); return x.mean(), x.mean() - h, x.mean() + h

def fig_learning(cur, out):
    meths = [REF, "AirTwin-MARL (reward-scale control)", "Physics-guided MARL (no federation)", "Centralized DRL (PPO)", "MAPPO", "Federated DRL (no physics)"]
    f, axs = plt.subplots(1, 3, figsize=(7.2, 2.5)); spec = [("pm25_red", "PM$_{2.5}$ reduction (%)"), ("pre", "PRE"), ("pce", "PCE")]
    for ax, (k, lab), L in zip(axs, spec, "abc"):
        for m in meths:
            g = cur[cur.method == m].groupby("episode")[k].agg(["mean", "std"]); sm = g["mean"].rolling(7, min_periods=1, center=True).mean(); sd = (g["std"] / np.sqrt(5)).rolling(7, min_periods=1, center=True).mean()
            ax.plot(g.index, sm, color=COL[m], lw=2.0 if m == REF else 1.1, label=SHORT[m], zorder=3 if m == REF else 2); ax.fill_between(g.index, sm - sd, sm + sd, color=COL[m], alpha=0.12, lw=0)
        ax.set_xlabel("Training episode"); ax.set_ylabel(lab); ax.grid(alpha=0.25, lw=0.5); letter(ax, L)
    axs[0].set_xlim(0, 200); h, l = axs[0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.17)); f.tight_layout(w_pad=1.2); save(f, out, "fig3_learning")

def fig_main(df, out):
    f, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True); order = df.groupby("method").pm25_red.mean().sort_values().index.tolist()
    for ax, (k, lab), L in zip(axs, (("pm25_red", "PM$_{2.5}$ reduction (%)"), ("no2_red", "NO$_2$ reduction (%)")), "ab"):
        for i, m in enumerate(order):
            v = df[df.method == m][k].values; ax.barh(i, v.mean(), color=COL[m], alpha=0.85 if m == REF else 0.55, height=0.68, edgecolor="k" if m == REF else "none", lw=0.8)
            ax.errorbar(v.mean(), i, xerr=v.std(ddof=1), color="k", capsize=2, lw=0.8); ax.scatter(v, np.full(len(v), i) + np.linspace(-0.18, 0.18, len(v)), s=5, color="k", zorder=4, lw=0)
            ax.text(v.mean() + v.std(ddof=1) + 0.8, i, f"{v.mean():.1f}", va="center", fontsize=6.8)
        ax.set_xlabel(lab); ax.grid(axis="x", alpha=0.25, lw=0.5); letter(ax, L); ax.set_xlim(0, 47)
    axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels([SHORT[m] for m in order]); f.tight_layout(w_pad=1.0); save(f, out, "fig4_main_results")

def fig_spatial(df_full, out):
    r = df_full[df_full.method == REF]; obs = np.mean(np.stack(r.zone_mean_pm25_obs.values), 0); ctl = np.mean(np.stack(r.zone_mean_pm25_ctrl.values), 0); red = 100 * (1 - ctl / obs)
    lat = np.array([DT.COORDS[s][0] for s in DT.STATIONS]); lon = np.array([DT.COORDS[s][1] for s in DT.STATIONS]); G = DT.graph(3)
    f, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharex=True, sharey=True)
    for ax, vals, t, cm, vmin, vmax, lab, L in ((axs[0], obs, "No control (observed)", "YlOrRd", 0, 85, "Mean PM$_{2.5}$ (µg m$^{-3}$)", "a"), (axs[1], ctl, "AirTwin-MARL", "YlOrRd", 0, 85, "Mean PM$_{2.5}$ (µg m$^{-3}$)", "b"), (axs[2], red, "Reduction", "viridis", 0, 65, "Reduction (%)", "c")):
        for i in range(12):
            for j in range(i + 1, 12):
                if G["A"][i, j]: ax.plot([lon[i], lon[j]], [lat[i], lat[j]], color="#BBBBBB", lw=0.6, zorder=1)
        sc = ax.scatter(lon, lat, c=vals, s=150, cmap=cm, vmin=vmin, vmax=vmax, edgecolor="k", lw=0.6, zorder=3); ax.set_title(t, fontsize=8.5); ax.set_xlabel("Longitude (°E)")
        for i in range(12): ax.annotate(str(i + 1), (lon[i], lat[i]), ha="center", va="center", fontsize=6, zorder=4)
        cb = f.colorbar(sc, ax=ax, fraction=0.05, pad=0.02); cb.set_label(lab, fontsize=7); cb.ax.tick_params(labelsize=6.5); ax.set_aspect(1.0 / np.cos(np.deg2rad(40))); letter(ax, L)
    axs[0].set_ylabel("Latitude (°N)"); f.tight_layout(w_pad=0.6); save(f, out, "fig5_spatial")

def fig_ablation(df, out):
    rows = [("Physics-guided MARL (no federation)", "w/o federation"), ("Physics-guided DRL (central)", "w/o multi-agent (central policy)"), ("Federated DRL (no physics)", "w/o physics terms"),
            ("AirTwin-MARL w/o digital twin", "w/o twin transport in training"), ("AirTwin-MARL (reward-scale control)", "Control: residual → equal conc. weight (AirTwin form)"), ("MAPPO (matched reward scale)", "Control: MAPPO with equal conc. weight")]
    piv = df.pivot(index="seed", columns="method", values="pm25_red"); f, ax = plt.subplots(figsize=(7.2, 2.7))
    for i, (m, lab) in enumerate(rows):
        d = (piv[m] - piv[REF]).values; mean, lo, hi = ci(d); ax.plot([lo, hi], [i, i], color=COL[m], lw=2.2, solid_capstyle="round"); ax.scatter(mean, i, s=36, color=COL[m], edgecolor="k", zorder=4, lw=0.6)
        ax.scatter(d, np.full(len(d), i) + np.linspace(-0.16, 0.16, len(d)), s=6, color="k", alpha=0.7, zorder=3, lw=0); ax.text(1.02, i, f"{mean:+.1f}", transform=ax.get_yaxis_transform(), va="center", fontsize=7)
    ax.axvline(0, color="k", lw=0.8); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows]); ax.invert_yaxis(); ax.set_xlabel("Change in PM$_{2.5}$ reduction relative to AirTwin-MARL (percentage points; mean, 95% CI, individual seeds)")
    ax.grid(axis="x", alpha=0.25, lw=0.5); ax.text(0.99, 1.04, "← worse   |   better →", transform=ax.transAxes, ha="right", fontsize=7, color="#555"); f.tight_layout(); save(f, out, "fig6_ablation")

def fig_wind(df, out):
    order = df.groupby("method").pm25_red.mean().sort_values().index.tolist(); f, ax = plt.subplots(figsize=(7.2, 3.5))
    for i, m in enumerate(order):
        a, b = df[df.method == m].pm25_red.mean(), df[df.method == m].windrev_pm25_red.mean(); ax.plot([a, b], [i, i], color="#999", lw=1.2, zorder=1)
        ax.scatter(a, i, s=34, color=COL[m], edgecolor="k", lw=0.6, zorder=3, label="Observed wind" if i == 0 else None); ax.scatter(b, i, s=34, facecolor="white", edgecolor=COL[m], lw=1.4, zorder=3, label="Reversed wind" if i == 0 else None)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([SHORT[m] for m in order]); ax.set_xlabel("PM$_{2.5}$ reduction (%)"); ax.grid(axis="x", alpha=0.25, lw=0.5); ax.legend(loc="lower right", frameon=False); f.tight_layout(); save(f, out, "fig7_wind_reversal")

def fig_zones(df, out):
    order = df.groupby("method").pm25_red.mean().sort_values(ascending=False).index.tolist(); zc = [f"zone_{i}" for i in range(12)]; Z = np.array([df[df.method == m][zc].mean().values for m in order])
    f, ax = plt.subplots(figsize=(7.2, 3.6)); im = ax.imshow(Z, aspect="auto", cmap="viridis", vmin=0, vmax=65)
    for i in range(Z.shape[0]):
        for j in range(12): ax.text(j, i, f"{Z[i, j]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if Z[i, j] < 38 else "black")
    ax.set_yticks(range(len(order))); ax.set_yticklabels([SHORT[m] for m in order]); ax.set_xticks(range(12)); ax.set_xticklabels([f"{i+1}\n{s[:4]}." for i, s in enumerate(DT.STATIONS)], fontsize=6.5)
    ax.set_xlabel("Zone (station)"); cb = f.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("PM$_{2.5}$ reduction (%)", fontsize=7); ax.spines[:].set_visible(False); f.tight_layout(); save(f, out, "fig8_zone_heterogeneity")

def fig_privacy(priv, out):
    f, ax = plt.subplots(figsize=(7.2, 2.7)); lab = ["Plain /\nclipped", "Clip +\nnoise z=0.05\n(ε≈4,429)", "z=0.5\n(ε≈83)", "z=1\n(ε≈31.5)", "z=2\n(ε≈13)", "z=4\n(ε≈6)", "Sum of 12\nupdates", "Sum of 12\n+ noise z=1"]
    med = np.maximum(priv.nMSE_median.values.copy(), 1e-6); ax.bar(range(len(med)), med, bottom=1e-7, color=["#D55E00"] + ["#0072B2"] * 5 + ["#E69F00", "#0072B2"], alpha=0.85)
    ax.axhline(1.0, color="k", ls="--", lw=0.8); ax.text(-0.45, 0.5, "nMSE = 1: no better than guessing the mean observation", fontsize=6.8, ha="left", va="top"); ax.set_yscale("log"); ax.set_ylim(1e-7, 6)
    ax.set_xticks(range(len(med))); ax.set_xticklabels(lab, fontsize=6.5); ax.set_ylabel("Reconstruction error nMSE\n(median of 100 trials; higher = safer)"); ax.grid(axis="y", alpha=0.25, lw=0.5)
    ax.text(0, 3e-6, "≈10$^{-33}$:\nexact recovery", ha="center", fontsize=6.5, color="#D55E00"); f.tight_layout(); save(f, out, "fig9_privacy_attack")


def fig_pareto(out):
    df = pd.read_csv("report/pareto_points.csv"); L0 = pd.read_csv("report/pareto_nocontrol.csv").L_conc0.mean(); g = df.groupby("config")[["L_conc", "L_cost"]].agg(["mean", "std"])
    f, ax = plt.subplots(figsize=(7.2, 4.1)); xs = np.linspace(-0.02, 0.45, 50)
    for k_, c0 in enumerate((0.62, 0.68, 0.74, 0.80, 0.86)):
        ax.plot(xs, c0 - 0.5 * xs, color="#BBBBBB", lw=0.7, ls="--", zorder=1, label="Lines of equal common loss $L_{conc}+0.5\\,L_{cost}$" if k_ == 0 else None)
        xl = 0.43 if c0 - 0.5 * 0.43 >= 0.545 else 2 * (c0 - 0.555); xl = min(max(xl, 0.0), 0.43); ax.text(xl, c0 - 0.5 * xl + 0.006, f"{c0:.2f}", fontsize=6.3, color="#777", ha="center", va="bottom", rotation=-14, bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.8), zorder=2)
    sweep = [("MAPPO (w_c=1)", "1"), ("MAPPO (w_c=5)", "5"), ("MAPPO (w_c=20)", "20"), ("MAPPO (w_c=80)", "80"), ("MAPPO (w_c=195, matched)", "195")]
    px = [g.loc[k, ("L_cost", "mean")] for k, _ in sweep]; py = [g.loc[k, ("L_conc", "mean")] for k, _ in sweep]
    ax.plot(px, py, color=COL["MAPPO"], lw=1.6, zorder=2, label="MAPPO without physics, concentration weight $w_c$ varied")
    ax.scatter(px, py, s=34, color=COL["MAPPO"], edgecolor="k", lw=0.6, zorder=3)
    for (k, lab), x, y in zip(sweep, px, py): ax.annotate(f"$w_c$={lab}", (x, y), textcoords="offset points", xytext=(6, -9 if lab in ("1", "20", "195") else 5), fontsize=6.5, color="#0B5D45")
    others = [("AirTwin-MARL", "AirTwin-MARL (physics residual + federation)", COL["AirTwin-MARL"], "D", 70), ("AirTwin w/o federation", "AirTwin-MARL w/o federation", COL["Physics-guided MARL (no federation)"], "s", 44),
              ("AirTwin control (w_c=195)", "Control: AirTwin with equal concentration weight", COL["AirTwin-MARL (reward-scale control)"], "^", 48), ("Centralized PPO", "Centralized PPO", COL["Centralized DRL (PPO)"], "o", 44), ("Forecast + rule", "Forecast + rule (no learning)", "#000000", "X", 54)]
    for k, lab, c, mk, sz in others:
        x, y = g.loc[k, ("L_cost", "mean")], g.loc[k, ("L_conc", "mean")];         ax.scatter(x, y, s=sz, color=c, marker=mk, edgecolor="k", lw=0.7, zorder=5, label=lab)
    ax.scatter(0, L0, s=50, color="white", edgecolor="k", lw=1.2, zorder=5, label="No control"); ax.set_xlabel("Control effort $L_{cost}$ (mean per zone-hour)"); ax.set_ylabel("Normalized concentration $L_{conc}$ (lower = cleaner)")
    ax.set_xlim(-0.02, 0.47); ax.set_ylim(0.53, 0.90); ax.grid(alpha=0.2, lw=0.5); ax.legend(loc="upper right", fontsize=6.5, frameon=True, framealpha=0.9, edgecolor="#DDD")
    ax.annotate("better", xy=(0.03, 0.555), xytext=(0.17, 0.62), arrowprops=dict(arrowstyle="->", color="#555", lw=0.8), fontsize=7.5, color="#555"); f.tight_layout(); save(f, out, "fig7_pareto")

def fig_tmi(out):
    x = np.linspace(0, 2, 401); f, ax = plt.subplots(figsize=(3.4, 2.5)); ax.plot(x, np.clip(1 - x, 0, 1), lw=2, color="#0072B2")
    ax.axvline(1, ls=":", color="#888", lw=0.8); ax.set_xlabel("Redistribution / improvement ratio  R/G"); ax.set_ylabel("TMI"); ax.set_ylim(-0.03, 1.05); ax.grid(alpha=0.25, lw=0.5)
    ax.annotate("pure redistribution\n(net removal = 0)", xy=(1, 0), xytext=(1.08, 0.38), arrowprops=dict(arrowstyle="->", lw=0.7), fontsize=7); ax.annotate("genuine removal", xy=(0, 1), xytext=(0.25, 0.9), arrowprops=dict(arrowstyle="->", lw=0.7), fontsize=7)
    f.tight_layout(); save(f, out, "fig2_tmi_behaviour")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results_np"); ap.add_argument("--report", default="report"); ap.add_argument("--out", default="figures_final"); a = ap.parse_args()
    full, _ = AN.load(a.results); df = full.drop(columns=["zone_mean_pm25_ctrl", "zone_mean_pm25_obs"]); cur = pd.read_csv(f"{a.report}/curves.csv"); priv = pd.read_csv(f"{a.report}/table_privacy.csv")
    fig_learning(cur, a.out); fig_main(df, a.out); fig_spatial(full, a.out); fig_ablation(df, a.out); fig_wind(df, a.out); fig_zones(df, a.out); fig_privacy(priv, a.out); fig_tmi(a.out); fig_pareto(a.out); print("figures written to", a.out)
