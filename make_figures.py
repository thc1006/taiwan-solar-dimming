"""產生圖表（英文標籤避免缺字型；README 為中文）。

三張圖講的是一條完整的偵訊過程：
  fig1  看起來像發現的東西
  fig2  控制愈嚴格，效果如何一路垮掉
  fig3  為什麼會垮 —— 季節同步，以及月內配對根本是擲硬幣
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import detrend_eff


def make_figures(d, r: dict, outdir="figures") -> list:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    dd = d.copy()
    dd["eff_dt"] = detrend_eff(dd)
    low = dd[dd.cloud < dd.cloud.quantile(0.33)]

    # ── Fig 1: the seductive result ─────────────────────────────────────────
    L = r["low_cloud"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(low.aod, low.eff_dt, s=22, alpha=.65, color="tab:orange", edgecolors="none")
    m, b = np.polyfit(low.aod, low.eff_dt, 1)
    xs = np.linspace(low.aod.min(), low.aod.max(), 50)
    ax.plot(xs, m * xs + b, color="black", lw=2, label=f"r = {L['corr_eff_aod']:+.2f}, p = {L['p']:.3f}")
    ax.axhline(0, color="gray", lw=.8, ls="--")
    ax.set_xlabel("Aerosol optical depth (AOD 550nm, MERRA-2)")
    ax.set_ylabel("Solar efficiency, capacity-detrended\n(measured output / clear-sky potential)")
    ax.set_title("STEP 1 — what looks like a finding\n"
                 "clear-sky days only, yet more aerosol still tracks less solar power")
    ax.legend(fontsize=9)
    fig.tight_layout(); p = out / "fig1_the_seductive_result.png"
    fig.savefig(p, dpi=140); plt.close(fig); paths.append(p)

    # ── Fig 2: the collapse under progressively stricter controls ───────────
    keys = ["M0_naive", "M1_capacity_season", "M2_plus_cloud"]
    betas = [r["stepwise"][k]["beta"]["aod"] for k in keys]
    ps = [r["stepwise"][k]["p"]["aod"] for k in keys]
    betas.append(r["strict"]["aod_beta"]); ps.append(r["strict"]["aod_p"])
    labels = ["AOD only\n(naive)", "+ linear capacity\n+ clear-sky", "+ cloud cover",
              "+ MONTH fixed effects\n+ quadratic capacity"]
    colors = ["tab:gray", "tab:blue", "tab:green",
              "tab:red" if r["strict"]["aod_p"] > .05 else "tab:green"]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(labels, betas, color=colors)
    for i, (v, pv) in enumerate(zip(betas, ps)):
        ax.annotate(f"{v:+.0f}\np={pv:.3f}" + ("\nn.s." if pv > .05 else ""),
                    (i, v), ha="center", va="top", fontsize=9)
    ax.axhline(0, color="black", lw=.8)
    ax.set_ylabel("Standardized AOD coefficient on measured solar output")
    ax.set_title("STEP 2 — the effect collapses once SEASON is properly controlled\n"
                 "the apparent aerosol signal does not survive month fixed effects")
    fig.tight_layout(); p = out / "fig2_collapse_under_controls.png"
    fig.savefig(p, dpi=140); plt.close(fig); paths.append(p)

    # ── Fig 3: why — seasonal lock-step, and the within-month coin flip ─────
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    mc = dd.groupby("month")[["aod", "eff"]].mean()
    ax[0].bar(mc.index, mc.aod, color="tab:brown", alpha=.6, label="AOD")
    ax[0].set_xlabel("Month"); ax[0].set_ylabel("AOD 550nm", color="tab:brown")
    ax[0].set_xticks(range(1, 13))
    a2 = ax[0].twinx()
    a2.plot(mc.index, mc.eff, "o-", color="tab:orange")
    a2.set_ylabel("Solar efficiency", color="tab:orange")
    ax[0].set_title("WHY it collapses: aerosol and PV efficiency\nmove in seasonal lock-step (winter high AOD, low output)")

    W = r["within_month"]
    diffs = [m_["diff"] for m_ in W["months"]]
    names = [m_["ym"] for m_ in W["months"]]
    ax[1].bar(range(len(diffs)), diffs, color=["tab:red" if x > 0 else "tab:blue" for x in diffs])
    ax[1].axhline(0, color="black", lw=1)
    ax[1].axhline(W["mean_diff"], color="tab:gray", ls="--", lw=1.5,
                  label=f"mean {W['mean_diff']:+.1f} (p={W['p']:.2f}, n.s.)")
    ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels(names, rotation=60, fontsize=7)
    ax[1].set_ylabel("efficiency: high-AOD minus low-AOD days")
    ax[1].set_title(f"WITHIN each month it is a coin flip\n"
                    f"only {W['n_negative']}/{W['n_months']} months negative")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); p = out / "fig3_why_it_collapses.png"
    fig.savefig(p, dpi=140); plt.close(fig); paths.append(p)
    return paths
