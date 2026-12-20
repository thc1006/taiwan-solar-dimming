"""以 AERONET 地面實測 AOD 重測台灣光電氣膠變暗效應（免金鑰、可重現）。

主分析使用 NASA MERRA-2 再分析 AOD（空間解析度約 0.5°×0.625°）。
本腳本改用 NASA AERONET Version 3 Level 1.5 地面太陽光度計日平均觀測
（中南部四站：高雄、鳳山、斗六、西屯），並在「相同有觀測日」樣本上與
MERRA-2 並排對照，避免晴天選擇偏誤混淆比較結果。

    python -X utf8 retest_aeronet.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analyze import _ols, _z, load_merged, strict_regression, within_month_test
from fetch import END, START, _get, fetch_all

AERONET_API = "https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3"
# 台灣中南部 2025–2026 活躍之 AERONET 測站（對應光電密集區）
AERONET_SITES = ("Kaohsiung", "Fengshan", "Douliu", "Xitun")


def _ymd(s: str) -> tuple[int, int, int]:
    return int(s[:4]), int(s[4:6]), int(s[6:8])


def fetch_aeronet(cache_dir: str | Path = "data",
                  start: str = START, end: str = END) -> dict[str, Path]:
    """逐站抓 AERONET v3 Level 1.5 日平均 AOD 並快取（免金鑰）。"""
    cd = Path(cache_dir)
    cd.mkdir(parents=True, exist_ok=True)
    y1, m1, d1 = _ymd(start)
    y2, m2, d2 = _ymd(end)
    out: dict[str, Path] = {}
    for site in AERONET_SITES:
        f = cd / f"aeronet_{site}.csv"
        if not f.exists():
            url = (f"{AERONET_API}?site={site}"
                   f"&year={y1}&month={m1}&day={d1}"
                   f"&year2={y2}&month2={m2}&day2={d2}"
                   "&AOD15=1&AVG=20&if_no_html=1")
            last = None
            for attempt in range(1, 4):
                try:
                    raw = _get(url, timeout=60)
                    text = raw.decode("utf-8", "ignore")
                    if "Date(dd:mm:yyyy)" not in text:
                        raise ValueError("回傳內容不含 AERONET 資料表頭")
                    f.write_bytes(raw)
                    break
                except Exception as exc:  # noqa: BLE001 — 外部 API 不穩，重試
                    last = f"{type(exc).__name__}: {exc}"
                    if attempt < 3:
                        time.sleep(3 * attempt)
            else:
                raise RuntimeError(f"AERONET 抓取 {site} 失敗：{last}")
        out[site] = f
    return out


def load_aeronet(paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """讀取各站 AERONET CSV，以 Ångström 指數換算 550nm AOD，回傳 (跨站日均, 各站寬表)。"""
    per_site: dict[str, pd.Series] = {}
    for site, f in paths.items():
        df = pd.read_csv(f, skiprows=5)
        df["date"] = pd.to_datetime(df["Date(dd:mm:yyyy)"], format="%d:%m:%Y", errors="coerce")
        aod500 = pd.to_numeric(df["AOD_500nm"], errors="coerce")
        aod500 = aod500.where(aod500 > -900)
        alpha = pd.to_numeric(df["440-870_Angstrom_Exponent"], errors="coerce")
        alpha = alpha.where(alpha > -900)
        # 以 Ångström 冪律由 500nm 內插至 550nm（對齊 MERRA-2 AOD_55）
        aod550 = aod500 * ((550.0 / 500.0) ** (-alpha))
        aod550 = aod550.fillna(aod500)
        s = pd.Series(aod550.values, index=df["date"]).dropna()
        per_site[site] = s.groupby(level=0).mean()

    wide = pd.DataFrame(per_site).sort_index()
    daily = pd.DataFrame({
        "date": wide.index,
        "aod_aero": wide.mean(axis=1).values,
        "n_sites": wide.notna().sum(axis=1).values,
    }).dropna(subset=["aod_aero"]).reset_index(drop=True)
    return daily, wide


def _hac_se(X: np.ndarray, resid: np.ndarray, lags: int = 3) -> np.ndarray:
    """Newey-West HAC 標準誤，處理日資料時間序列自相關與異質變異。"""
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * resid[:, None]).T @ (X * resid[:, None])
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        Gamma = (X[lag:] * resid[lag:, None]).T @ (X[:-lag] * resid[:-lag, None])
        S += w * (Gamma + Gamma.T)
    cov = (n / (n - k)) * (XtX_inv @ S @ XtX_inv)
    return np.sqrt(np.diag(cov))


def ym_fe_eff_regression(d: pd.DataFrame, aod_col: str = "aod",
                         lags: int = 3, n_perm: int = 1000, seed: int = 42) -> dict:
    """【補強嚴格檢驗】效率（發電/晴空）＋ year-month 固定效果 ＋ HAC SE ＋ MDE。

    相比原 strict_regression 的補強：
      1. 以 year-month FE 取代 calendar month FE + t²，同時吸收季節與非線性容量爬坡。
      2. 以 Newey-West HAC 標準誤處理日資料自相關，並報告相對於平均效率的 MDE（%）。
      3. 附同月內隨機重排安慰劑（CONFOUND-AUDIT 第 8 條）。
    """
    dd = d.copy().reset_index(drop=True)
    dd["ym"] = dd["date"].dt.to_period("M").astype(str)
    yms = sorted(dd["ym"].unique())
    X_cols = [np.ones(len(dd)), _z(dd[aod_col]), _z(dd["cloud"])]
    X_cols += [(dd["ym"] == ym).astype(float).values for ym in yms[1:]]
    X = np.column_stack(X_cols)
    y = dd["eff"].values

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    se_hac = _hac_se(X, resid, lags=lags)
    p_hac = 2 * stats.t.sf(np.abs(beta / se_hac), n - k)

    # 月內隨機重排安慰劑（僅在同一個 year-month 內打亂 AOD）
    rng = np.random.default_rng(seed)
    aod_z = _z(dd[aod_col])
    groups = [np.where(dd["ym"].values == ym)[0] for ym in yms]
    perm_betas = np.empty(n_perm)
    X_perm = X.copy()
    for i in range(n_perm):
        shuffled = aod_z.copy()
        for idx in groups:
            shuffled[idx] = rng.permutation(shuffled[idx])
        X_perm[:, 1] = shuffled
        b_p, *_ = np.linalg.lstsq(X_perm, y, rcond=None)
        perm_betas[i] = b_p[1]
    perm_p = float((np.abs(perm_betas) >= abs(beta[1])).mean())

    # 換算成相對於平均效率的百分比（每 +1 SD 處理項之 % 變化）與 MDE（≈ 2.8 × HAC SE）
    mean_eff = float(y.mean())
    pct = (beta[1] / mean_eff) * 100.0
    mde_pct = (2.8 * se_hac[1] / mean_eff) * 100.0
    ci_lo = ((beta[1] - 1.96 * se_hac[1]) / mean_eff) * 100.0
    ci_hi = ((beta[1] + 1.96 * se_hac[1]) / mean_eff) * 100.0

    return {
        "n": n,
        "n_ym": len(yms),
        "aod_beta": round(float(beta[1]), 2),
        "aod_pct": round(float(pct), 2),
        "ci95_pct": (round(float(ci_lo), 2), round(float(ci_hi), 2)),
        "mde_pct": round(float(mde_pct), 2),
        "p_hac": float(p_hac[1]),
        "p_perm": perm_p,
        "cloud_pct": round(float((beta[2] / mean_eff) * 100.0), 2),
        "cloud_p_hac": float(p_hac[2]),
        "survives": bool(beta[1] < 0 and p_hac[1] < 0.05),
    }


def mechanism_checks(d: pd.DataFrame, aod_col: str = "aod", lags: int = 3) -> dict:
    """【機制方向檢驗（CONFOUND-AUDIT 第 7 條）】AOD × 低雲交互作用 ＋ 極端高 AOD（> P90）。"""
    dd = d.copy().reset_index(drop=True)
    dd["ym"] = dd["date"].dt.to_period("M").astype(str)
    yms = sorted(dd["ym"].unique())
    fe = [(dd["ym"] == ym).astype(float).values for ym in yms[1:]]
    y = dd["eff"].values
    mean_eff = float(y.mean())

    # 1) AOD × 低雲（cloud < P33）交互作用：物理上晴天變暗應更強（交互項應為負）
    aod_z = _z(dd[aod_col])
    cloud_z = _z(dd["cloud"])
    low_c = (dd["cloud"] < dd["cloud"].quantile(0.33)).astype(float).values
    X1 = np.column_stack([np.ones(len(dd)), aod_z, cloud_z, low_c, aod_z * low_c] + fe)
    b1, *_ = np.linalg.lstsq(X1, y, rcond=None)
    se1 = _hac_se(X1, y - X1 @ b1, lags=lags)
    p1 = 2 * stats.t.sf(np.abs(b1 / se1), len(dd) - X1.shape[1])

    # 2) 極端高 AOD 尾部（> P90）：避開中位數切分稀釋
    hi_aod = (dd[aod_col] >= dd[aod_col].quantile(0.90)).astype(float).values
    X2 = np.column_stack([np.ones(len(dd)), hi_aod, cloud_z] + fe)
    b2, *_ = np.linalg.lstsq(X2, y, rcond=None)
    se2 = _hac_se(X2, y - X2 @ b2, lags=lags)
    p2 = 2 * stats.t.sf(np.abs(b2 / se2), len(dd) - X2.shape[1])

    return {
        "inter_pct": round(float((b1[4] / mean_eff) * 100.0), 2),
        "inter_p": float(p1[4]),
        "p90_pct": round(float((b2[1] / mean_eff) * 100.0), 2),
        "p90_p": float(p2[1]),
    }


def _run_suite(d: pd.DataFrame, aod_col: str) -> dict:
    dd = d.copy()
    dd["aod"] = dd[aod_col]
    return {
        "naive": _ols(dd.solar, ["aod"], dd),
        "plus_cloud": _ols(dd.solar, ["aod", "t", "clrsky", "cloud"], dd),
        "within_month": within_month_test(dd),
        "strict": strict_regression(dd),
        "ym_eff": ym_fe_eff_regression(dd, "aod"),
        "mech": mechanism_checks(dd, "aod"),
        "sens": {q: within_month_test(dd, cloud_q=q) for q in (0.25, 0.33, 0.50, 1.00)},
    }


def main() -> int:
    print("抓取 NASA POWER、台電開放資料與 AERONET 地面實測（免金鑰）…")
    base = load_merged(fetch_all())
    aero_daily, aero_wide = load_aeronet(fetch_aeronet())
    m = base.merge(aero_daily, on="date", how="left")
    obs = m.dropna(subset=["aod_aero"]).reset_index(drop=True)
    miss = m[m["aod_aero"].isna()]

    print(f"\n資料覆蓋：主資料 {len(base)} 天，AERONET 有觀測 {len(obs)} 天（{len(obs)/len(base):.0%}）")
    print(f"  晴天選擇檢核：AERONET 有觀測日平均雲量 {obs.cloud.mean():.1f}%"
          f"  vs  無觀測日 {miss.cloud.mean():.1f}%")

    # MERRA-2 vs AERONET 相關性（整體與月內去均值）
    r_all = obs["aod"].corr(obs["aod_aero"])
    ym = obs["date"].dt.to_period("M")
    r_within = (obs["aod"] - obs.groupby(ym)["aod"].transform("mean")).corr(
        obs["aod_aero"] - obs.groupby(ym)["aod_aero"].transform("mean")
    )
    print(f"  MERRA-2 vs AERONET 550nm AOD：整體 r = {r_all:+.2f}，月內 r = {r_within:+.2f}")
    print(f"  空間變異（AERONET 站間相關）：高雄 vs 斗六 r = {aero_wide['Kaohsiung'].corr(aero_wide['Douliu']):+.2f}"
          f"，高雄 vs 西屯 r = {aero_wide['Kaohsiung'].corr(aero_wide['Xitun']):+.2f}")

    res_merra = _run_suite(obs, "aod")
    res_aero = _run_suite(obs, "aod_aero")

    print(f"\n同一樣本並排對照（n = {len(obs)} 天，避免晴天選擇偏誤干擾）：")
    print("-" * 74)
    print(f"{'檢驗項目':<26} {'MERRA-2（再分析）':<24} {'AERONET（地面實測）'}")
    print("-" * 74)
    for key, label in [("naive", "天真 OLS（只有 AOD）"),
                       ("plus_cloud", "＋容量＋晴空＋雲量")]:
        rm, ra = res_merra[key], res_aero[key]
        print(f"{label:<24}"
              f" β={rm['beta']['aod']:+6.1f} (p={rm['p']['aod']:.4f})   "
              f" β={ra['beta']['aod']:+6.1f} (p={ra['p']['aod']:.4f})")

    wm_m, wm_a = res_merra["within_month"], res_aero["within_month"]
    print(f"{'月內配對（晴天日）':<24}"
          f" Δ={wm_m['mean_diff']:+6.2f} (p={wm_m['p']:.3f}, {wm_m['n_negative']}/{wm_m['n_months']}負)"
          f"  Δ={wm_a['mean_diff']:+6.2f} (p={wm_a['p']:.3f}, {wm_a['n_negative']}/{wm_a['n_months']}負)")

    sm, sa = res_merra["strict"], res_aero["strict"]
    print(f"{'月 FE ＋ 二次容量（原）':<23}"
          f" β={sm['aod_beta']:+6.1f} (p={sm['aod_p']:.4f})   "
          f" β={sa['aod_beta']:+6.1f} (p={sa['aod_p']:.4f})")

    ym_m, ym_a = res_merra["ym_eff"], res_aero["ym_eff"]
    print(f"{'eff ＋ ym FE（HAC）':<24}"
          f" {ym_m['aod_pct']:+5.2f}% (p={ym_m['p_hac']:.3f})    "
          f" {ym_a['aod_pct']:+5.2f}% (p={ym_a['p_hac']:.3f})")
    print(f"{'  └ 95% CI / MDE':<24}"
          f" [{ym_m['ci95_pct'][0]:+.1f}, {ym_m['ci95_pct'][1]:+.1f}]% / ±{ym_m['mde_pct']:.1f}%"
          f"  [{ym_a['ci95_pct'][0]:+.1f}, {ym_a['ci95_pct'][1]:+.1f}]% / ±{ym_a['mde_pct']:.1f}%")
    print(f"{'  └ 月內重排安慰劑 p':<24}"
          f" p_perm = {ym_m['p_perm']:.3f}           "
          f" p_perm = {ym_a['p_perm']:.3f}")
    print(f"{'  └ 對照：雲量效應（HAC）':<23}"
          f" {ym_m['cloud_pct']:+5.2f}% (p={ym_m['cloud_p_hac']:.4f})   "
          f" {ym_a['cloud_pct']:+5.2f}% (p={ym_a['cloud_p_hac']:.4f})")

    mm, ma = res_merra["mech"], res_aero["mech"]
    print(f"{'機制：AOD×低雲交互項':<24}"
          f" {mm['inter_pct']:+5.2f}% (p={mm['inter_p']:.3f})    "
          f" {ma['inter_pct']:+5.2f}% (p={ma['inter_p']:.3f})")
    print(f"{'機制：極端高AOD (>P90)':<24}"
          f" {mm['p90_pct']:+5.2f}% (p={mm['p90_p']:.3f})    "
          f" {ma['p90_pct']:+5.2f}% (p={ma['p90_p']:.3f})")
    print("-" * 74)

    print("\n門檻敏感度矩陣（月內配對，不同雲量分位切點 cloud_q）：")
    for q in (0.25, 0.33, 0.50, 1.00):
        sm_q, sa_q = res_merra["sens"][q], res_aero["sens"][q]
        print(f"  cloud_q={q:<4.2f}  "
              f"MERRA-2: Δ={sm_q['mean_diff']:+6.2f} (p={sm_q['p']:.3f}, {sm_q['n_negative']}/{sm_q['n_months']}負)   "
              f"AERONET: Δ={sa_q['mean_diff']:+6.2f} (p={sa_q['p']:.3f}, {sa_q['n_negative']}/{sa_q['n_months']}負)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
