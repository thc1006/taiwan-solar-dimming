"""台電十分鐘級固定電場（d006010）× AERONET 地面實測 AOD 重測（免金鑰、可重現）。

針對 NOTES.md 中固定電場重測留下的「MERRA-2 空間解析度過粗，相距 110 km 的
南鹽光與彰濱光拿到相同 AOD」瓶頸，本腳本改用就近的 AERONET 地面太陽光度計
分站配對：
  - 台南鹽田（南鹽光，150 MW） ← 高雄（Kaohsiung）、鳳山（Fengshan）
  - 彰濱（彰濱光，100 MW）     ← 台中西屯（Xitun）、雲林斗六（Douliu）

自動讀取 d006010/001.json 當前滾動窗口（官方每月更新三個月前資料），抽取日發電量後
快取於 data/，並在相同有觀測日樣本上與 MERRA-2 並排對照。

    python -X utf8 retest_farms_aeronet.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analyze import _z
from fetch import NASA_API, NASA_PARAMS, _get
from retest_aeronet import AERONET_API, _hac_se, _ymd, load_aeronet

D006010_URL = "https://service.taipower.com.tw/data/opendata/apply/file/d006010/001.json"

FARMS = {
    "nanyan": {
        "unit": "台南鹽田",
        "label": "南鹽光",
        "capacity_mw": 150.0,
        "lon": 120.08,
        "lat": 23.13,
        "aeronet_sites": ("Kaohsiung", "Fengshan"),
    },
    "changbin": {
        "unit": "彰濱",
        "label": "彰濱光",
        "capacity_mw": 100.0,
        "lon": 120.39,
        "lat": 24.08,
        "aeronet_sites": ("Xitun", "Douliu"),
    },
}


def fetch_farms_daily(cache_dir: str | Path = "data") -> tuple[pd.DataFrame, str, str]:
    """抓台電 d006010 十分鐘資料，彙總兩座固定電場日發電量並快取。"""
    cd = Path(cache_dir)
    cd.mkdir(parents=True, exist_ok=True)
    raw_path = cd / "d006010.json"
    if not raw_path.exists():
        print("  下載台電 d006010/001.json（約 196 MB，僅首次）…")
        raw_path.write_bytes(_get(D006010_URL, timeout=240))

    # 先檢查是否已有對應日期範圍的精簡日快取，避免重跑時反覆解析 196 MB JSON
    existing = sorted(cd.glob("farms_daily_*.csv"))
    if existing:
        df = pd.read_csv(existing[-1], parse_dates=["date"])
        start = df["date"].min().strftime("%Y%m%d")
        end = df["date"].max().strftime("%Y%m%d")
        return df, start, end

    obj = json.loads(raw_path.read_text(encoding="utf-8-sig"))
    rec = obj["records"]
    unit_to_key = {cfg["unit"]: k for k, cfg in FARMS.items()}
    rows = []
    for r in rec["NET_P"]:
        if r.get("FUEL_TYPE") != "太陽能":
            continue
        fkey = unit_to_key.get(r.get("UNIT_NAME"))
        if not fkey:
            continue
        try:
            mw = float(r["NET_P"])
        except (TypeError, ValueError):
            continue
        rows.append((fkey, str(r["DATETIME"])[:10], mw))

    raw_df = pd.DataFrame(rows, columns=["farm", "date", "mw"])
    raw_df["date"] = pd.to_datetime(raw_df["date"])
    # 僅保留完整觀測日（每日 144 筆 10 分鐘資料，容許少許缺筆 >= 130）
    daily = (raw_df.groupby(["farm", "date"])
             .agg(n_obs=("mw", "count"), mean_mw=("mw", "mean"), peak_mw=("mw", "max"))
             .reset_index())
    daily = daily[daily["n_obs"] >= 130].copy()
    daily["cap_mw"] = daily["farm"].map({k: v["capacity_mw"] for k, v in FARMS.items()})
    daily["cf"] = daily["mean_mw"] / daily["cap_mw"]   # 日容量因數（已正規化裝置容量）
    daily["mwh"] = daily["mean_mw"] * 24.0

    start = daily["date"].min().strftime("%Y%m%d")
    end = daily["date"].max().strftime("%Y%m%d")
    daily.to_csv(cd / f"farms_daily_{start}_{end}.csv", index=False)
    return daily, start, end


def fetch_farm_nasa(cache_dir: str | Path, start: str, end: str) -> pd.DataFrame:
    """逐場抓 NASA POWER 日資料並快取。"""
    cd = Path(cache_dir)
    frames = []
    for fkey, cfg in FARMS.items():
        f = cd / f"nasa_farm_{fkey}_{start}_{end}.json"
        if not f.exists():
            url = (f"{NASA_API}?parameters={NASA_PARAMS}&community=RE"
                   f"&longitude={cfg['lon']}&latitude={cfg['lat']}"
                   f"&start={start}&end={end}&format=JSON")
            for attempt in range(1, 4):
                try:
                    raw = _get(url, timeout=120)
                    json.loads(raw)["properties"]["parameter"]
                    f.write_bytes(raw)
                    break
                except Exception:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    time.sleep(3 * attempt)
        p = json.loads(f.read_text())["properties"]["parameter"]
        df = pd.DataFrame({k: pd.Series(v) for k, v in p.items()})
        df = df.where(df > -900).rename(columns={
            "ALLSKY_SFC_SW_DWN": "allsky",
            "CLRSKY_SFC_SW_DWN": "clrsky",
            "CLOUD_AMT": "cloud",
            "AOD_55": "aod_merra",
        }).rename_axis("d").reset_index()
        df["date"] = pd.to_datetime(df["d"], format="%Y%m%d")
        df["farm"] = fkey
        frames.append(df[["farm", "date", "allsky", "clrsky", "cloud", "aod_merra"]])
    return pd.concat(frames, ignore_index=True)


def fetch_farm_aeronet(cache_dir: str | Path, start: str, end: str) -> pd.DataFrame:
    """抓各場就近 AERONET 測站日平均 AOD（550nm），分別對應兩座電場。"""
    cd = Path(cache_dir)
    y1, m1, d1 = _ymd(start)
    y2, m2, d2 = _ymd(end)
    all_sites = sorted({s for cfg in FARMS.values() for s in cfg["aeronet_sites"]})
    paths: dict[str, Path] = {}
    for site in all_sites:
        f = cd / f"aeronet_{site}_{start}_{end}.csv"
        if not f.exists():
            url = (f"{AERONET_API}?site={site}"
                   f"&year={y1}&month={m1}&day={d1}"
                   f"&year2={y2}&month2={m2}&day2={d2}"
                   "&AOD15=1&AVG=20&if_no_html=1")
            for attempt in range(1, 4):
                try:
                    raw = _get(url, timeout=60)
                    if "Date(dd:mm:yyyy)" not in raw.decode("utf-8", "ignore"):
                        raise ValueError(f"AERONET {site} 無有效資料")
                    f.write_bytes(raw)
                    break
                except Exception:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    time.sleep(3 * attempt)
        paths[site] = f

    _, wide = load_aeronet(paths)
    frames = []
    for fkey, cfg in FARMS.items():
        cols = [s for s in cfg["aeronet_sites"] if s in wide.columns]
        s = wide[cols].mean(axis=1).dropna()
        frames.append(pd.DataFrame({"farm": fkey, "date": s.index, "aod_aero": s.values}))
    return pd.concat(frames, ignore_index=True)


def _panel_ols(d: pd.DataFrame, aod_col: str, add_cloud: bool, add_fm_fe: bool,
               lags: int = 2, n_perm: int = 1000, seed: int = 42) -> dict:
    """面板 OLS（結果變數＝實現容量因數 / 晴空日射量），回傳標準化效應、% MDE 與重排 p。"""
    dd = d.sort_values(["farm", "date"]).reset_index(drop=True)
    dd["fm"] = dd["farm"] + "_" + dd["date"].dt.to_period("M").astype(str)
    cols = [np.ones(len(dd)), _z(dd[aod_col])]
    if add_cloud:
        cols.append(_z(dd["cloud"]))
    if add_fm_fe:
        fms = sorted(dd["fm"].unique())
        cols += [(dd["fm"] == fm).astype(float).values for fm in fms[1:]]
    else:
        cols.append((dd["farm"] == "changbin").astype(float).values)
    X = np.column_stack(cols)
    y = dd["eff"].values

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    se = _hac_se(X, resid, lags=lags)
    p_hac = 2 * stats.t.sf(np.abs(beta / se), n - k)

    mean_eff = float(y.mean())
    pct = (beta[1] / mean_eff) * 100.0
    mde_pct = (2.8 * se[1] / mean_eff) * 100.0
    ci = (((beta[1] - 1.96 * se[1]) / mean_eff) * 100.0,
          ((beta[1] + 1.96 * se[1]) / mean_eff) * 100.0)

    p_perm = None
    if add_fm_fe:
        rng = np.random.default_rng(seed)
        aod_z = _z(dd[aod_col])
        groups = [np.where(dd["fm"].values == fm)[0] for fm in sorted(dd["fm"].unique())]
        X_p = X.copy()
        perm_b = np.empty(n_perm)
        for i in range(n_perm):
            sh = aod_z.copy()
            for idx in groups:
                sh[idx] = rng.permutation(sh[idx])
            X_p[:, 1] = sh
            perm_b[i] = np.linalg.lstsq(X_p, y, rcond=None)[0][1]
        p_perm = float((np.abs(perm_b) >= abs(beta[1])).mean())

    out = {
        "beta_std": round(float(beta[1]), 4),
        "pct": round(float(pct), 2),
        "ci95_pct": (round(float(ci[0]), 2), round(float(ci[1]), 2)),
        "mde_pct": round(float(mde_pct), 2),
        "p_hac": float(p_hac[1]),
        "p_perm": p_perm,
    }
    if add_cloud:
        out["cloud_pct"] = round(float((beta[2] / mean_eff) * 100.0), 2)
        out["cloud_p_hac"] = float(p_hac[2])
    return out


def _farm_mechanism_checks(d: pd.DataFrame, aod_col: str, lags: int = 2) -> dict:
    """【機制方向檢驗】AOD × 低雲交互作用 ＋ 極端高 AOD（> P90），含場×月 FE 與 HAC SE。"""
    dd = d.sort_values(["farm", "date"]).reset_index(drop=True)
    dd["fm"] = dd["farm"] + "_" + dd["date"].dt.to_period("M").astype(str)
    fms = sorted(dd["fm"].unique())
    fe = [(dd["fm"] == fm).astype(float).values for fm in fms[1:]]
    y = dd["eff"].values
    mean_eff = float(y.mean())

    aod_z = _z(dd[aod_col])
    cloud_z = _z(dd["cloud"])
    low_c = (dd["cloud"] < dd["cloud"].quantile(0.33)).astype(float).values
    X1 = np.column_stack([np.ones(len(dd)), aod_z, cloud_z, low_c, aod_z * low_c] + fe)
    b1, *_ = np.linalg.lstsq(X1, y, rcond=None)
    se1 = _hac_se(X1, y - X1 @ b1, lags=lags)
    p1 = 2 * stats.t.sf(np.abs(b1 / se1), len(dd) - X1.shape[1])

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
def _within_fm_pair(d: pd.DataFrame, aod_col: str) -> dict:
    """場 × 月內配對（高 AOD − 低 AOD，以百分比相對平均效率表示）。"""
    diffs = []
    mean_eff = float(d["eff"].mean())
    for (farm, ym), g in d.groupby(["farm", d["date"].dt.to_period("M")]):
        if len(g) < 6:
            continue
        lo, hi = g[g[aod_col] < g[aod_col].median()], g[g[aod_col] >= g[aod_col].median()]
        if len(lo) < 2 or len(hi) < 2:
            continue
        diffs.append((float(hi["eff"].mean() - lo["eff"].mean()) / mean_eff) * 100.0)
    t, p = stats.ttest_1samp(diffs, 0.0)
    return {
        "n_cells": len(diffs),
        "mean_pct": round(float(np.mean(diffs)), 2),
        "n_neg": int(sum(x < 0 for x in diffs)),
        "p": float(p),
    }


def main() -> int:
    print("讀取台電 d006010 固定電場、NASA POWER 與 AERONET 分站資料 …")
    farms, start, end = fetch_farms_daily()
    nasa = fetch_farm_nasa("data", start, end)
    aero = fetch_farm_aeronet("data", start, end)

    d = farms.merge(nasa, on=["farm", "date"]).merge(aero, on=["farm", "date"], how="left")
    d = d.dropna(subset=["allsky", "clrsky", "cloud", "aod_merra", "cf"]).reset_index(drop=True)
    d["eff"] = d["cf"] / d["clrsky"]

    obs = d.dropna(subset=["aod_aero"]).reset_index(drop=True)
    miss = d[d["aod_aero"].isna()]

    print(f"\n窗口：{d['date'].min().date()} ～ {d['date'].max().date()}（共 {len(d)} 場×日，AERONET 覆蓋 {len(obs)} 場×日 = {len(obs)/len(d):.0%}）")
    for fkey, cfg in FARMS.items():
        sub = d[d["farm"] == fkey]
        print(f"  {cfg['label']}（{cfg['capacity_mw']:.0f} MW）：均 {sub.mean_mw.mean():.1f} MW、"
              f"峰 {sub.peak_mw.max():.1f} MW、日發電 vs NASA日射量 r = {sub.cf.corr(sub.allsky):+.2f}")

    # 空間解析度診斷：MERRA-2 vs AERONET 兩場相關
    piv_m = obs.pivot(index="date", columns="farm", values="aod_merra").dropna()
    piv_a = obs.pivot(index="date", columns="farm", values="aod_aero").dropna()
    print(f"\n空間解析度檢核（南鹽光 vs 彰濱光，相距 ~110 km）：")
    print(f"  MERRA-2 兩場 AOD 相關 r = {piv_m['nanyan'].corr(piv_m['changbin']):+.4f}"
          f"（差異標準差 {(piv_m['nanyan'] - piv_m['changbin']).std():.4f}）")
    print(f"  AERONET 兩場 AOD 相關 r = {piv_a['nanyan'].corr(piv_a['changbin']):+.4f}"
          f"（差異標準差 {(piv_a['nanyan'] - piv_a['changbin']).std():.4f}）")
    print(f"  MERRA-2 vs AERONET 相關 r = {obs.aod_merra.corr(obs.aod_aero):+.2f}"
          f"   晴天選擇：有觀測雲量 {obs.cloud.mean():.1f}% vs 無觀測 {miss.cloud.mean():.1f}%")

    low_thr = obs["cloud"].quantile(0.33)
    low_obs = obs[obs["cloud"] < low_thr].reset_index(drop=True)

    print(f"\n同一樣本並排對照（n = {len(obs)} 場×日，效應單位＝每 +1 SD AOD 造成之 % 變化）：")
    print("-" * 76)
    print(f"{'檢驗項目':<26} {'MERRA-2（再分析）':<24} {'AERONET（分站實測）'}")
    print("-" * 76)
    for label, add_c, add_fe in [
        ("只有 AOD（＋場 FE）", False, False),
        ("＋雲量（＋場 FE）", True, False),
        ("＋雲量＋場×月 FE（HAC）", True, True),
    ]:
        rm = _panel_ols(obs, "aod_merra", add_c, add_fe)
        ra = _panel_ols(obs, "aod_aero", add_c, add_fe)
        print(f"{label:<24}"
              f" {rm['pct']:+6.2f}% (p={rm['p_hac']:.3f})      "
              f" {ra['pct']:+6.2f}% (p={ra['p_hac']:.3f})")
        if add_fe:
            print(f"{'  └ 95% CI / MDE':<24}"
                  f" [{rm['ci95_pct'][0]:+.1f}, {rm['ci95_pct'][1]:+.1f}]% / ±{rm['mde_pct']:.1f}%"
                  f"   [{ra['ci95_pct'][0]:+.1f}, {ra['ci95_pct'][1]:+.1f}]% / ±{ra['mde_pct']:.1f}%")
            print(f"{'  └ 同格重排安慰劑 p':<24}"
                  f" p_perm = {rm['p_perm']:.3f}           "
                  f" p_perm = {ra['p_perm']:.3f}")
            print(f"{'  └ 對照：雲量效應':<24}"
                  f" {rm['cloud_pct']:+6.2f}% (p={rm['cloud_p_hac']:.4f})     "
                  f" {ra['cloud_pct']:+6.2f}% (p={ra['cloud_p_hac']:.4f})")

    pm = _within_fm_pair(obs, "aod_merra")
    pa = _within_fm_pair(obs, "aod_aero")
    print(f"{'場×月內配對':<24}"
          f" {pm['mean_pct']:+6.2f}% (p={pm['p']:.3f}, {pm['n_neg']}/{pm['n_cells']}負)"
          f"  {pa['mean_pct']:+6.2f}% (p={pa['p']:.3f}, {pa['n_neg']}/{pa['n_cells']}負)")

    lm = _panel_ols(low_obs, "aod_merra", False, True)
    la = _panel_ols(low_obs, "aod_aero", False, True)
    print(f"{'只看低雲日（n=' + str(len(low_obs)) + '）':<24}"
          f" {lm['pct']:+6.2f}% (p={lm['p_hac']:.3f})      "
          f" {la['pct']:+6.2f}% (p={la['p_hac']:.3f})")

    mm = _farm_mechanism_checks(obs, "aod_merra")
    ma = _farm_mechanism_checks(obs, "aod_aero")
    print(f"{'機制：AOD×低雲交互項':<24}"
          f" {mm['inter_pct']:+6.2f}% (p={mm['inter_p']:.3f})      "
          f" {ma['inter_pct']:+6.2f}% (p={ma['inter_p']:.3f})")
    print(f"{'機制：極端高AOD (>P90)':<24}"
          f" {mm['p90_pct']:+6.2f}% (p={mm['p90_p']:.3f})      "
          f" {ma['p90_pct']:+6.2f}% (p={ma['p90_p']:.3f})")
    print("-" * 76)

    print("\n雲量門檻敏感度（＋雲量＋場×月 FE，HAC SE）：")
    for q in (0.33, 0.50, 0.75, 1.00):
        sub = obs[obs["cloud"] <= obs["cloud"].quantile(q)].reset_index(drop=True)
        sm_q = _panel_ols(sub, "aod_merra", True, True)
        sa_q = _panel_ols(sub, "aod_aero", True, True)
        print(f"  cloud<=P{int(q*100):<3d} (n={len(sub):>3d})  "
              f"MERRA-2: {sm_q['pct']:+5.2f}% (p={sm_q['p_hac']:.3f}, MDE ±{sm_q['mde_pct']:.1f}%)   "
              f"AERONET: {sa_q['pct']:+5.2f}% (p={sa_q['p_hac']:.3f}, MDE ±{sa_q['mde_pct']:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
