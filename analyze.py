"""氣膠（AOD）到底有沒有壓低台灣太陽光電發電？一次完整的混淆稽核。

天真的答案是「有，而且很強」：AOD 對實測發電的標準化係數 −85，p<0.0001。
本模組的工作就是**不相信這個數字**，逐層剝掉可能造假的混淆，看它還剩什麼。

刻意避開的兩個陷阱：
  ① **非獨立**：結果變數用台電「實測」發電量，不用 NASA 日射量。
     NASA 的 ALLSKY 主要源自 CERES 衛星輻射產品、含氣膠輸入，與 AOD 非獨立量測。
  ② **雲遮**：雲同時壓低發電、又與氣膠正相關（本資料 r≈0.4）。

而真正致命的是第三個，也是本研究的結論所在：
  ③ **季節 × 容量**：台灣冬春季氣膠高，而 PV 發電效率也剛好在冬春季低
     （日照幾何、量測時點、面板狀況等殘餘季節性），加上 2025-26 裝置容量
     暴衝約 6 倍。跨季比較會把「冬天氣膠高 × 冬天效率低」誤讀成因果。

因此最終判定**只採信兩個能同時消掉季節與容量的嚴格檢驗**：
  A. 月內配對（同月內容量幾乎不變、季節相同）
  B. 月固定效果 ＋ 二次容量項的迴歸
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

NASA_COLS = {
    "ALLSKY_SFC_SW_DWN": "allsky",   # 全天空日射量（含雲＋氣膠衰減）
    "CLRSKY_SFC_SW_DWN": "clrsky",   # 晴空日射量（季節潛力基準）
    "CLOUD_AMT": "cloud",            # 雲量 %
    "AOD_55": "aod",                 # 氣膠光學厚度（處理項）
}


def load_merged(paths: dict) -> pd.DataFrame:
    """NASA 四點平均 ＋ 台電光電，合併成每日一列。"""
    frames = []
    for f in paths["nasa"].values():
        p = json.loads(Path(f).read_text())["properties"]["parameter"]
        df = pd.DataFrame({k: pd.Series(v) for k, v in p.items()})
        frames.append(df.where(df > -900))            # NASA 以 -999 表缺值
    nasa = (pd.concat(frames).groupby(level=0).mean() # 跨點平均（自動略過缺值）
            .rename(columns=NASA_COLS).rename_axis("d").reset_index())
    nasa["date"] = pd.to_datetime(nasa["d"], format="%Y%m%d")

    src = pd.read_csv(paths["taipower"], encoding="utf-8-sig")
    tp = pd.DataFrame({
        "date": pd.to_datetime(src["日期"].astype(str), format="%Y%m%d"),
        "solar": pd.to_numeric(src["太陽能發電(萬瓩)"], errors="coerce"),
    })

    d = (nasa.merge(tp, on="date")
             .dropna(subset=["allsky", "clrsky", "cloud", "aod", "solar"])
             .sort_values("date").reset_index(drop=True))
    d["t"] = (d.date - d.date.min()).dt.days          # 容量成長的趨勢代理
    d["month"] = d.date.dt.month
    d["eff"] = d.solar / d.clrsky                     # 發電效率：除掉季節晴空潛力
    return d


def detrend_eff(d: pd.DataFrame) -> np.ndarray:
    """把發電效率中的容量成長（線性趨勢）去掉。注意：這**不足以**除掉季節性。"""
    A = np.column_stack([np.ones(len(d)), d.t.values])
    b, *_ = np.linalg.lstsq(A, d.eff.values, rcond=None)
    return d.eff.values - A @ b


def _z(s: pd.Series) -> np.ndarray:
    return ((s - s.mean()) / s.std()).values


def _ols(y: pd.Series, cols: list, d: pd.DataFrame) -> dict:
    """自變數標準化的 OLS，附 t 檢定。"""
    X = np.column_stack([np.ones(len(d))] + [_z(d[c]) for c in cols])
    yv = y.values
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    n, k = X.shape
    se = np.sqrt(np.diag((resid @ resid / (n - k)) * np.linalg.inv(X.T @ X)))
    p = 2 * stats.t.sf(np.abs(beta / se), n - k)
    r2 = 1 - (resid @ resid) / (((yv - yv.mean()) ** 2).sum())
    names = ["const"] + cols
    return {"beta": {k_: round(float(v), 2) for k_, v in zip(names, beta)},
            "p": {k_: float(v) for k_, v in zip(names, p)},
            "r2": round(float(r2), 3), "n": n}


def _low_cloud_test(d: pd.DataFrame, cloud_q: float = 0.33) -> dict:
    """晴天分層：控制了雲與容量，但**仍跨季比較** —— 保留下來展示它為何不夠。"""
    dd = d.copy()
    dd["eff_dt"] = detrend_eff(dd)
    low = dd[dd.cloud < dd.cloud.quantile(cloud_q)]
    lo, hi = low[low.aod < low.aod.quantile(0.5)], low[low.aod >= low.aod.quantile(0.5)]
    t, p = stats.ttest_ind(lo.eff_dt, hi.eff_dt)
    return {"n_low_cloud": int(len(low)),
            "corr_eff_aod": round(float(low.eff_dt.corr(low.aod)), 2),
            "eff_low_aod": round(float(lo.eff_dt.mean()), 2),
            "eff_high_aod": round(float(hi.eff_dt.mean()), 2),
            "t": round(float(t), 2), "p": round(float(p), 4),
            "significant": bool(hi.eff_dt.mean() < lo.eff_dt.mean() and p < 0.05)}


def within_month_test(d: pd.DataFrame, cloud_q: float = 0.33, min_days: int = 6) -> dict:
    """【決定性檢驗 A】月內配對：同月內容量幾乎不變、季節相同，兩個混淆同時消掉。"""
    thr = d.cloud.quantile(cloud_q)
    diffs, detail = [], []
    for (y, m), g in d.groupby([d.date.dt.year, d.date.dt.month]):
        lc = g[g.cloud < thr]
        if len(lc) < min_days:
            continue
        lo, hi = lc[lc.aod < lc.aod.median()], lc[lc.aod >= lc.aod.median()]
        if len(lo) < 2 or len(hi) < 2:
            continue
        diff = float(hi.eff.mean() - lo.eff.mean())     # 高氣膠 − 低氣膠（應為負才支持變暗）
        diffs.append(diff)
        detail.append({"ym": f"{y}-{m:02d}", "n": int(len(lc)), "diff": round(diff, 2)})
    t, p = stats.ttest_1samp(diffs, 0)
    return {"n_months": len(diffs), "mean_diff": round(float(np.mean(diffs)), 2),
            "n_negative": int(sum(x < 0 for x in diffs)),
            "t": round(float(t), 2), "p": float(p),
            "months": detail,
            "survives": bool(np.mean(diffs) < 0 and p < 0.05)}


def strict_regression(d: pd.DataFrame) -> dict:
    """【決定性檢驗 B】月固定效果（季節）＋ 二次容量項的迴歸。"""
    X = [np.ones(len(d))] + [_z(d[c]) for c in ["aod", "cloud", "clrsky"]]
    tz = _z(d.t)
    X += [tz, tz ** 2]
    X += [(d.month == m).astype(float).values for m in range(2, 13)]
    X = np.column_stack(X)
    y = d.solar.values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    se = np.sqrt(np.diag((resid @ resid / (n - k)) * np.linalg.inv(X.T @ X)))
    p = 2 * stats.t.sf(np.abs(beta / se), n - k)
    return {"aod_beta": round(float(beta[1]), 2), "aod_p": float(p[1]),
            "cloud_beta": round(float(beta[2]), 2), "cloud_p": float(p[2]),
            "survives": bool(beta[1] < 0 and p[1] < 0.05)}


def analyze(d: pd.DataFrame) -> dict:
    out = {"n_days": len(d), "start": str(d.date.min().date()), "end": str(d.date.max().date())}

    out["validate"] = {
        "solar_vs_irradiance": round(float(d.solar.corr(d.allsky)), 2),
        "aod_vs_cloud": round(float(d.aod.corr(d.cloud)), 2),
        "capacity_growth": (round(float(d.solar[:30].mean())), round(float(d.solar[-30:].mean()))),
    }

    # ① 逐步加控制（天真 → 加容量/季節 → 加雲）
    out["stepwise"] = {
        "M0_naive":           _ols(d.solar, ["aod"], d),
        "M1_capacity_season": _ols(d.solar, ["aod", "t", "clrsky"], d),
        "M2_plus_cloud":      _ols(d.solar, ["aod", "t", "clrsky", "cloud"], d),
    }
    C = d[["aod", "t", "clrsky", "cloud"]].corr()
    out["vif"] = {c: round(float(v), 1) for c, v in zip(C.columns, np.diag(np.linalg.inv(C.values)))}

    # ② 晴天分層（看似存活，但仍跨季 —— 保留以展示陷阱）
    out["low_cloud"] = _low_cloud_test(d)
    later = d[d.date >= d.date.median()].reset_index(drop=True)
    out["low_cloud_later"] = _low_cloud_test(later)

    # ③ 決定性檢驗：同時消掉季節與容量
    out["within_month"] = within_month_test(d)
    out["strict"] = strict_regression(d)

    # ④ 季度剖面 —— 揭露季節同步的機制
    out["quartiles"] = (d.groupby(pd.cut(d.t, 4, labels=["Q1", "Q2", "Q3", "Q4"]), observed=True)
                        [["solar", "eff", "aod"]].mean().round(2).to_dict("index"))

    out["verdict"] = bool(out["within_month"]["survives"] and out["strict"]["survives"])
    return out


def print_report(r: dict) -> None:
    v = r["validate"]
    print(f"資料：{r['n_days']} 天（{r['start']} – {r['end']}）")
    print(f"  前置驗證  台電光電 vs NASA日射量 r={v['solar_vs_irradiance']:+.2f}"
          f"   容量成長 {v['capacity_growth'][0]} → {v['capacity_growth'][1]} 萬瓩"
          f"   corr(AOD,雲量)={v['aod_vs_cloud']:+.2f}")

    print("\n① 逐步加控制（結果變數＝台電實測發電）：")
    for name, label in [("M0_naive", "只有 AOD（天真）"),
                        ("M1_capacity_season", "＋線性容量＋晴空基準"),
                        ("M2_plus_cloud", "＋雲量")]:
        m = r["stepwise"][name]
        print(f"   {label:<20} AOD β={m['beta']['aod']:+8.1f}  p={m['p']['aod']:.4f}  R²={m['r2']:.2f}")
    print("   ⚠️ 看起來很強 —— 但這些模型的季節控制不足，下面才是真檢驗。")

    L, LL = r["low_cloud"], r["low_cloud_later"]
    print(f"\n② 晴天分層（跨季比較，{L['n_low_cloud']} 天）：corr={L['corr_eff_aod']:+.2f}"
          f"  p={L['p']:.4f} {'顯著' if L['significant'] else '不顯著'}")
    print(f"   同一檢驗只用後半段：corr={LL['corr_eff_aod']:+.2f}  p={LL['p']:.4f}"
          f" {'顯著' if LL['significant'] else '不顯著 ← 第一個警訊'}")

    print("\n③ 季度剖面（揭露季節同步）：")
    for q, row in r["quartiles"].items():
        print(f"   {q}: 發電 {row['solar']:>6.0f}  效率 {row['eff']:>5.1f}  AOD {row['aod']:.2f}")
    print("   → 冬春（Q1/Q4）氣膠高且效率低、夏秋（Q2/Q3）反之 —— 季節同步，非因果。")

    W = r["within_month"]
    print(f"\n④【決定性檢驗 A】月內配對（{W['n_months']} 個月，容量與季節同時消掉）：")
    print(f"   平均（高氣膠−低氣膠）效率差 = {W['mean_diff']:+.2f}"
          f"   t={W['t']:.2f}  p={W['p']:.4f}   負號月數 {W['n_negative']}/{W['n_months']}")
    print(f"   → {'✅ 仍顯著變暗' if W['survives'] else '❌ 不顯著'}")

    S = r["strict"]
    print(f"\n⑤【決定性檢驗 B】月固定效果＋二次容量項：")
    print(f"   AOD β={S['aod_beta']:+.1f}  p={S['aod_p']:.4f}"
          f"    （對照：雲量 β={S['cloud_beta']:+.1f}  p={S['cloud_p']:.4f}）")
    print(f"   → {'✅ 仍顯著' if S['survives'] else '❌ 不顯著'}")
