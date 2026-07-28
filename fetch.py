"""抓取本研究需要的兩組開放資料(全程免金鑰、可重現)。

NASA POWER daily point API（免註冊、免金鑰）每日提供：
  ALLSKY_SFC_SW_DWN  全天空地表短波輻射
  CLRSKY_SFC_SW_DWN  晴空（無雲）地表短波輻射 —— 當季節潛力基準
  CLOUD_AMT          雲量 %          —— 本研究的**關鍵混淆控制**
  AOD_55             550nm 氣膠光學厚度（MERRA-2）—— 氣膠處理項

台電 19995「過去電力供需資訊」每日太陽能發電（萬瓩）—— **獨立實測**的結果變數。

⚠️ 方法上的要害：**不可**用 NASA 的日射量當結果變數。NASA 的 ALLSKY 主要源自
CERES 衛星輻射產品、含氣膠輸入，與 AOD 並非獨立量測，拿它回歸 AOD 會高估。只有
台電實測發電量與 NASA 的氣膠估計彼此獨立，「扣掉雲之後 AOD 還壓不壓得低發電」
才是可信的真檢驗。
"""
from __future__ import annotations

import io
import json
import time
import urllib.request
from pathlib import Path

# 台灣中南部光電密集區（台電光電裝置量集中於此）
POINTS = {
    "Tainan":    (120.20, 23.00),
    "Chiayi":    (120.35, 23.45),
    "Changhua":  (120.45, 24.05),
    "Kaohsiung": (120.35, 22.75),
}
NASA_PARAMS = "ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN,CLOUD_AMT,AOD_55"
NASA_API = "https://power.larc.nasa.gov/api/temporal/daily/point"
START, END = "20250101", "20260531"   # 台電光電分項自 2025 起

TAIPOWER_ID = 19995
GOV_API = "https://data.gov.tw/api/v2/rest/dataset/{}"
FALLBACK = "https://service.taipower.com.tw/data/opendata/apply/file/d006005/001.csv"

_UA = {"User-Agent": "taiwan-solar-dimming/1.0 (open research)"}


def _get(url: str, timeout: int = 120) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=timeout).read()


def fetch_nasa(cache_dir: Path, start: str = START, end: str = END) -> dict:
    """逐點抓 NASA POWER 日資料並快取，回傳 {地名: json路徑}。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, (lon, lat) in POINTS.items():
        f = cache_dir / f"nasa_{name}.json"
        if not f.exists():
            url = (f"{NASA_API}?parameters={NASA_PARAMS}&community=RE"
                   f"&longitude={lon}&latitude={lat}&start={start}&end={end}&format=JSON")
            last = None
            for attempt in range(1, 4):
                try:
                    raw = _get(url)
                    json.loads(raw)["properties"]["parameter"]   # 驗證結構
                    f.write_bytes(raw)
                    break
                except Exception as exc:  # noqa: BLE001 — 外部 API 不穩，重試
                    last = f"{type(exc).__name__}: {exc}"
                    if attempt < 3:
                        time.sleep(3 * attempt)
            else:
                raise RuntimeError(f"NASA POWER 抓取 {name} 失敗：{last}")
        out[name] = f
    return out


def _taipower_url(timeout: int) -> str:
    """從 data.gov.tw 取下載網址；失敗落回已知直接網址。"""
    try:
        dist = json.loads(_get(GOV_API.format(TAIPOWER_ID), timeout))["result"]["distribution"]
        for r in dist:
            if r.get("resourceDownloadUrl"):
                return r["resourceDownloadUrl"]
    except Exception:  # noqa: BLE001
        pass
    return FALLBACK


def fetch_taipower(cache_dir: Path, timeout: int = 40) -> Path:
    """抓台電每日供需 CSV（含太陽能發電），快取後回傳路徑。"""
    import pandas as pd
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"taipower_{TAIPOWER_ID}.csv"
    if out.exists():
        return out
    url = _taipower_url(timeout)
    last = None
    for attempt in range(1, 4):
        try:
            raw = _get(url, timeout)
            pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig", nrows=5)   # 驗證可解析
            out.write_bytes(raw)
            return out
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
            if attempt < 3:
                time.sleep(3 * attempt)
    raise RuntimeError(f"台電 {TAIPOWER_ID} 抓取失敗：{last}")


def fetch_all(cache_dir: str = "data") -> dict:
    cd = Path(cache_dir)
    return {"nasa": fetch_nasa(cd), "taipower": fetch_taipower(cd)}


if __name__ == "__main__":
    p = fetch_all()
    print(f"NASA POWER  {len(p['nasa'])} 點：{', '.join(p['nasa'])}")
    print(f"台電        {p['taipower']}")
