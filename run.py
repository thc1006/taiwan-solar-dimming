"""端到端：抓開放資料 → 混淆檢驗分析 → 出圖與報告。

    uv run run.py          # 或 python run.py
"""
from __future__ import annotations

from fetch import fetch_all
from analyze import load_merged, analyze, print_report
from make_figures import make_figures


def main() -> int:
    print("抓取 NASA POWER（免金鑰）與台電開放資料 …")
    paths = fetch_all()
    d = load_merged(paths)
    print(f"  合併 {len(d)} 天\n")

    r = analyze(d)
    print_report(r)

    figs = make_figures(d, r)
    print("\n圖已輸出：")
    for p in figs:
        print(f"  {p}")

    print("\n" + "=" * 66)
    W, S = r["within_month"], r["strict"]
    if r["verdict"]:
        print("結論：氣膠壓低台灣光電發電的效果，撐過了季節與容量的嚴格控制。")
    else:
        print("結論（誠實的否定）：天真估計看似很強（AOD β≈-85, p<0.0001），")
        print("但一旦用月固定效果／月內配對把**季節**與**容量成長**同時控制掉，效果就消失：")
        print(f"  月內配對 平均差 {W['mean_diff']:+.2f}  p={W['p']:.2f}"
              f"（負號僅 {W['n_negative']}/{W['n_months']} 個月，近乎擲硬幣）")
        print(f"  嚴格迴歸 AOD p={S['aod_p']:.2f}（同一模型中雲量 p={S['cloud_p']:.4f} 仍顯著）")
        print("  → 原始相關是『冬春氣膠高 × 冬春發電效率低』的季節同步，不是因果。")
        print("  ⚠️ 這是『未偵測到』，不等於『不存在』：台電光電為尖峰時點值、")
        print("     且缺真實裝置容量序列，量測品質不足以偵測台灣這種較小的效應。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
