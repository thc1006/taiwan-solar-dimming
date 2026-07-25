# 貢獻指南 · Contributing

這是一份誠實的否定結果，也是一次混淆稽核的示範。歡迎你來挑戰它。

## 最歡迎的兩種貢獻

- **戳破稽核**：如果你發現我的控制有漏洞、安慰劑設計不當，或效應其實站得住，請告訴我。
  這正是這個專案的重點 —— 一個看似顯著的相關，能不能撐過嚴格檢驗。
- **更好的資料**：如果有更長的時序、更細的裝置容量序列，或地面實測的氣膠資料，
  能讓這題真正被回答，非常歡迎補上。

## 跑起來

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
python run.py
```

全程免金鑰。資料由程式即時抓取並快取，不進版本庫。

## 幾點約定

- 改動分析時，請一併說明它如何影響結論，並盡量附上可重現的數字。
- 不要為了讓結果變顯著而事後挑門檻或子樣本；若要做探索性分析，請明確標示。
- 程式風格對齊現有檔案；中文排版遵循
  [中文文案排版指北](https://github.com/sparanoid/chinese-copywriting-guidelines)。
- 想先討論就開一個 [issue](https://github.com/thc1006/taiwan-solar-dimming/issues)。

這是一個由一人維護的小型研究專案，回覆可能需要一點時間，先謝謝你的耐心。
參與本專案即表示你同意遵守[行為準則](CODE_OF_CONDUCT.md)。
