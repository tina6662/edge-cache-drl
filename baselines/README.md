# Member B：基準演算法與效能評估

本資料夾負責邊緣快取專案中的基準快取策略、統一評估流程與多隨機種子分析。所有實驗均使用主專案的 `config.py` 與 `env/`，不另外建立第二套環境模擬器。

## 實作內容

- **LRU**：最近最少使用，快取未滿時優先填入空槽位。
- **LFU**：最不常使用；頻率相同時，以最近最少使用者優先淘汰。
- **Random**：隨機選擇快取槽位替換，使用固定 Seed 以利重現。
- **Belady（MIN）**：利用完整未來請求序列進行離線替換，作為理論參考，不是可直接部署的線上策略。
- **統一評估器**：所有策略均透過 `EdgeCacheEnv` 評估，固定使用 Medium 頻寬。
- **多 Seed 時序分析**：分析 2026–2035 共 10 個 Seed、24 個時段的快取命中率與整體效能。

## 執行方式

請在專案根目錄執行，而不是在 `baselines/` 資料夾內執行。

```bash
# 單一 Seed 的四種策略比較
python -m baselines.evaluate

# 10 個 Seed 的時序與整體效能分析
python -m baselines.analyze_time_series

# 執行單元測試
python -m unittest baselines.test_baselines -v
```

## 評估設定

- 檔案數量、快取容量、請求數與頻寬等設定皆讀取主專案 `config.py`。
- 每個 Seed 的請求序列由 `make_trace(seed)` 產生，並由 `evaluate()` 驗證環境實際請求與該序列一致。
- LRU、LFU、Random、Belady 在同一 Seed 下使用相同請求序列。
- Random 策略的隨機數產生器使用該 Seed；不再另外加入策略偏移量。
- 四種策略的延遲、命中與回程流量均取自 `EdgeCacheEnv.step()` 回傳的 `info`，避免分析程式與環境使用不同計算公式。

## 輸出位置

所有結果統一輸出至 `results/baseline/`：

- `baseline_comparison.csv`：單一 Seed 的策略比較。
- `timeseries_seed_level.csv`：每個 Seed、策略與時段的資料。
- `timeseries_summary.csv`：各時段跨 Seed 的平均值、標準差與標準誤。
- `timeseries_overall_seed_level.csv`：每個 Seed 的整體結果。
- `timeseries_overall_summary.csv`：跨 Seed 的整體平均值與標準差。
- `hit_rate_by_slot.png`：各時段命中率，陰影為平均值 ± 1 標準誤（SE）。
- `overall_comparison.png`：整體指標比較，誤差棒為平均值 ± 1 標準差（SD）。

## 指標定義與注意事項

- **快取命中率**：命中請求數除以總請求數。
- **平均延遲**：每筆請求延遲的算術平均。
- **回程流量**：整個 Episode 的回源資料量，單位 MB。
- 環境 `info["backhaul_bytes"]` 欄位名稱雖含 bytes，但目前環境實際回傳單位為 MB，因此輸出欄位使用 `backhaul_traffic_mb`。
- Belady 使用未來請求資訊，結果只能視為離線理論參考，不應與線上策略的可部署性混為一談。
- 請求序列為專案環境產生的合成資料，不代表真實 CDN 或影音平台的使用者流量。
