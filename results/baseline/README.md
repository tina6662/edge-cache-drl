# 實驗結果

基準演算法的 CSV 與圖表統一存放於 `results/baseline/`。

執行以下指令即可依照目前 `baselines/` 程式重新產生所有結果：

```bash
python -m baselines.evaluate
python -m baselines.analyze_time_series
```

請勿將其他實驗（例如 DRL 訓練曲線或不同快取策略的測試）混放在 `results/baseline/`，以免不同實驗設定的數據被誤認為同一組比較結果。
