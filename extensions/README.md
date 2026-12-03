# extensions/（成員 D）

延伸實驗：Double DQN、Dueling DQN、Reward 權重消融實驗，以及時間夠再做的 PPO / A2C。
只讀取 `config.py`、`env/`、`baselines/`、`train_dqn.py`，不修改別人的程式。

## 檔案

| 檔案 | 內容 |
|---|---|
| `common.py` | 共用工具：換權重的 reward wrapper、詳細評估（含頻寬等級統計） |
| `dqn_variants.py` | 改寫 CleanRL 單檔 DQN，加上 Double / Dueling 開關，和 C 的 DQN 比較 |
| `reward_ablation.py` | w_d : w_b 消融實驗（1:0、0:1、1:1、2:1） |

## 執行（在專案根目錄）

```bash
# 1. 先試跑，確認流程沒問題（各約 1 分鐘）
python -m extensions.dqn_variants --quick
python -m extensions.reward_ablation --quick

# 2. 正式實驗
python -m extensions.dqn_variants          # 4 種版本 × 3 seed × 100 萬步
python -m extensions.reward_ablation       # 4 種權重 × 3 seed × 40 萬步

# 只重做評估和圖（不重新訓練）
python -m extensions.dqn_variants --report
python -m extensions.reward_ablation --report

# 3. 時間夠再做：PPO、A2C（結果會併入 variants 的比較表）
python -m extensions.dqn_variants --pg
```

C 的 DQN 模型（`results/dqn/models/final_seed*_best.zip`）存在的話，會自動放進比較表。
模型檔只存在自己電腦，要比較時請 C 傳給你，放到同一個位置。

## 輸出

| 位置 | 內容 |
|---|---|
| `results/extensions/variants/variants_comparison.csv` | 延伸方法比較表 |
| `results/extensions/variants/learning_curves.png` | 4 種 DQN 的驗證曲線 |
| `results/extensions/ablation/ablation_table.csv` | 消融實驗數據 |
| `results/extensions/ablation/ablation.png` | 消融實驗圖：延遲 vs. 回程流量、頻寬等級比例 |

## 公平比較的設定

- 超參數全部沿用 C 的 `FINAL`；4 種 DQN 版本唯一的差別是 Double / Dueling 開關
- 和 C 一樣：驗證用 `VAL_SEEDS` 挑最佳模型，最後只在全組共用的 `EVAL_SEEDS` 上測試
- 消融實驗的 reward 用和環境相同的公式、只換權重；開跑前會自動檢查，
  如果 A 改了 reward 公式，程式會停下來提醒
