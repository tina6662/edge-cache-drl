# Edge Caching & Bandwidth Allocation with DRL

深度強化學習期末專案。用 DRL 決定邊緣節點「要快取哪些檔案」和「每個請求分配多少頻寬」，
目標是降低平均延遲和回程網路（backhaul）流量，並和 LRU、LFU 比較。

完整的設計和分工請看 `docs/期末專案分工說明.pdf`。

## 資料夾與負責人

| 位置 | 負責 | 內容 |
|---|---|---|
| `config.py` | A | 共用參數（N、C、B…） |
| `env/` | A | `EdgeCacheEnv` 環境 |
| `plots/hit_curve.py` | A | 命中率隨時間變化的曲線（用法寫在檔案最上面） |
| `baselines/` | B | LRU、LFU、Random、Belady、`evaluate()` |
| `train_dqn.py` | C | DQN 訓練 |
| `extensions/` | D | Double / Dueling DQN、消融實驗 |
| `results/` | 全部 | 所有圖表和數據輸出到這裡 |
| `docs/` | E | 背景資料 |
| `report/` | E | 整理各組結果、產出報告圖表（`python -m report.make_figures` → `results/final/`） |

## 規則

1. **只改自己負責的資料夾**，這樣幾乎不會有衝突。
2. **`config.py` 和 `env/` 只有 A 改**，要改請先跟 A 說。
3. 直接在 `main` 分支上 push 就好。
4. 訓練好的模型檔（`.zip`、`.pt`）不要推上來，太大了。

## 開始使用

```bash
git clone https://github.com/tina6662/edge-cache-drl.git
cd edge-cache-drl
python -m venv .venv && source .venv/bin/activate   # Windows：.venv\Scripts\activate
pip install -r requirements.txt
```

每次開工前先 `git pull`，做完：

```bash
git add .
git commit -m "說明你改了什麼"
git push
```

## 環境怎麼用

```python
from env import EdgeCacheEnv, decode_action

env = EdgeCacheEnv()
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info)   # {'hit': ..., 'delay': ..., 'backhaul_bytes': ..., 'bandwidth': ..., 'file_id': ...}
```

**固定測試序列（B 寫 baseline 用）：**

```python
from env import make_trace

file_ids, sizes = make_trace()   # 預設用 config.TEST_SEED
```

`make_trace(seed)` 產生的請求，和 `env.reset(seed=seed)` 之後環境實際送出的請求完全一樣，
所以 Belady 這種需要知道未來的方法可以直接用。

**檢查環境：** `python -m env.sanity_check`

Observation、Action、Reward、info 的詳細格式寫在 `env/edge_cache_env.py` 最上面。
