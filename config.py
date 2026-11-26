"""共用參數。只有 A（環境負責人）修改；其他人要改請先跟 A 說。"""

# ---------- 檔案庫與請求 ----------
N_FILES = 50              # 檔案總數 N
ZIPF_ALPHA = 0.8          # Zipf 分佈參數 α，越大熱門度越集中
FILE_SIZE_RANGE = (1.0, 10.0)   # 檔案大小範圍（MB）
PEAK_HOUR = 20            # 尖峰時段（20 點），離峰排行在 12 小時後最強
DRIFT_SWAPS = 2           # 每個時段隨機交換幾對檔案的名次，讓熱門度慢慢漂移

# ---------- 快取 ----------
CACHE_SIZE = 10           # 快取容量 C（可放幾個檔案）

# ---------- 頻寬 ----------
REQUESTS_PER_SLOT = 20    # 每個時段的請求數 M
BANDWIDTH_PER_SLOT = 100.0      # 每個時段的總頻寬 B（MB/s）
BANDWIDTH_LEVELS = (2.0, 5.0, 10.0)  # 低 / 中 / 高 三個頻寬等級（MB/s）
MIN_BANDWIDTH = 0.5       # 頻寬預算用完時的保底頻寬（MB/s）
BACKHAUL_DELAY = 0.5      # cache miss 時的回程延遲 d_bh（秒）

# ---------- 時間 ----------
SLOTS_PER_DAY = 24        # 一天幾個時段，用來算 sin/cos 時間特徵
SLOTS_PER_EPISODE = 24    # 一個 episode 跑幾個時段

# ---------- State ----------
HISTORY_K = 5             # 記錄過去幾個時段的請求頻率 K

# ---------- Reward ----------
W_DELAY = 1.0             # 延遲權重 w_d
W_BACKHAUL = 1.0          # 回程負載權重 w_b

# ---------- 實驗 ----------
TEST_SEED = 2026          # 固定測試序列用的 seed，所有方法都用這個比較
