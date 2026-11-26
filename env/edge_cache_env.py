"""邊緣快取與頻寬分配環境。

一個 step 處理一個使用者請求；每 M 個請求是一個時段（slot），
每個時段開始時頻寬預算重置為 B，熱門度也會跟著時間改變。

Observation（全部在 [-1, 1]）依序是：
    [0 : N]                 目前請求檔案的 one-hot
    [N : N+C]               每個快取格的檔案，過去 K 個時段的平均請求頻率（空格 = -1）
    [N+C : N+C+K*N]         各檔案過去 K 個時段的請求頻率（最新的時段在前）
    [-4]                    剩餘頻寬比例
    [-3]                    時段內剩餘請求比例
    [-2], [-1]              sin(t), cos(t)，t 是一天中的時間

Action：Discrete((C+1) * 3)
    cache_action = action // 3    0 = 不放入；i = 把目前的檔案放進第 i 格（1~C）
                                  只有 cache miss 時有效，hit 時會被忽略
    bw_level     = action % 3     0 / 1 / 2 = 低 / 中 / 高

Reward：
    r = -( W_DELAY * delay / d_ref + W_BACKHAUL * backhaul / s_max )
    d_ref = 最大檔案用中頻寬傳完的時間 + 回程延遲，讓兩項的大小差不多

info：
    hit             bool   這次請求是否命中快取
    delay           float  這次請求的延遲（秒）
    backhaul_bytes  float  這次請求造成的回程流量（MB）
    bandwidth       float  實際分到的頻寬（MB/s）
    file_id         int    這次請求的檔案編號
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding

import config as cfg

EPISODE_LEN = cfg.SLOTS_PER_EPISODE * cfg.REQUESTS_PER_SLOT


def decode_action(action):
    """把動作編號拆成 (cache_action, bw_level)。"""
    return int(action) // 3, int(action) % 3


class RequestGenerator:
    """產生請求：Zipf 熱門度，尖峰和離峰兩組排行隨時間交替，再加上緩慢漂移。

    只使用傳進來的 rng，不受 agent 的動作影響，
    所以同一個 seed 一定會產生同一串請求。
    """

    def __init__(self, rng):
        self.rng = rng
        n = cfg.N_FILES
        self.sizes = rng.uniform(*cfg.FILE_SIZE_RANGE, n)
        zipf = 1.0 / np.arange(1, n + 1) ** cfg.ZIPF_ALPHA
        self.zipf = zipf / zipf.sum()
        # rank_x[f] = 檔案 f 的熱門名次（0 = 最熱門）
        self.rank_peak = rng.permutation(n)
        self.rank_off = rng.permutation(n)
        self.slot = 0
        self._update_probs()

    def _update_probs(self):
        hour = self.slot % cfg.SLOTS_PER_DAY
        # w = 1 在尖峰時段，w = 0 在 12 小時後的離峰時段，中間平滑過渡
        w = (1 + np.cos(2 * np.pi * (hour - cfg.PEAK_HOUR) / cfg.SLOTS_PER_DAY)) / 2
        self.probs = w * self.zipf[self.rank_peak] + (1 - w) * self.zipf[self.rank_off]

    def next_slot(self):
        self.slot += 1
        for rank in (self.rank_peak, self.rank_off):
            for _ in range(cfg.DRIFT_SWAPS):
                i, j = self.rng.choice(cfg.N_FILES, 2, replace=False)
                rank[i], rank[j] = rank[j], rank[i]
        self._update_probs()

    def sample(self):
        return int(self.rng.choice(cfg.N_FILES, p=self.probs))


def make_trace(seed=cfg.TEST_SEED):
    """產生一個 episode 的固定請求序列，給 baseline（尤其是需要看未來的 Belady）用。

    回傳 (file_ids, sizes)，和 env.reset(seed=seed) 之後環境實際送出的請求完全一樣。
    """
    rng, _ = seeding.np_random(seed)
    gen = RequestGenerator(rng)
    ids = []
    for t in range(EPISODE_LEN):
        if t > 0 and t % cfg.REQUESTS_PER_SLOT == 0:
            gen.next_slot()
        ids.append(gen.sample())
    return np.array(ids), gen.sizes


class EdgeCacheEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.n = cfg.N_FILES
        self.c = cfg.CACHE_SIZE
        self.k = cfg.HISTORY_K
        self.m = cfg.REQUESTS_PER_SLOT
        self.obs_dim = self.n + self.c + self.k * self.n + 4
        self.s_max = cfg.FILE_SIZE_RANGE[1]
        self.d_ref = self.s_max / cfg.BANDWIDTH_LEVELS[1] + cfg.BACKHAUL_DELAY

        self.observation_space = spaces.Box(-1.0, 1.0, shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete((self.c + 1) * 3)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.gen = RequestGenerator(self.np_random)
        self.cache = np.full(self.c, -1)            # 每格放的檔案編號，-1 = 空格
        self.history = np.zeros((self.k, self.n))   # 過去 K 個時段各檔案的請求頻率
        self.slot_counts = np.zeros(self.n)         # 目前時段各檔案被請求幾次
        self.bw_left = cfg.BANDWIDTH_PER_SLOT
        self.t = 0
        self.request = self.gen.sample()
        return self._obs(), {}

    def step(self, action):
        cache_action, bw_level = decode_action(action)
        f = self.request
        size = self.gen.sizes[f]
        hit = bool((self.cache == f).any())

        # 1. 快取：只有 miss 時才能放入（檔案反正要從回程抓，順便存起來）
        if not hit and cache_action > 0:
            self.cache[cache_action - 1] = f

        # 2. 頻寬：預算不夠選的等級就只能用剩下的，完全用完時給保底頻寬
        bw = min(cfg.BANDWIDTH_LEVELS[bw_level], self.bw_left)
        self.bw_left -= bw
        bw = max(bw, cfg.MIN_BANDWIDTH)

        # 3. 延遲、回程負載、reward
        delay = size / bw + (0.0 if hit else cfg.BACKHAUL_DELAY)
        backhaul = 0.0 if hit else size
        reward = -(cfg.W_DELAY * delay / self.d_ref + cfg.W_BACKHAUL * backhaul / self.s_max)

        # 4. 時間往前；換時段時更新歷史、重置頻寬、熱門度漂移
        self.slot_counts[f] += 1
        self.t += 1
        if self.t % self.m == 0:
            self.history = np.roll(self.history, 1, axis=0)
            self.history[0] = self.slot_counts / self.m
            self.slot_counts[:] = 0
            self.bw_left = cfg.BANDWIDTH_PER_SLOT
            self.gen.next_slot()
        self.request = self.gen.sample()

        info = {
            "hit": hit,
            "delay": float(delay),
            "backhaul_bytes": float(backhaul),
            "bandwidth": float(bw),
            "file_id": f,
        }
        truncated = self.t >= EPISODE_LEN
        return self._obs(), float(reward), False, truncated, info

    def _obs(self):
        onehot = np.zeros(self.n)
        onehot[self.request] = 1.0
        recent = self.history.mean(axis=0)
        cache_feat = np.where(self.cache >= 0, recent[self.cache], -1.0)
        step_in_slot = self.t % self.m
        phase = 2 * np.pi * (self.gen.slot + step_in_slot / self.m) / cfg.SLOTS_PER_DAY
        extra = [self.bw_left / cfg.BANDWIDTH_PER_SLOT, 1 - step_in_slot / self.m,
                 np.sin(phase), np.cos(phase)]
        return np.concatenate([onehot, cache_feat, self.history.ravel(), extra]).astype(np.float32)
