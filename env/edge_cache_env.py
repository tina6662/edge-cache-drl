"""邊緣快取與頻寬分配環境。

目前是「介面版」：observation / action 的格式和 info 欄位都已經定好，
但 step() 回傳的內容是隨機的。其他人可以先用它把程式跑通，
A 之後會把 TODO 的部分換成真正的模擬，格式不會變。

Observation（全部在 [-1, 1]）依序是：
    [0 : N]                 目前請求檔案的 one-hot
    [N : N+C]               每個快取格的檔案，最近被請求的頻率
    [N+C : N+C+K*N]         各檔案過去 K 個時段的請求頻率
    [-4]                    剩餘頻寬比例
    [-3]                    時段內剩餘請求比例
    [-2], [-1]              sin(t), cos(t)

Action：Discrete((C+1) * 3)
    cache_action = action // 3    0 = 不放入；i = 替換第 i 格（1~C）
    bw_level     = action % 3     0 / 1 / 2 = 低 / 中 / 高

info：
    hit             bool   這次請求是否命中快取
    delay           float  這次請求的延遲（秒）
    backhaul_bytes  float  這次請求造成的回程流量（MB）
    file_id         int    這次請求的檔案編號
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

import config as cfg


def decode_action(action):
    """把動作編號拆成 (cache_action, bw_level)。"""
    return int(action) // 3, int(action) % 3


class EdgeCacheEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.n = cfg.N_FILES
        self.c = cfg.CACHE_SIZE
        self.k = cfg.HISTORY_K
        self.obs_dim = self.n + self.c + self.k * self.n + 4
        self.episode_len = cfg.SLOTS_PER_EPISODE * cfg.REQUESTS_PER_SLOT

        self.observation_space = spaces.Box(-1.0, 1.0, shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete((self.c + 1) * 3)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        # TODO(A)：初始化快取、頻寬、Zipf 請求產生器
        return self._random_obs(), {}

    def step(self, action):
        cache_action, bw_level = decode_action(action)
        self.t += 1
        # TODO(A)：依動作更新快取、分配頻寬、計算延遲和回程負載，再抽下一個請求
        info = {
            "hit": bool(self.np_random.random() < 0.5),
            "delay": float(self.np_random.random()),
            "backhaul_bytes": float(self.np_random.random()),
            "file_id": int(self.np_random.integers(self.n)),
        }
        reward = -float(self.np_random.random())
        terminated = False
        truncated = self.t >= self.episode_len
        return self._random_obs(), reward, terminated, truncated, info

    def _random_obs(self):
        return self.np_random.uniform(-1, 1, self.obs_dim).astype(np.float32)
