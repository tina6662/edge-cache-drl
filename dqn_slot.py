"""成員 C：改良版 DQN 的兩個元件，環境和其他人的程式都不用改。

1. FeatureTracker / SlotObs：把觀察值整理成「目前檔案和每個快取格各有多熱門」。
   只使用過去的請求和節點自己的快取內容，不偷看未來。
2. SlotPolicy：10 個快取格用同一個小網路評分，學到的淘汰方式可套用到每一格。

使用訓練好的模型：
    from dqn_slot import slot_policy
    hits = collect_hits(slot_policy("results/dqn_slot/models/模型.zip"))
"""

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork
from torch import nn

import config as cfg
from env import EdgeCacheEnv

N, C, K, M = cfg.N_FILES, cfg.CACHE_SIZE, cfg.HISTORY_K, cfg.REQUESTS_PER_SLOT
FILE_DIM = 7                             # 每個檔案的熱門度特徵數
GLOBAL_DIM = FILE_DIM + 6                # 目前檔案 + 命中、有無空格、頻寬、剩餘請求、sin、cos
SLOT_DIM = 2 * FILE_DIM + 1              # 該格檔案 + (目前檔案 − 該格檔案) + 是否空格
OBS_DIM = GLOBAL_DIM + C * SLOT_DIM


class FeatureTracker:
    """自己記錄請求歷史。每個時間步必須依序呼叫一次；env.t == 0 時自動歸零。"""

    def __call__(self, obs, env):
        if env.t == 0:
            self.last = np.full(N, -np.inf)     # 上次被請求的時間
            self.fast = np.zeros(N)             # 衰減計數（看近期）
            self.slow = np.zeros(N)             # 衰減計數（看較長期）
            self.now = np.zeros(N)              # 本時段已被請求次數
        if env.t % M == 0:
            self.now[:] = 0

        history = obs[N + C:N + C + K * N].reshape(K, N)
        age = env.t - self.last
        table = np.stack([history.mean(0) * 5,
                          history[0] * 5,
                          self.now / M * 5,
                          self.fast * 0.25,
                          self.slow * 0.1,
                          np.exp(-age / 20),
                          np.exp(-age / 100)], axis=1)
        table = np.clip(table, 0, 1)

        current = env.request
        ids = env.cache
        used = (ids >= 0)[:, None]
        in_slot = np.where(used, table[ids], 0.0)
        diff = np.where(used, table[current] - in_slot, 1.0)
        slots = np.concatenate([in_slot, diff, ~used], axis=1)
        flags = [float((ids == current).any()), float((ids < 0).any())]
        out = np.concatenate([table[current], flags, obs[-4:], slots.ravel()])

        # 特徵算完才把目前請求記進歷史
        self.fast *= 0.95
        self.slow *= 0.99
        self.fast[current] += 1
        self.slow[current] += 1
        self.now[current] += 1
        self.last[current] = env.t
        return out.astype(np.float32)


class SlotObs(gym.ObservationWrapper):
    """訓練用：把 EdgeCacheEnv 的觀察值換成整理過的特徵。"""

    def __init__(self, env=None):
        super().__init__(env or EdgeCacheEnv())
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (OBS_DIM,), np.float32)
        self.tracker = FeatureTracker()

    def observation(self, obs):
        return self.tracker(obs, self.env.unwrapped)


class SlotScorer(nn.Module):
    """Q(快取動作 i, 頻寬) = 共同基準值 + 第 i 格的分數；i = 0（不放入）另用一個頭。"""

    def __init__(self, hidden):
        super().__init__()

        def mlp(inputs, outputs):
            return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, outputs))

        self.base = mlp(GLOBAL_DIM, 1)
        self.keep = mlp(GLOBAL_DIM, 3)
        self.slot = mlp(GLOBAL_DIM + SLOT_DIM, 3)     # 所有快取格共用

    def forward(self, obs):
        common = obs[:, :GLOBAL_DIM]
        slots = obs[:, GLOBAL_DIM:].reshape(-1, C, SLOT_DIM)
        shared = common.unsqueeze(1).expand(-1, C, -1)
        score = self.slot(torch.cat([shared, slots], dim=2))              # (batch, C, 3)
        score = torch.cat([self.keep(common).unsqueeze(1), score], dim=1)  # (batch, C+1, 3)
        return self.base(common) + score.flatten(1)       # 動作編號 = 快取動作 * 3 + 頻寬


class SlotQNetwork(QNetwork):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.q_net = SlotScorer(self.net_arch[0])


class SlotPolicy(DQNPolicy):
    def make_q_net(self):
        args = self._update_features_extractor(self.net_args, features_extractor=None)
        return SlotQNetwork(**args).to(self.device)


def slot_policy(model_or_path):
    """把改良版模型包成 policy(obs, env)，介面和 train_dqn.dqn_policy 相同。"""
    model = (model_or_path if isinstance(model_or_path, DQN)
             else DQN.load(model_or_path, device="cpu"))
    tracker = FeatureTracker()
    return lambda obs, env: model.predict(tracker(obs, env), deterministic=True)[0]


def frequency_rule():
    """對照用的簡單規則（不學習）：miss 時淘汰衰減計數最低的快取檔案，固定中頻寬。"""
    tracker = FeatureTracker()
    slow = 4                                    # 特徵表裡衰減 0.99 的計數

    def policy(obs, env):
        features = tracker(obs, env)
        hit, has_empty = features[FILE_DIM], features[FILE_DIM + 1]
        slots = features[GLOBAL_DIM:].reshape(C, SLOT_DIM)
        if hit:
            cache_action = 0
        elif has_empty:
            cache_action = int(slots[:, -1].argmax()) + 1
        else:
            cache_action = int(slots[:, slow].argmin()) + 1
        return cache_action * 3 + 1

    return policy
