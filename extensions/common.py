"""成員 D：延伸實驗共用的小工具。只讀取別人的程式，不修改 env/、config.py。

- WeightedReward：把 reward 換成指定的權重 w_d : w_b（消融實驗用）
- check_reward_formula：確認這裡的 reward 公式和環境一致
- run_detailed：評估一個 policy，除了 reward、命中率、延遲、回程流量，
  還統計「時段前半 / 後半」各選了幾次低、中、高頻寬，用來看 agent 有沒有替後面的請求留頻寬
"""

from pathlib import Path

import gymnasium as gym
import numpy as np

import config as cfg
from env import EPISODE_LEN, EdgeCacheEnv

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "extensions"
M = cfg.REQUESTS_PER_SLOT
LEVEL_NAMES = ("low", "mid", "high")


def step_reward(info, env, w_delay, w_backhaul):
    """和環境相同的 reward 公式，只是權重可以換。env 要用 unwrapped 的 EdgeCacheEnv。"""
    return -(w_delay * info["delay"] / env.d_ref + w_backhaul * info["backhaul_bytes"] / env.s_max)


class WeightedReward(gym.Wrapper):
    """不改環境，只把 step() 回傳的 reward 換成新的權重。"""

    def __init__(self, env, w_delay, w_backhaul):
        super().__init__(env)
        self.w_delay, self.w_backhaul = w_delay, w_backhaul

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        reward = step_reward(info, self.env.unwrapped, self.w_delay, self.w_backhaul)
        return obs, reward, terminated, truncated, info


def check_reward_formula(steps=2000):
    """在預設權重下，這裡算的 reward 必須和環境自己的一樣，否則消融實驗的數字沒有意義。"""
    env = EdgeCacheEnv()
    env.reset(seed=0)
    env.action_space.seed(0)
    for _ in range(steps):
        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        mine = step_reward(info, env, cfg.W_DELAY, cfg.W_BACKHAUL)
        if not np.isclose(reward, mine, rtol=1e-4, atol=1e-6):
            raise RuntimeError(
                f"reward 公式和環境不一致：環境給 {reward:.6f}，extensions/common.py 算出 {mine:.6f}。"
                "請對照 env/ 裡的 reward 公式，修改 step_reward()。")
        if terminated or truncated:
            env.reset()


def run_detailed(policy, seeds, w_delay=cfg.W_DELAY, w_backhaul=cfg.W_BACKHAUL):
    """policy(obs, env) -> action。每個 seed 跑一個 episode，回傳各 seed 的指標。"""
    env = EdgeCacheEnv()
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        total = hits = delay = backhaul = 0.0
        levels = np.zeros((2, 3))                      # [時段前半 / 後半, 低 / 中 / 高]
        for _ in range(EPISODE_LEN):
            late = int(env.t % M >= M // 2)
            action = int(policy(obs, env))
            obs, _, _, _, info = env.step(action)
            levels[late, action % 3] += 1              # 動作編號 = 快取動作 * 3 + 頻寬等級
            total += step_reward(info, env, w_delay, w_backhaul)
            hits += info["hit"]
            delay += info["delay"]
            backhaul += info["backhaul_bytes"]
        share = levels / levels.sum(axis=1, keepdims=True)
        row = dict(seed=seed, reward=total, hit_rate=hits / EPISODE_LEN,
                   delay=delay / EPISODE_LEN, backhaul=backhaul)
        for i, part in enumerate(("early", "late")):
            for j, name in enumerate(LEVEL_NAMES):
                row[f"{part}_{name}"] = share[i, j]
        rows.append(row)
    return rows


def average_over_models(per_model):
    """多個訓練 seed 的模型在同一組測試 seed 上的結果 → 每個測試 seed 取平均。"""
    keys = [k for k in per_model[0][0] if k != "seed"]
    return [dict(seed=per_model[0][i]["seed"],
                 **{k: float(np.mean([m[i][k] for m in per_model])) for k in keys})
            for i in range(len(per_model[0]))]


def write_table(path, rows):
    """寫 CSV；每列的欄位可以不同（例如 baseline 沒有頻寬等級的欄位），缺的留空。"""
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(results, keys):
    """{方法: [每個測試 seed 的 row]} → 表格（平均 ± 標準差）。"""
    table = []
    for name, rows in results.items():
        row = dict(method=name)
        for k in keys:
            values = [r[k] for r in rows if k in r]
            if values:
                row[f"{k}_mean"] = round(float(np.mean(values)), 4)
                row[f"{k}_std"] = round(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, 4)
        table.append(row)
    return table
