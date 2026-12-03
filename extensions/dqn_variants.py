"""成員 D：Double DQN、Dueling DQN，並和 C 的 DQN 比較。

SB3 沒有內建 Double / Dueling，所以改寫 CleanRL 的單檔 DQN（cleanrl/dqn.py），
用兩個開關切換：
    --double  ：選下一步動作用主網路、算分數用目標網路，減輕高估
    --dueling ：Q = V(狀態) + A(動作) − mean(A)

為了公平，超參數完全沿用 C 的 FINAL（train_dqn.py），並照 SB3 DQN 的做法用
Huber loss、梯度裁剪 10、每 target_update_interval 步整個複製目標網路。
4 種版本唯一的差別就是 Double / Dueling 兩個開關。
另外也把 C 用 SB3 訓練好的 DQN 一起放進比較表：有 C 的模型檔就重新評估；
沒有模型檔的話，改讀 C 推上 GitHub 的 results/dqn/test_comparison.csv。

在專案根目錄執行：
    python -m extensions.dqn_variants --quick    # 1. 用很少步數確認流程能跑（幾分鐘）
    python -m extensions.dqn_variants            # 2. 4 種版本 × 3 個 seed：訓練、評估、畫圖
    python -m extensions.dqn_variants --report   #    只用已存的模型重做評估和圖
    python -m extensions.dqn_variants --quick --report   # 只重做試跑的評估和圖
    python -m extensions.dqn_variants --pg       # 3.（時間夠再做）SB3 的 PPO、A2C，結果併入比較表

輸出在 results/extensions/variants/；模型 .pt / .zip 不會推上 GitHub。
"""

import argparse
import copy
import random
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from baselines import LFU, LRU, Belady, Random
from env import EdgeCacheEnv
from extensions.common import OUT, average_over_models, run_detailed, summarize, write_table
from plots.hit_curve import EVAL_SEEDS, INK, INK_2, METHOD_COLORS, plt
from train_dqn import (EVAL_FREQ, FINAL, FINAL_SEEDS, FINAL_STEPS, MODELS, VAL_SEEDS,
                       WORKERS, dqn_policy, mean_of, read_csv, run_baseline, style, write_csv)

VAR_OUT = OUT / "variants"
VAR_MODELS = VAR_OUT / "models"

# 名稱: (double, dueling)
VARIANTS = {
    "DQN（自寫）": (False, False),
    "Double DQN": (True, False),
    "Dueling DQN": (False, True),
    "Double + Dueling": (True, True),
}
# 避開 LRU、Belady 參考線用的顏色
COLORS = {"DQN（自寫）": "#8a8984", "Double DQN": "#7fb0e6",
          "Dueling DQN": "#2a78d6", "Double + Dueling": "#123a6b"}
KEYS = ("reward", "hit_rate", "delay", "backhaul",
        "early_low", "early_mid", "early_high", "late_low", "late_mid", "late_high")


# ---------------------------------------------------------------- 網路
class QNet(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden, dueling):
        super().__init__()
        layers, size = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(size, h), nn.ReLU()]
            size = h
        self.body = nn.Sequential(*layers)
        self.dueling = dueling
        if dueling:
            self.value = nn.Linear(size, 1)              # V(s)：這個狀態本身好不好
            self.advantage = nn.Linear(size, n_actions)  # A(s, a)：各動作比平均好多少
        else:
            self.head = nn.Linear(size, n_actions)

    def forward(self, x):
        h = self.body(x)
        if not self.dueling:
            return self.head(h)
        a = self.advantage(h)
        return self.value(h) + a - a.mean(dim=1, keepdim=True)


def make_net(dueling):
    env = EdgeCacheEnv()
    return QNet(env.observation_space.shape[0], env.action_space.n,
                FINAL["policy_kwargs"]["net_arch"], dueling)


def net_policy(q):
    """把 QNet 包成 policy(obs, env)，介面和 train_dqn.dqn_policy 相同。"""
    q.eval()

    def policy(obs, env):
        with torch.no_grad():
            return int(q(torch.as_tensor(obs, dtype=torch.float32)[None]).argmax())
    return policy


def load_policy(name, seed):
    q = make_net(VARIANTS[name][1])
    q.load_state_dict(torch.load(VAR_MODELS / f"{stem(name, seed)}_best.pt", map_location="cpu"))
    return net_policy(q)


def stem(name, seed):
    slug = {"DQN（自寫）": "dqn", "Double DQN": "double", "Dueling DQN": "dueling",
            "Double + Dueling": "double_dueling"}[name]
    return f"{slug}_seed{seed}"


# ---------------------------------------------------------------- Replay buffer
class Replay:
    def __init__(self, size, obs_dim):
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.action = np.zeros(size, np.int64)
        self.reward = np.zeros(size, np.float32)
        self.done = np.zeros(size, np.float32)
        self.size, self.pos, self.full = size, 0, False

    def add(self, obs, action, reward, next_obs, done):
        i = self.pos
        self.obs[i], self.next_obs[i] = obs, next_obs
        self.action[i], self.reward[i], self.done[i] = action, reward, done
        self.pos = (i + 1) % self.size
        self.full = self.full or self.pos == 0

    def sample(self, batch, rng):
        idx = rng.integers(0, self.size if self.full else self.pos, batch)
        return (torch.as_tensor(self.obs[idx]), torch.as_tensor(self.action[idx]),
                torch.as_tensor(self.reward[idx]), torch.as_tensor(self.next_obs[idx]),
                torch.as_tensor(self.done[idx]))


# ---------------------------------------------------------------- 訓練
def train(job):
    """job = (名稱, seed, 訓練步數, 評估間隔)。"""
    name, seed, steps, eval_every = job
    double, dueling = VARIANTS[name]
    p = FINAL
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    env = EdgeCacheEnv()
    env.action_space.seed(seed)
    q = make_net(dueling)
    target = copy.deepcopy(q)
    optimizer = torch.optim.Adam(q.parameters(), lr=p["learning_rate"])
    buffer = Replay(p["buffer_size"], env.observation_space.shape[0])
    explore_steps = p["exploration_fraction"] * steps
    final_eps = p["exploration_final_eps"]

    VAR_MODELS.mkdir(parents=True, exist_ok=True)
    best_path = VAR_MODELS / f"{stem(name, seed)}_best.pt"
    rows, best = [], -np.inf
    returns, episode_return = deque(maxlen=100), 0.0
    obs, _ = env.reset(seed=seed)
    start = time.time()

    for step in range(1, steps + 1):
        eps = max(final_eps, 1.0 + (final_eps - 1.0) * (step - 1) / explore_steps)
        if rng.random() < eps:
            action = int(env.action_space.sample())
        else:
            with torch.no_grad():
                action = int(q(torch.as_tensor(obs)[None]).argmax())
        next_obs, reward, terminated, truncated, _ = env.step(action)
        # 跑滿步數的截斷不是真的結束，所以只有 terminated 才不往後估（和 SB3 一樣）
        buffer.add(obs, action, reward, next_obs, float(terminated))
        episode_return += reward
        obs = next_obs
        if terminated or truncated:
            returns.append(episode_return)
            episode_return = 0.0
            obs, _ = env.reset()

        if step > p["learning_starts"] and step % p["train_freq"] == 0:
            s, a, r, s2, d = buffer.sample(p["batch_size"], rng)
            with torch.no_grad():
                next_target = target(s2)
                if double:
                    best_next = q(s2).argmax(dim=1, keepdim=True)          # 主網路選動作
                    next_q = next_target.gather(1, best_next).squeeze(1)  # 目標網路算分數
                else:
                    next_q = next_target.max(dim=1).values
                y = r + p["gamma"] * (1.0 - d) * next_q
            pred = q(s).gather(1, a[:, None]).squeeze(1)
            loss = F.smooth_l1_loss(pred, y)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q.parameters(), 10.0)
            optimizer.step()

        if step % p["target_update_interval"] == 0:
            target.load_state_dict(q.state_dict())

        if step % eval_every == 0:
            val = run_detailed(net_policy(q), VAL_SEEDS)
            q.train()
            row = dict(step=step,
                       train_reward=float(np.mean(returns)) if returns else float("nan"),
                       val_reward=mean_of(val, "reward"),
                       val_hit_rate=mean_of(val, "hit_rate"),
                       epsilon=eps)
            rows.append(row)
            if row["val_reward"] > best:
                best = row["val_reward"]
                torch.save(q.state_dict(), best_path)

    write_csv(VAR_OUT / "curves" / f"{stem(name, seed)}.csv", rows)
    minutes = (time.time() - start) / 60
    print(f"完成 {name} seed={seed}（{minutes:.1f} 分鐘，最佳驗證 reward {best:.1f}）", flush=True)


def train_pg(job):
    """（延伸）SB3 的 PPO / A2C，用預設超參數。job = (演算法名稱, seed, 步數)。"""
    from stable_baselines3 import A2C, PPO
    from stable_baselines3.common.monitor import Monitor
    algo, seed, steps = job
    torch.set_num_threads(1)
    cls = {"PPO": PPO, "A2C": A2C}[algo]
    model = cls("MlpPolicy", Monitor(EdgeCacheEnv()), seed=seed, device="cpu",
                policy_kwargs=dict(net_arch=FINAL["policy_kwargs"]["net_arch"]))
    start = time.time()
    model.learn(steps)
    VAR_MODELS.mkdir(parents=True, exist_ok=True)
    model.save(VAR_MODELS / f"{algo.lower()}_seed{seed}.zip")
    print(f"完成 {algo} seed={seed}（{(time.time() - start) / 60:.1f} 分鐘）", flush=True)


def pg_policy(algo, seed):
    from stable_baselines3 import A2C, PPO
    model = {"PPO": PPO, "A2C": A2C}[algo].load(VAR_MODELS / f"{algo.lower()}_seed{seed}.zip",
                                                device="cpu")
    return lambda obs, env: model.predict(obs, deterministic=True)[0]


def run_parallel(fn, jobs):
    with ProcessPoolExecutor(WORKERS) as pool:
        list(pool.map(fn, jobs))


# ---------------------------------------------------------------- 評估與圖表
def report(seeds):
    results = {}
    for name in VARIANTS:
        if all((VAR_MODELS / f"{stem(name, s)}_best.pt").exists() for s in seeds):
            results[name] = average_over_models(
                [run_detailed(load_policy(name, s), EVAL_SEEDS) for s in seeds])
    if all((MODELS / f"final_seed{s}_best.zip").exists() for s in FINAL_SEEDS):
        results["DQN（C，SB3）"] = average_over_models(
            [run_detailed(dqn_policy(MODELS / f"final_seed{s}_best.zip"), EVAL_SEEDS)
             for s in FINAL_SEEDS])
    for algo in ("PPO", "A2C"):
        if all((VAR_MODELS / f"{algo.lower()}_seed{s}.zip").exists() for s in seeds):
            results[algo] = average_over_models(
                [run_detailed(pg_policy(algo, s), EVAL_SEEDS) for s in seeds])
    for label, cls in (("LRU", LRU), ("LFU", LFU), ("隨機", Random), ("Belady（上限）", Belady)):
        results[label] = run_baseline(cls, EVAL_SEEDS)[0]

    table = summarize(results, KEYS)
    if "DQN（C，SB3）" not in results:
        row = c_dqn_from_csv()
        if row:
            table.insert(len(VARIANTS), row)
        else:
            print("\n注意：找不到 C 的 DQN 模型檔，也找不到 results/dqn/test_comparison.csv，"
                  "比較表裡沒有 C 的 DQN。請 git pull 取得 C 的結果，或請 C 傳模型檔。")
    write_table(VAR_OUT / "variants_comparison.csv", table)
    print(f"\n測試序列：seed {EVAL_SEEDS[0]}~{EVAL_SEEDS[-1]}（每個方法 = 訓練 seed {list(seeds)} 的平均）")
    print(f"{'方法':<16}{'總 reward':>11}{'命中率':>9}{'平均延遲(s)':>13}{'回程(MB)':>11}{'後半選高頻寬':>12}")
    for r in table:
        late_high = (f"{r['late_high_mean']:.0%}" if "late_high_mean" in r
                     else "—" if r["method"].startswith("DQN") else "固定中")
        print(f"{r['method']:<16}{r['reward_mean']:>11.1f}{r['hit_rate_mean']:>9.1%}"
              f"{r['delay_mean']:>13.3f}{r['backhaul_mean']:>11.0f}{late_high:>12}")
    plot_curves(seeds)


def c_dqn_from_csv():
    """沒有 C 的模型檔時，改讀 C 推上 GitHub 的 results/dqn/test_comparison.csv。
    C 和這裡用同一組測試 seed（EVAL_SEEDS）、同一個 reward，所以數字可以直接比。"""
    path = MODELS.parent / "test_comparison.csv"
    if not path.exists():
        return None
    for r in read_csv(path):
        if r["method"] == "DQN":
            row = dict(method="DQN（C，SB3）")
            for k in ("reward", "hit_rate", "delay", "backhaul"):
                for stat in ("mean", "std"):
                    if f"{k}_{stat}" in r:
                        row[f"{k}_{stat}"] = round(float(r[f"{k}_{stat}"]), 4)
            return row
    return None


def plot_curves(seeds):
    """4 種版本的驗證曲線（訓練 seed 平均，陰影為最小到最大值）。"""
    refs = {label: run_baseline(cls, VAL_SEEDS)[0] for label, cls in
            (("Belady（上限）", Belady), ("LRU", LRU), ("LFU", LFU), ("隨機", Random))}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    panels = [("val_reward", "reward", "驗證 reward（越高越好）", 1),
              ("val_hit_rate", "hit_rate", "驗證命中率（%）", 100)]
    for ax, (column, key, title, scale) in zip(axes, panels):
        for name in VARIANTS:
            paths = [VAR_OUT / "curves" / f"{stem(name, s)}.csv" for s in seeds]
            if not all(path.exists() for path in paths):
                continue
            runs = [read_csv(path) for path in paths]
            steps = [int(r["step"]) / 1000 for r in runs[0]]
            values = np.array([[float(r[column]) for r in run] for run in runs]) * scale
            ax.fill_between(steps, values.min(0), values.max(0), color=COLORS[name], alpha=0.12, lw=0)
            ax.plot(steps, values.mean(0), color=COLORS[name], lw=2, label=name)
        for label, rows in refs.items():
            ax.axhline(mean_of(rows, key) * scale, color=METHOD_COLORS.get(label, "#8a8984"),
                       lw=1.2, ls=(0, (4, 3)) if label != "隨機" else (0, (1, 2)), label=label)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlabel("訓練步數（千步）", color=INK_2)
        style(ax)
    # 圖例放在兩張圖下方，避免蓋到曲線
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=8, loc="lower center",
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(VAR_OUT / "learning_curves.png", dpi=160, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 主程式
def main():
    parser = argparse.ArgumentParser(description="Double / Dueling DQN（成員 D）")
    parser.add_argument("--quick", action="store_true", help="少量步數試跑，確認流程（可搭配 --report）")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--report", action="store_true", help="只重做評估和圖表")
    group.add_argument("--pg", action="store_true", help="（延伸）訓練 PPO、A2C 後重做比較")
    parser.add_argument("--steps", type=int, default=FINAL_STEPS, help=f"訓練步數，預設 {FINAL_STEPS:,}")
    args = parser.parse_args()

    if args.quick:
        steps, seeds = 20_000, [0]
    else:
        steps, seeds = args.steps, FINAL_SEEDS
    eval_every = min(EVAL_FREQ, steps // 5)

    if args.pg:
        run_parallel(train_pg, [(algo, s, steps) for algo in ("PPO", "A2C") for s in seeds])
    elif not args.report:
        run_parallel(train, [(name, s, steps, eval_every) for name in VARIANTS for s in seeds])
    report(seeds)


if __name__ == "__main__":
    main()
