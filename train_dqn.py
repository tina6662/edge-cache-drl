"""成員 C：用 Stable-Baselines3 訓練 DQN。

請在專案根目錄執行：
    python train_dqn.py --fake     # 1. 先在假環境上確認訓練流程能跑通
    python train_dqn.py --tune     # 2. 超參數實驗（一次只改一項）
    python train_dqn.py            # 3. 用 FINAL 設定訓練、評估、畫 learning curve
    python train_dqn.py --report   # 不重新訓練，只用已存的模型重做評估和圖
    python train_dqn.py --slot     # 4. 改良版（元件在 dqn_slot.py）：訓練、評估、和原本版本比較
    python train_dqn.py --slot --report

輸出在 results/dqn/（原本版本）和 results/dqn_slot/（改良版）；模型 .zip 不會推上 GitHub。

其他人要用訓練好的模型：
    from train_dqn import dqn_policy
    hits = collect_hits(dqn_policy("results/dqn/models/final_seed0_best.zip"))
    # 改良版模型要改用 dqn_slot.slot_policy(模型路徑)
"""

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

import config as cfg
from baselines import LFU, LRU, Belady, Random, evaluate
from dqn_slot import SlotObs, SlotPolicy, frequency_rule, slot_policy
from env import EPISODE_LEN, EdgeCacheEnv
from plots.hit_curve import (EVAL_SEEDS, GRID, INK, INK_2, METHOD_COLORS,
                             collect_hits, plot_hit_curves, plt)

OUT = Path(__file__).resolve().parent / "results" / "dqn"
MODELS = OUT / "models"
SLOT_OUT = OUT.parent / "dqn_slot"

# 選超參數和挑最佳模型只用 VAL_SEEDS；EVAL_SEEDS（2026~2035，全組共用）只用來做最後測試
VAL_SEEDS = list(range(1000, 1005))
EVAL_FREQ = 20_000          # 每幾步在 VAL_SEEDS 上評估一次
WORKERS = 4                 # 同時訓練幾個模型（建議不超過 CPU 實體核心數）

# 超參數實驗的起點
BASE = dict(
    learning_rate=1e-4,
    buffer_size=100_000,
    exploration_fraction=0.3,      # ε 在前 30% 的步數從 1.0 線性降到 exploration_final_eps
    exploration_final_eps=0.05,
    gamma=0.99,
    batch_size=64,
    learning_starts=5_000,
    train_freq=4,
    target_update_interval=2_000,
    policy_kwargs=dict(net_arch=[64, 64]),
)
TUNE_STEPS = 400_000

# 一次只改一項，其他維持 BASE
TUNING = {
    "base": {},
    "lr=5e-4": dict(learning_rate=5e-4),
    "lr=2e-5": dict(learning_rate=2e-5),
    "buffer=10k": dict(buffer_size=10_000),
    "buffer=300k": dict(buffer_size=300_000),
    "eps_frac=0.1": dict(exploration_fraction=0.1),
    "eps_frac=0.6": dict(exploration_fraction=0.6),
    "gamma=0.9": dict(gamma=0.9),
    "gamma=0.5": dict(gamma=0.5),
    "net=256x256": dict(policy_kwargs=dict(net_arch=[256, 256])),
}

# 最後使用的設定。依 results/dqn/tuning.csv 的 last_val_reward（最後 5 次驗證平均）挑選：
# 只有「網路改成 256×256」有明顯進步；其他項目和 BASE 差不多或更差，所以維持 BASE。
FINAL = {**BASE, "policy_kwargs": dict(net_arch=[256, 256])}
FINAL_STEPS = 1_000_000
FINAL_SEEDS = [0, 1, 2]

# 改良版：試跑（驗證序列）選出 γ=0.99。共用權重的小網路寬度 64，learning rate 5e-4
SLOT_FINAL = {**BASE, "learning_rate": 5e-4, "policy_kwargs": dict(net_arch=[64, 64])}


def variant_setup(variant):
    """回傳 (輸出資料夾, 訓練環境, 網路, 把模型包成 policy 的函式)。"""
    if variant == "slot":
        return SLOT_OUT, SlotObs, SlotPolicy, slot_policy
    return OUT, EdgeCacheEnv, "MlpPolicy", dqn_policy


# ---------------------------------------------------------------- 假環境
class FakeEnv(gym.Env):
    """格式和 EdgeCacheEnv 相同、內容是亂數的假環境，只用來測訓練流程。"""

    def __init__(self):
        real = EdgeCacheEnv()
        self.observation_space = real.observation_space
        self.action_space = real.action_space

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        return self._obs(), float(-self.np_random.random()), False, self.t >= EPISODE_LEN, {}

    def _obs(self):
        return self.np_random.uniform(-1, 1, self.observation_space.shape).astype(np.float32)


# ---------------------------------------------------------------- 評估
def run_episodes(policy, seeds):
    """policy(obs, env) -> action。每個 seed 跑一個 episode，回傳各 seed 的指標。"""
    env = EdgeCacheEnv()
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        total = hits = delay = backhaul = 0.0
        for _ in range(EPISODE_LEN):
            obs, reward, _, _, info = env.step(int(policy(obs, env)))
            total += reward
            hits += info["hit"]
            delay += info["delay"]
            backhaul += info["backhaul_bytes"]
        rows.append(dict(seed=seed, reward=total, hit_rate=hits / EPISODE_LEN,
                         delay=delay / EPISODE_LEN, backhaul=backhaul))
    return rows


def run_baseline(cls, seeds):
    """用 B 的 evaluate() 跑 baseline，再用和環境相同的公式補算 reward。"""
    env = EdgeCacheEnv()
    rows, hits = [], []
    for seed in seeds:
        r = evaluate(cls(seed=seed), env, seed=seed)
        reward = sum(-(cfg.W_DELAY * x["delay_s"] / env.d_ref
                       + cfg.W_BACKHAUL * x["backhaul_mb"] / env.s_max)
                     for x in r["request_details"])
        rows.append(dict(seed=seed, reward=reward, hit_rate=r["hit_rate"],
                         delay=r["average_delay_s"], backhaul=r["backhaul_traffic_mb"]))
        hits.append([x["hit"] for x in r["request_details"]])
    return rows, np.array(hits)


def mean_of(rows, key):
    return float(np.mean([r[key] for r in rows]))


def dqn_policy(model_or_path):
    """把 SB3 模型包成 policy(obs, env)，給 collect_hits() 之類的函式使用。"""
    model = (DQN.load(model_or_path, device="cpu")
             if isinstance(model_or_path, (str, Path)) else model_or_path)
    return lambda obs, env: model.predict(obs, deterministic=True)[0]


# ---------------------------------------------------------------- 訓練
class CurveCallback(BaseCallback):
    """定期記錄 learning curve，並保留驗證 reward 最高的模型。"""

    def __init__(self, best_path, wrap):
        super().__init__()
        self.best_path = best_path
        self.wrap = wrap                # dqn_policy 或 slot_policy
        self.best = -np.inf
        self.rows = []

    def _on_step(self):
        if self.num_timesteps % EVAL_FREQ == 0:
            val = run_episodes(self.wrap(self.model), VAL_SEEDS)
            recent = [e["r"] for e in self.model.ep_info_buffer]
            row = dict(step=self.num_timesteps,
                       train_reward=float(np.mean(recent)),     # 最近 100 個訓練 episode（含 ε 探索）
                       val_reward=mean_of(val, "reward"),       # 不探索的 greedy 表現
                       val_hit_rate=mean_of(val, "hit_rate"),
                       epsilon=self.model.exploration_rate)
            self.rows.append(row)
            if row["val_reward"] > self.best:
                self.best = row["val_reward"]
                self.model.save(self.best_path)
        return True


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def train(job):
    """job = (名稱, 超參數, 訓練步數, seed[, "slot"])。"""
    name, params, steps, seed, *variant = job
    out, make_env, network, wrap = variant_setup(variant[0] if variant else "dqn")
    torch.set_num_threads(1)
    models = out / "models"
    models.mkdir(parents=True, exist_ok=True)
    stem = f"{name.replace('=', '_')}_seed{seed}"
    model = DQN(network, Monitor(make_env()), seed=seed, device="cpu", **params)
    callback = CurveCallback(models / f"{stem}_best.zip", wrap)
    start = time.time()
    model.learn(steps, callback=callback)
    minutes = (time.time() - start) / 60
    model.save(models / f"{stem}_last.zip")
    write_csv(out / "curves" / f"{stem}.csv", callback.rows)
    last = callback.rows[-5:]       # 最後 5 次評估的平均，比單一最高點穩定
    print(f"完成 {name} seed={seed}（{minutes:.1f} 分鐘，最佳驗證 reward {callback.best:.1f}）", flush=True)
    return dict(name=name, seed=seed, steps=steps,
                best_val_reward=round(callback.best, 1),
                last_val_reward=round(mean_of(last, "val_reward"), 1),
                last_val_hit_rate=round(mean_of(last, "val_hit_rate"), 4),
                minutes=round(minutes, 1))


def train_many(jobs):
    with ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(train, jobs))


# ---------------------------------------------------------------- 圖表
def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)


def plot_learning_curve():
    """多個訓練 seed 的平均，陰影是最小值到最大值。"""
    runs = [read_csv(OUT / "curves" / f"final_seed{s}.csv") for s in FINAL_SEEDS]
    steps = np.array([int(r["step"]) for r in runs[0]]) / 1000
    refs = {label: mean_of(run_baseline(cls, VAL_SEEDS)[0], "reward")
            for label, cls in (("LRU", LRU), ("LFU", LFU), ("Belady（上限）", Belady))}
    refs["隨機"] = mean_of(run_baseline(Random, VAL_SEEDS)[0], "reward")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    panels = [("train_reward", "訓練中的 episode reward（含 ε 探索）"),
              ("val_reward", "驗證 reward（不探索，5 個固定 seed）")]
    for ax, (key, title) in zip(axes, panels):
        values = np.array([[float(r[key]) for r in run] for run in runs])
        color = METHOD_COLORS["DQN"]
        ax.fill_between(steps, values.min(0), values.max(0), color=color, alpha=0.15, lw=0)
        ax.plot(steps, values.mean(0), color=color, lw=2, label="DQN")
        if key == "val_reward":
            for label, ref in refs.items():
                ax.axhline(ref, color=METHOD_COLORS[label], lw=1.3, ls=(0, (4, 3)), label=label)
            ax.legend(frameon=False, fontsize=9, ncol=3, loc="lower right")
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlabel("訓練步數（千步）", color=INK_2)
        ax.set_ylabel("每個 episode 的總 reward（越高越好）", color=INK_2)
        style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curve.png", dpi=160, facecolor="white")
    plt.close(fig)


def plot_tuning():
    """每組超參數畫一格，看一次只改一項時的差異。"""
    groups = [("Learning rate", ["lr=2e-5", "base", "lr=5e-4"], ["2e-5", "1e-4", "5e-4"]),
              ("Replay buffer size", ["buffer=10k", "base", "buffer=300k"], ["10k", "100k", "300k"]),
              ("ε 衰減比例", ["eps_frac=0.1", "base", "eps_frac=0.6"], ["0.1", "0.3", "0.6"]),
              ("Discount γ", ["gamma=0.5", "gamma=0.9", "base"], ["0.5", "0.9", "0.99"]),
              ("網路大小", ["base", "net=256x256"], ["64×64", "256×256"])]
    shades = ["#9cc3ee", "#2a78d6", "#123a6b"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), sharex=True, sharey=True)
    for ax, (title, names, labels) in zip(axes.flat, groups):
        for name, label, color in zip(names, labels, shades):
            rows = read_csv(OUT / "curves" / f"{name.replace('=', '_')}_seed0.csv")
            ax.plot([int(r["step"]) / 1000 for r in rows], [float(r["val_reward"]) for r in rows],
                    color=color, lw=1.8, label=label)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.legend(frameon=False, fontsize=9, ncol=3, loc="lower right")
        style(ax)
    axes.flat[-1].set_visible(False)
    for ax in (axes[1, 0], axes[1, 1], axes[0, 2]):
        ax.tick_params(labelbottom=True)
        ax.set_xlabel("訓練步數（千步）", color=INK_2)
    for ax in axes[:, 0]:
        ax.set_ylabel("驗證 reward", color=INK_2)
    fig.tight_layout()
    fig.savefig(OUT / "tuning.png", dpi=160, facecolor="white")
    plt.close(fig)


def evaluate_models(variant):
    """3 個訓練 seed 的最佳模型：回傳（各模型指標, 每個測試 seed 的三模型平均, 平均命中）。"""
    out, _, _, wrap = variant_setup(variant)
    per_model, hits = [], []
    for s in FINAL_SEEDS:
        policy = wrap(out / "models" / f"final_seed{s}_best.zip")
        per_model.append(run_episodes(policy, EVAL_SEEDS))
        hits.append(collect_hits(policy))
    mean_rows = [{k: float(np.mean([m[i][k] for m in per_model])) for k in per_model[0][0]}
                 for i in range(len(EVAL_SEEDS))]
    return per_model, mean_rows, np.mean(hits, axis=0)


def save_tables(out, results, per_model, params):
    table = [dict(method=name, **{f"{k}_{stat}": round(float(fn([r[k] for r in rows])), 4)
                                  for k in ("reward", "hit_rate", "delay", "backhaul")
                                  for stat, fn in (("mean", np.mean), ("std", lambda v: np.std(v, ddof=1)))})
             for name, rows in results.items()]
    write_csv(out / "test_comparison.csv", table)
    write_csv(out / "test_per_model.csv",
              [dict(train_seed=s, **{k: round(mean_of(rows, k), 4)
                                     for k in ("reward", "hit_rate", "delay", "backhaul")})
               for s, rows in zip(FINAL_SEEDS, per_model)])
    write_csv(out / "hyperparameters.csv",
              [dict(parameter=k, value=str(v)) for k, v in
               dict(params, total_timesteps=FINAL_STEPS, training_seeds=FINAL_SEEDS).items()])
    print(f"\n測試序列：seed {EVAL_SEEDS[0]}~{EVAL_SEEDS[-1]}")
    print(f"{'方法':<12}{'總 reward':>12}{'命中率':>10}{'平均延遲(s)':>14}{'回程(MB)':>12}")
    for r in table:
        print(f"{r['method']:<12}{r['reward_mean']:>12.1f}{r['hit_rate_mean']:>10.1%}"
              f"{r['delay_mean']:>14.3f}{r['backhaul_mean']:>12.0f}")


def report():
    """在共用測試序列（EVAL_SEEDS）上比較 DQN 和 baseline，並輸出所有圖表。"""
    results, hits = {}, {}
    # DQN = 3 個訓練 seed 在每個測試 seed 上的平均
    per_model, results["DQN"], hits["DQN"] = evaluate_models("dqn")
    for label, cls in (("LRU", LRU), ("LFU", LFU), ("隨機", Random), ("Belady（上限）", Belady)):
        results[label], hits[label] = run_baseline(cls, EVAL_SEEDS)
    save_tables(OUT, results, per_model, FINAL)
    plot_learning_curve()
    # 曲線圖只放 4 條（隨機的數字在 test_comparison.csv），超過 4 條圖例會蓋到標題
    plot_hit_curves({k: v for k, v in hits.items() if k != "隨機"}, path=OUT / "hit_curve.png")
    if all((OUT / "curves" / f"{n.replace('=', '_')}_seed0.csv").exists() for n in TUNING):
        plot_tuning()


def plot_improvement():
    """改良版和原本版本的驗證曲線（3 個訓練 seed 平均，陰影為最小到最大值）。"""
    baselines = {label: run_baseline(cls, VAL_SEEDS)[0]
                 for label, cls in (("LRU", LRU), ("Belady（上限）", Belady))}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    panels = [("val_reward", "reward", "驗證 reward（越高越好）", 1),
              ("val_hit_rate", "hit_rate", "驗證命中率（%）", 100)]
    for ax, (column, key, title, scale) in zip(axes, panels):
        for label, out, color in (("改良版 DQN", SLOT_OUT, METHOD_COLORS["DQN"]),
                                  ("原本 DQN", OUT, "#8a8984")):
            paths = [out / "curves" / f"final_seed{s}.csv" for s in FINAL_SEEDS]
            if not all(path.exists() for path in paths):
                continue
            runs = [read_csv(path) for path in paths]
            steps = [int(r["step"]) / 1000 for r in runs[0]]
            values = np.array([[float(r[column]) for r in run] for run in runs]) * scale
            ax.fill_between(steps, values.min(0), values.max(0), color=color, alpha=0.15, lw=0)
            ax.plot(steps, values.mean(0), color=color, lw=2, label=label)
        for label, rows in baselines.items():
            ax.axhline(mean_of(rows, key) * scale, color=METHOD_COLORS[label], lw=1.3,
                       ls=(0, (4, 3)), label=label)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlabel("訓練步數（千步）", color=INK_2)
        # 兩格的空白處不同，圖例分開放，避免蓋到曲線
        where = dict(loc="lower right") if key == "reward" else dict(loc="center right",
                                                                     bbox_to_anchor=(1, 0.74))
        ax.legend(frameon=False, fontsize=9, ncol=2, **where)
        style(ax)
    fig.tight_layout()
    fig.savefig(SLOT_OUT / "learning_curve.png", dpi=160, facecolor="white")
    plt.close(fig)


def report_slot():
    """改良版和原本 DQN、baseline、簡單頻率規則在共用測試序列上的比較。"""
    results, hits = {}, {}
    per_model, results["改良版 DQN"], hits["改良版 DQN"] = evaluate_models("slot")
    if all((MODELS / f"final_seed{s}_best.zip").exists() for s in FINAL_SEEDS):
        _, results["原本 DQN"], hits["原本 DQN"] = evaluate_models("dqn")
    for label, cls in (("LRU", LRU), ("LFU", LFU), ("隨機", Random), ("Belady（上限）", Belady)):
        results[label], hits[label] = run_baseline(cls, EVAL_SEEDS)
    results["簡單頻率規則"] = run_episodes(frequency_rule(), EVAL_SEEDS)
    save_tables(SLOT_OUT, results, per_model, SLOT_FINAL)
    plot_improvement()
    METHOD_COLORS.update({"改良版 DQN": METHOD_COLORS["DQN"], "原本 DQN": "#8a8984"})
    plot_hit_curves({k: hits[k] for k in ("改良版 DQN", "原本 DQN", "LRU", "Belady（上限）") if k in hits},
                    path=SLOT_OUT / "hit_curve.png")


def main():
    parser = argparse.ArgumentParser(description="DQN 訓練（成員 C）")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fake", action="store_true", help="在假環境上測試訓練流程")
    group.add_argument("--tune", action="store_true", help="超參數實驗")
    group.add_argument("--report", action="store_true", help="只重做評估和圖表")
    parser.add_argument("--slot", action="store_true", help="改良版（可搭配 --report）")
    args = parser.parse_args()
    if args.slot and (args.fake or args.tune):
        parser.error("--slot 只能單獨使用或搭配 --report")

    if args.slot:
        if not args.report:
            train_many([("final", SLOT_FINAL, FINAL_STEPS, s, "slot") for s in FINAL_SEEDS])
        report_slot()
    elif args.fake:
        env = FakeEnv()
        check_env(env)
        model = DQN("MlpPolicy", env, seed=0, device="cpu", **BASE)
        model.learn(10_000)
        action, _ = model.predict(env.reset(seed=0)[0], deterministic=True)
        print(f"假環境流程通過：訓練 {model.num_timesteps} 步，可輸出動作 {int(action)}")
    elif args.tune:
        rows = train_many([(name, {**BASE, **change}, TUNE_STEPS, 0) for name, change in TUNING.items()])
        write_csv(OUT / "tuning.csv", rows)
        plot_tuning()
        for r in sorted(rows, key=lambda r: -r["last_val_reward"]):
            print(r)
    else:
        if not args.report:
            train_many([("final", FINAL, FINAL_STEPS, s) for s in FINAL_SEEDS])
        report()


if __name__ == "__main__":
    main()
