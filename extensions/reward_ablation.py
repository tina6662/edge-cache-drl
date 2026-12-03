"""成員 D：Reward 權重消融實驗。

只改 reward 的權重 w_d : w_b，其他（環境、演算法、超參數）全部固定，看 agent 的行為怎麼變。
- 演算法：C 調好的 SB3 DQN（train_dqn.FINAL）
- 權重：1:0（只看延遲）、0:1（只看回程流量）、1:1（預設）、2:1
- 不改 env/：用 extensions.common.WeightedReward 包一層，把 reward 換成新權重
  （開跑前會先檢查：預設權重下算出的 reward 必須和環境完全一樣）

在專案根目錄執行：
    python -m extensions.reward_ablation --quick    # 少量步數試跑（幾分鐘）
    python -m extensions.reward_ablation            # 4 種權重 × 3 個 seed：訓練、評估、畫圖
    python -m extensions.reward_ablation --report   # 只用已存的模型重做評估和圖
    python -m extensions.reward_ablation --quick --report   # 只重做試跑的評估和圖

輸出在 results/extensions/ablation/：
    ablation_table.csv   各權重的命中率、平均延遲、回程流量、頻寬等級比例
    ablation.png         左：延遲 vs. 回程流量（取捨圖）；右：時段前半 / 後半選低中高頻寬的比例
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from baselines import LFU, LRU, Belady
from env import EdgeCacheEnv
from extensions.common import (OUT, WeightedReward, average_over_models, check_reward_formula,
                               run_detailed, summarize, write_table)
from plots.hit_curve import EVAL_SEEDS, INK, INK_2, METHOD_COLORS, plt
from train_dqn import (EVAL_FREQ, FINAL, FINAL_SEEDS, TUNE_STEPS, VAL_SEEDS, WORKERS,
                       dqn_policy, mean_of, run_baseline, style, write_csv)

ABL_OUT = OUT / "ablation"
ABL_MODELS = ABL_OUT / "models"

WEIGHTS = {"1:0": (1.0, 0.0), "0:1": (0.0, 1.0), "1:1": (1.0, 1.0), "2:1": (2.0, 1.0)}
LABELS = {"1:0": "1:0 只看延遲", "0:1": "0:1 只看回程", "1:1": "1:1 預設", "2:1": "2:1 偏重延遲"}
SHADES = {"1:0": "#123a6b", "2:1": "#2a78d6", "1:1": "#7fb0e6", "0:1": "#d97a2b"}
KEYS = ("reward", "hit_rate", "delay", "backhaul",
        "early_low", "early_mid", "early_high", "late_low", "late_mid", "late_high")


def slug(name):
    return "w" + name.replace(":", "-")


class ValCallback(BaseCallback):
    """定期在驗證 seed 上評估（用這組權重算 reward），保留最好的模型。"""

    def __init__(self, weights, best_path, eval_every):
        super().__init__()
        self.weights, self.best_path, self.eval_every = weights, best_path, eval_every
        self.best, self.rows = -np.inf, []

    def _on_step(self):
        if self.num_timesteps % self.eval_every == 0:
            val = run_detailed(dqn_policy(self.model), VAL_SEEDS, *self.weights)
            row = dict(step=self.num_timesteps, val_reward=mean_of(val, "reward"),
                       val_hit_rate=mean_of(val, "hit_rate"), val_delay=mean_of(val, "delay"),
                       val_backhaul=mean_of(val, "backhaul"))
            self.rows.append(row)
            if row["val_reward"] > self.best:
                self.best = row["val_reward"]
                self.model.save(self.best_path)
        return True


def train(job):
    """job = (權重名稱, seed, 步數, 評估間隔)。"""
    name, seed, steps, eval_every = job
    torch.set_num_threads(1)
    ABL_MODELS.mkdir(parents=True, exist_ok=True)
    env = Monitor(WeightedReward(EdgeCacheEnv(), *WEIGHTS[name]))
    model = DQN("MlpPolicy", env, seed=seed, device="cpu", **FINAL)
    callback = ValCallback(WEIGHTS[name], ABL_MODELS / f"{slug(name)}_seed{seed}_best.zip", eval_every)
    start = time.time()
    model.learn(steps, callback=callback)
    write_csv(ABL_OUT / "curves" / f"{slug(name)}_seed{seed}.csv", callback.rows)
    print(f"完成 w_d:w_b = {name} seed={seed}（{(time.time() - start) / 60:.1f} 分鐘）", flush=True)


def report(seeds):
    results = {}
    for name in WEIGHTS:
        paths = [ABL_MODELS / f"{slug(name)}_seed{s}_best.zip" for s in seeds]
        if all(p.exists() for p in paths):
            results[name] = average_over_models(
                [run_detailed(dqn_policy(p), EVAL_SEEDS, *WEIGHTS[name]) for p in paths])
    baselines = {label: run_baseline(cls, EVAL_SEEDS)[0]
                 for label, cls in (("LRU", LRU), ("LFU", LFU), ("Belady（上限）", Belady))}

    table = summarize({**results, **baselines}, KEYS)
    for row in table:
        if row["method"] in WEIGHTS:
            row["method"] = f"DQN w_d:w_b={row['method']}"
    write_table(ABL_OUT / "ablation_table.csv", table)

    print(f"\n測試序列：seed {EVAL_SEEDS[0]}~{EVAL_SEEDS[-1]}（reward 欄依各自的權重計算，不同權重之間不能直接比）")
    print(f"{'方法':<22}{'命中率':>9}{'平均延遲(s)':>13}{'回程(MB)':>11}{'前半選高':>10}{'後半選高':>10}")
    for r in table:
        early = f"{r['early_high_mean']:.0%}" if "early_high_mean" in r else "固定中"
        late = f"{r['late_high_mean']:.0%}" if "late_high_mean" in r else "固定中"
        print(f"{r['method']:<22}{r['hit_rate_mean']:>9.1%}{r['delay_mean']:>13.3f}"
              f"{r['backhaul_mean']:>11.0f}{early:>10}{late:>10}")
    if results:
        plot(results, baselines)


def plot(results, baselines):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(width_ratios=[1, 1.15]))

    # 左：延遲 vs. 回程流量，越靠左下越好
    # 點常常擠在一起，名稱全部放圖例，避免文字重疊
    for name, rows in results.items():
        d = [r["delay"] for r in rows]
        b = [r["backhaul"] for r in rows]
        ax1.errorbar(np.mean(d), np.mean(b), xerr=np.std(d, ddof=1), yerr=np.std(b, ddof=1),
                     fmt="o", ms=8, color=SHADES[name], ecolor=SHADES[name], elinewidth=1,
                     capsize=3, zorder=4, label=f"DQN {LABELS[name]}")
    for label, rows in baselines.items():
        ax1.scatter(mean_of(rows, "delay"), mean_of(rows, "backhaul"), s=46, marker="s",
                    color=METHOD_COLORS.get(label, "#8a8984"), zorder=3, label=f"{label}（固定中頻寬）"
                    if label != "Belady（上限）" else label)
    ax1.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax1.margins(x=0.08, y=0.1)
    ax1.set_title("延遲與回程流量的取捨（越靠左下越好）", loc="left", color=INK, fontsize=11)
    ax1.set_xlabel("平均延遲（秒）", color=INK_2)
    ax1.set_ylabel("每個 episode 的回程流量（MB）", color=INK_2)
    style(ax1)
    ax1.grid(axis="x", color="#e5e4df", lw=0.8)

    # 右：時段前半 / 後半，選低中高頻寬的比例
    names = list(results)
    level_colors = ("#cfe0f5", "#7fb0e6", "#123a6b")
    width, x = 0.36, np.arange(len(names))
    for k, part in enumerate(("early", "late")):
        bottom = np.zeros(len(names))
        for j, (lv, label) in enumerate(zip(("low", "mid", "high"), ("低", "中", "高"))):
            share = np.array([mean_of(results[n], f"{part}_{lv}") for n in names]) * 100
            ax2.bar(x + (k - 0.5) * width, share, width * 0.92, bottom=bottom, color=level_colors[j],
                    edgecolor="white", lw=0.6, label=label if k == 0 else None)
            bottom += share
        for i in x:
            ax2.text(i + (k - 0.5) * width, 102, "前半" if k == 0 else "後半",
                     ha="center", fontsize=8.5, color=INK_2)
    ax2.set_xticks(x, [LABELS[n] for n in names], fontsize=9)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("選擇比例（%）", color=INK_2)
    ax2.set_title("各權重選低 / 中 / 高頻寬的比例（時段前半 vs. 後半）", loc="left", color=INK, fontsize=11)
    handles, labels = ax2.get_legend_handles_labels()
    ax2.legend(handles[::-1], labels[::-1], frameon=False, fontsize=9, loc="upper left",
               bbox_to_anchor=(1.01, 1.0), title="頻寬等級", title_fontsize=9)
    style(ax2)

    fig.tight_layout()
    fig.savefig(ABL_OUT / "ablation.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Reward 權重消融實驗（成員 D）")
    parser.add_argument("--quick", action="store_true", help="少量步數試跑，確認流程（可搭配 --report）")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--report", action="store_true", help="只重做評估和圖表")
    parser.add_argument("--steps", type=int, default=TUNE_STEPS,
                        help=f"每組訓練步數，預設 {TUNE_STEPS:,}（和 C 的超參數實驗相同）")
    args = parser.parse_args()

    steps, seeds = (20_000, [0]) if args.quick else (args.steps, FINAL_SEEDS)
    if not args.report:
        check_reward_formula()
        eval_every = min(EVAL_FREQ, steps // 5)
        with ProcessPoolExecutor(WORKERS) as pool:
            list(pool.map(train, [(n, s, steps, eval_every) for n in WEIGHTS for s in seeds]))
    report(seeds)


if __name__ == "__main__":
    main()
