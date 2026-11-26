"""畫「命中率隨時間變化」的曲線，看各方法在熱門排行交替時的表現。

每種方法在 EVAL_SEEDS 這幾個 seed 上各跑一個 episode（一天），
算出每個時段的命中率再平均，陰影是 ±1 標準誤。

執行：python -m plots.hit_curve
      → results/hit_curve.png、results/hit_curve.csv

其他人加入自己的方法：
    1. 能直接和環境互動的（例如 SB3 模型）：
           hits = collect_hits(lambda obs, env: model.predict(obs, deterministic=True)[0])
    2. 用 make_trace 自己模擬的（例如 B 的 LRU）：
           對 EVAL_SEEDS 裡每個 seed 跑 make_trace(seed)，
           交出形狀 (len(EVAL_SEEDS), EPISODE_LEN) 的 bool 陣列，True = 命中
    然後 plot_hit_curves({"LRU": hits_lru, "DQN": hits_dqn, ...})
"""

import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from env import EdgeCacheEnv, EPISODE_LEN

EVAL_SEEDS = [cfg.TEST_SEED + i for i in range(10)]
RESULTS = Path(__file__).resolve().parent.parent / "results"

# 每個方法固定一個顏色，所有圖表都用同一套，換圖也不會變色
METHOD_COLORS = {
    "DQN": "#2a78d6",
    "LFU": "#eb6834",
    "LRU": "#1baf7a",
    "Belady（上限）": "#6250d6",
    "Double DQN": "#e87ba4",
    "Dueling DQN": "#008300",
    "輪流放入（FIFO）": "#eda100",
    "隨機": "#e34948",
}
FALLBACK_COLOR = "#8a8984"

INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"

# 中文字型：Mac / Windows / Linux 各試一個，只留電腦上有的，避免跳警告
_installed = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
plt.rcParams.update({
    "font.family": [f for f in ("Heiti TC", "PingFang TC", "Arial Unicode MS", "Microsoft JhengHei",
                                "Noto Sans CJK TC") if f in _installed] + ["sans-serif"],
    "axes.unicode_minus": False,
})


def collect_hits(policy, seeds=EVAL_SEEDS):
    """policy(obs, env) -> action。回傳 (len(seeds), EPISODE_LEN) 的 bool 陣列。"""
    env = EdgeCacheEnv()
    hits = np.zeros((len(seeds), EPISODE_LEN), dtype=bool)
    for i, seed in enumerate(seeds):
        obs, _ = env.reset(seed=seed)
        for t in range(EPISODE_LEN):
            obs, _, _, _, info = env.step(policy(obs, env))
            hits[i, t] = info["hit"]
    return hits


def per_slot_rate(hits):
    """把每個請求的命中與否，變成每個時段的命中率（平均值、標準誤）。"""
    per_seed = hits.reshape(len(hits), cfg.SLOTS_PER_EPISODE, cfg.REQUESTS_PER_SLOT).mean(axis=2)
    mean = per_seed.mean(axis=0)
    se = per_seed.std(axis=0, ddof=1) / np.sqrt(len(per_seed)) if len(per_seed) > 1 else 0 * mean
    return mean, se


def peak_weight(hours):
    """尖峰排行的比重，和 RequestGenerator 用的公式相同。"""
    return (1 + np.cos(2 * np.pi * (hours - cfg.PEAK_HOUR) / cfg.SLOTS_PER_DAY)) / 2


def plot_hit_curves(results, path=RESULTS / "hit_curve.png"):
    """results：{方法名稱: hits 陣列}。同時輸出同名 .csv 方便做表格。"""
    hours = np.arange(cfg.SLOTS_PER_EPISODE)
    day = cfg.SLOTS_PER_DAY
    switches = [(cfg.PEAK_HOUR + s) % day for s in (-day / 4, day / 4)]   # 兩組排行各佔一半的時間點

    fig, (ax, ax_w) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.12})

    rates = {}
    for name, hits in results.items():
        mean, se = per_slot_rate(np.asarray(hits))
        rates[name] = mean
        color = METHOD_COLORS.get(name, FALLBACK_COLOR)
        ax.fill_between(hours, (mean - se) * 100, (mean + se) * 100, color=color, alpha=0.12, lw=0)
        ax.plot(hours, mean * 100, color=color, lw=2, label=name)

    for a in (ax, ax_w):
        a.axvspan(-0.5, cfg.HISTORY_K - 0.5, color="#f1f0ec", zorder=0)
        for h in switches:
            a.axvline(h, color=INK_2, lw=1, ls=(0, (4, 3)), zorder=1)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(GRID)
        a.tick_params(colors=INK_2, labelsize=9)

    ax.text(cfg.HISTORY_K / 2 - 0.5, 0.03, "暖機：快取還是空的", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=8.5, color=INK_2,
            bbox=dict(fc="#f1f0ec", ec="none", pad=1.5), zorder=3)
    for h in switches:
        ax.text(h + 0.15, 0.97, "熱門排行交替", transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=8.5, color=INK_2)

    top = max(r.max() for r in rates.values()) * 100
    ax.set_ylim(0, min(100, np.ceil(top / 10) * 10 + 10))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
    ax.set_ylabel("命中率", color=INK_2)
    ax.set_title(f"各時段的快取命中率（{len(next(iter(results.values())))} 個 seed 平均，陰影為 ±1 標準誤）",
                 loc="left", color=INK, fontsize=12, pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(len(results), 4),
              frameon=False, fontsize=9.5, labelcolor=INK, borderaxespad=0.3, handlelength=1.6)

    ax_w.plot(hours, peak_weight(hours) * 100, color=INK_2, lw=1.5)
    ax_w.set_ylim(0, 100)
    ax_w.set_yticks([0, 50, 100])
    ax_w.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
    ax_w.set_ylabel("尖峰排行\n比重", color=INK_2, fontsize=9)
    ax_w.set_xlabel("一天中的時段（小時）", color=INK_2)
    ax_w.set_xticks(range(0, cfg.SLOTS_PER_EPISODE + 1, 2))
    ax_w.set_xlim(-0.5, cfg.SLOTS_PER_EPISODE - 0.5)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    with open(path.with_suffix(".csv"), "w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(["時段"] + list(rates))
        for h in hours:
            writer.writerow([h] + [f"{rates[name][h]:.3f}" for name in rates])
    return path


def main():
    # 目前只有簡單策略可以比，等 B、C 的方法好了再加進來
    rng = np.random.default_rng(0)
    results = {
        "輪流放入（FIFO）": collect_hits(lambda obs, env: (env.t % cfg.CACHE_SIZE + 1) * 3 + 1),
        "隨機": collect_hits(lambda obs, env: int(rng.integers(env.action_space.n))),
    }
    print("已輸出", plot_hit_curves(results))


if __name__ == "__main__":
    main()
