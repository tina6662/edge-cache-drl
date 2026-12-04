"""把各組的結果整理成報告用的圖表（成員 E）。

只讀各組已經輸出的 CSV，不重新訓練，幾秒鐘就跑完。
所有圖都用 plots/hit_curve.py 的共用顏色與字型，方法名稱統一成 NAMES 裡的寫法。

執行：python -m report.make_figures
輸出：results/final/
    summary_table.csv / summary_table.md   所有方法的總比較表（10 個 seed 平均）
    fig1_overall.png                       命中率、平均延遲、回程流量三項比較
    fig2_hit_curve.png                     各時段命中率（熱門排行交替時誰比較好）
    fig3_learning_curves.png               learning curve：主模型（C）與延伸方法（D）
    fig4_ablation.png                      reward 權重消融實驗

各組重跑實驗後，再執行一次這支程式，圖表就會更新。
"""

import ast
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import config as cfg

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "final"


# ---------------------------------------------------------------- 共用風格
def _load_style():
    """優先直接 import 共用風格；沒裝 gymnasium 時，改從原始碼讀出常數（不用跑環境）。"""
    try:
        from plots import hit_curve as hc
        return hc.METHOD_COLORS, hc.INK, hc.INK_2, hc.GRID
    except ModuleNotFoundError:
        tree = ast.parse((ROOT / "plots" / "hit_curve.py").read_text(encoding="utf-8"))
        consts = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                try:
                    consts[node.targets[0].id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
        return consts["METHOD_COLORS"], consts["INK"], consts["INK_2"], consts["GRID"]


METHOD_COLORS, INK, INK_2, GRID = _load_style()
NEUTRAL = "#8a8984"          # 用來當背景對照的灰色（原本 DQN、D 自寫的 DQN）
COLORS = {
    **METHOD_COLORS,
    "改良版 DQN": METHOD_COLORS["DQN"],     # 主模型沿用 DQN 的藍色（和 C 的圖一致）
    "原本 DQN": NEUTRAL,
    "DQN（D 自寫）": NEUTRAL,
    "Double + Dueling": "#eda100",
}

_installed = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
plt.rcParams.update({
    "font.family": [f for f in ("Heiti TC", "PingFang TC", "Arial Unicode MS", "Microsoft JhengHei",
                                "Noto Sans CJK TC") if f in _installed] + ["sans-serif"],
    "axes.unicode_minus": False,
})

# 各組 CSV 裡的名稱 → 報告統一的名稱
NAMES = {
    "Random": "隨機",
    "Belady": "Belady（上限）",
    "DQN": "原本 DQN",
    "DQN（C，SB3）": "原本 DQN",
    "DQN（自寫）": "DQN（D 自寫）",
}
GROUP = {   # 總比較圖用：依方法類型上色
    "規則式": NEUTRAL,
    "DRL": METHOD_COLORS["DQN"],
}
RULE_BASED = {"LRU", "LFU", "隨機", "簡單頻率規則"}
UPPER = "Belady（上限）"


def canon(name):
    return NAMES.get(name, name)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def style(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("已輸出", OUT / name)


# ---------------------------------------------------------------- 總比較表
COLS = ["hit_rate_mean", "hit_rate_std", "delay_mean", "delay_std", "backhaul_mean", "backhaul_std"]


def summary_table():
    """合併 B、C、D 的 10-seed 測試結果。同一個方法出現在多份表時，以先讀到的為準。"""
    sources = [
        RES / "dqn_slot" / "test_comparison.csv",                 # C：改良版／原本 DQN＋基準
        RES / "extensions" / "variants" / "variants_comparison.csv",  # D：Double / Dueling
    ]
    rows = {}
    for path in sources:
        for r in read_csv(path):
            name = canon(r["method"])
            if name not in rows:
                rows[name] = {"method": name, **{c: float(r[c]) for c in COLS}}

    # B 的 10-seed 結果（timeseries_overall_summary），用來核對 C、D 表裡的基準數字
    for r in read_csv(RES / "baseline" / "timeseries_overall_summary.csv"):
        name = canon(r["policy"])
        if name in rows and abs(rows[name]["hit_rate_mean"] - float(r["hit_rate_mean"])) > 1e-3:
            print(f"⚠️  {name} 的命中率在 B 和 C/D 的表不一致："
                  f"{float(r['hit_rate_mean']):.4f} vs {rows[name]['hit_rate_mean']:.4f}")

    table = sorted(rows.values(), key=lambda r: -r["hit_rate_mean"])
    for r in table:
        r["type"] = "上限" if r["method"] == UPPER else "規則式" if r["method"] in RULE_BASED else "DRL"

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "summary_table.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["方法", "類型", "命中率", "命中率標準差", "平均延遲(s)", "延遲標準差",
                    "回程流量(MB)", "回程標準差"])
        for r in table:
            w.writerow([r["method"], r["type"]] + [f"{r[c]:.4f}" for c in COLS])

    lines = [f"| 方法 | 類型 | 命中率 | 平均延遲（秒） | 回程流量（MB） |", "|---|---|---|---|---|"]
    for r in table:
        lines.append(f"| {r['method']} | {r['type']} | {r['hit_rate_mean']:.1%} ± {r['hit_rate_std']:.1%} "
                     f"| {r['delay_mean']:.3f} ± {r['delay_std']:.3f} "
                     f"| {r['backhaul_mean']:.0f} ± {r['backhaul_std']:.0f} |")
    lines.append("")
    lines.append(f"測試序列：seed {cfg.TEST_SEED}～{cfg.TEST_SEED + 9}，共 10 個 episode，數值為平均 ± 標準差。"
                 "規則式方法的頻寬固定給「中」。")
    (OUT / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("已輸出", OUT / "summary_table.csv", "與 summary_table.md")
    return table


# ---------------------------------------------------------------- 圖 1：總比較
def fig_overall(table):
    rows = [r for r in table if r["method"] != "DQN（D 自寫）"]   # 和 C 的原本 DQN 重複，只放在圖 3
    upper = next(r for r in rows if r["method"] == UPPER)
    rows = [r for r in rows if r["method"] != UPPER]
    names = [r["method"] for r in rows]
    y = np.arange(len(rows))[::-1]

    metrics = [
        ("hit_rate_mean", "hit_rate_std", "命中率（越高越好）", 100, "{:.1f}%"),
        ("delay_mean", "delay_std", "平均延遲，秒（越低越好）", 1, "{:.2f}"),
        ("backhaul_mean", "backhaul_std", "每個 episode 的回程流量，MB（越低越好）", 1, "{:.0f}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 0.42 * len(rows) + 1.8), sharey=True)
    for ax, (m, s, title, k, fmt) in zip(axes, metrics):
        vals = np.array([r[m] for r in rows]) * k
        errs = np.array([r[s] for r in rows]) * k
        colors = [GROUP["規則式"] if n in RULE_BASED else GROUP["DRL"] for n in names]
        ax.barh(y, vals, height=0.62, color=colors, edgecolor="white", lw=2)
        ax.errorbar(vals, y, xerr=errs, fmt="none", ecolor=INK_2, elinewidth=0.9, capsize=2.5)
        for yi, v, e in zip(y, vals, errs):
            ax.text(v + e + vals.max() * 0.015, yi, fmt.format(v), va="center", fontsize=8.5, color=INK)
        ax.axvline(upper[m] * k, color=INK_2, lw=1.2, ls=(0, (4, 3)))
        ax.text(upper[m] * k, 1.0, f" Belady 上限 {fmt.format(upper[m] * k)}",
                transform=ax.get_xaxis_transform(), fontsize=8.5, color=INK_2, va="bottom",
                ha="left" if m == "hit_rate_mean" else "right")
        if m == "hit_rate_mean":
            ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
            ax.set_xlim(0, upper[m] * k * 1.12)
        else:   # 延遲、回程差距小，從 0 開始看不出差別，所以從上限附近開始畫
            lo = upper[m] * k * 0.9
            ax.set_xlim(lo, (vals + errs).max() * 1.06)
        ax.set_title(title, loc="left", color=INK, fontsize=10.5, pad=18)
        style(ax, grid="x")
    axes[0].set_yticks(y, names, fontsize=9.5, color=INK)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP.values()]
    fig.legend(handles, ["規則式（頻寬固定中）", "DRL"], loc="upper left", bbox_to_anchor=(0.01, 1.0),
               ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle(f"所有方法的總比較（10 個 seed 平均，誤差線為 ±1 標準差）", x=0.01, y=1.04,
                 ha="left", color=INK, fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig1_overall.png")


# ---------------------------------------------------------------- 圖 2：各時段命中率
def fig_hit_curve():
    curves = {}
    for path in (RES / "dqn" / "hit_curve.csv", RES / "dqn_slot" / "hit_curve.csv"):
        rows = read_csv(path)
        for col in rows[0]:
            if col != "時段" and canon(col) not in curves:
                curves[canon(col)] = np.array([float(r[col]) for r in rows])

    # B 的時段資料有標準誤，基準方法的陰影用它
    se = {}
    for r in read_csv(RES / "baseline" / "timeseries_summary.csv"):
        se.setdefault(canon(r["policy"]), []).append(float(r["hit_rate_se"]))

    show = ["LRU", "LFU", "改良版 DQN"]          # Belady 另外畫成灰色虛線當參考
    hours = np.arange(cfg.SLOTS_PER_EPISODE)
    day = cfg.SLOTS_PER_DAY
    switches = [(cfg.PEAK_HOUR + s) % day for s in (-day / 4, day / 4)]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axvspan(-0.5, cfg.HISTORY_K - 0.5, color="#f1f0ec", zorder=0)
    ax.text(cfg.HISTORY_K / 2 - 0.5, 0.03, "暖機：快取還是空的", transform=ax.get_xaxis_transform(),
            ha="center", fontsize=8.5, color=INK_2)
    for h in switches:
        ax.axvline(h, color=INK_2, lw=1, ls=(0, (1, 2)), zorder=1)
        ax.text(h + 0.15, 0.97, "熱門排行交替", transform=ax.get_xaxis_transform(),
                va="top", fontsize=8.5, color=INK_2)

    ax.plot(hours, curves[UPPER] * 100, color=INK_2, lw=1.4, ls=(0, (4, 3)))
    ax.text(hours[-1] + 0.3, curves[UPPER][-1] * 100, "Belady（上限）", va="center", fontsize=9, color=INK_2)
    end_y = {}
    for name in show:
        c = COLORS[name]
        v = curves[name] * 100
        if name in se:
            s = np.array(se[name]) * 100
            ax.fill_between(hours, v - s, v + s, color=c, alpha=0.12, lw=0)
        ax.plot(hours, v, color=c, lw=2, label=name)
        end_y[name] = v[-3:].mean()
    # 線尾直接標名稱，避免重疊時往上下錯開
    placed = []
    for name in sorted(end_y, key=end_y.get):
        yv = end_y[name]
        while any(abs(yv - p) < 2.6 for p in placed):
            yv += 2.6
        placed.append(yv)
        ax.text(hours[-1] + 0.3, yv, name, va="center", fontsize=9, color=INK)

    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_ylim(0, 75)
    ax.set_xlim(-0.5, cfg.SLOTS_PER_EPISODE - 0.5)
    ax.set_xticks(range(0, cfg.SLOTS_PER_EPISODE + 1, 2))
    ax.set_xlabel("一天中的時段（小時）", color=INK_2)
    ax.set_ylabel("命中率", color=INK_2)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=9.5)
    ax.set_title("各時段的快取命中率（10 個 seed 平均；陰影為 ±1 標準誤，只有基準方法有）",
                 loc="left", color=INK, fontsize=12, pad=26)
    style(ax)
    save(fig, "fig2_hit_curve.png")


# ---------------------------------------------------------------- 圖 3：learning curve
def load_curves(folder, prefix):
    runs = []
    for path in sorted(folder.glob(f"{prefix}_seed*.csv")):
        rows = read_csv(path)
        runs.append(([int(r["step"]) for r in rows], [float(r["val_reward"]) for r in rows]))
    n = min(len(s) for s, _ in runs)
    return np.array(runs[0][0][:n]) / 1000, np.array([v[:n] for _, v in runs])


def fig_learning(table):
    lru = next(r for r in read_csv(RES / "dqn_slot" / "test_comparison.csv") if r["method"] == "LRU")
    lru_reward = float(lru["reward_mean"])
    panels = [
        ("主模型（成員 C，SB3）", [("原本 DQN", RES / "dqn" / "curves", "final"),
                                  ("改良版 DQN", RES / "dqn_slot" / "curves", "final")]),
        ("延伸方法（成員 D，CleanRL 改寫）", [
            ("DQN（D 自寫）", RES / "extensions" / "variants" / "curves", "dqn"),
            ("Double DQN", RES / "extensions" / "variants" / "curves", "double"),
            ("Dueling DQN", RES / "extensions" / "variants" / "curves", "dueling"),
            ("Double + Dueling", RES / "extensions" / "variants" / "curves", "double_dueling")]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (title, series) in zip(axes, panels):
        for name, folder, prefix in series:
            steps, vals = load_curves(folder, prefix)
            c = COLORS[name]
            ax.fill_between(steps, vals.min(0), vals.max(0), color=c, alpha=0.12, lw=0)
            ax.plot(steps, vals.mean(0), color=c, lw=2, label=f"{name}（{len(vals)} seeds）")
        ax.axhline(lru_reward, color=INK_2, lw=1.2, ls=(0, (4, 3)))
        ax.text(ax.get_xlim()[1], lru_reward, "LRU ", ha="right", va="bottom", fontsize=8.5, color=INK_2)
        ax.set_title(title, loc="left", color=INK, fontsize=11, pad=46)
        ax.set_xlabel("訓練步數（千步）", color=INK_2)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
        style(ax)
    axes[0].set_ylabel("驗證 reward（越高越好）", color=INK_2)
    axes[0].set_ylim(-800, None)       # 前幾個點探索中 reward 很低，切掉才看得到後段差異
    fig.suptitle("Learning curve（線為各 seed 平均，陰影為最小～最大；圖下方切掉了探索初期很低的 reward）", x=0.01, ha="left",
                 color=INK, fontsize=12.5, y=1.02)
    fig.tight_layout()
    save(fig, "fig3_learning_curves.png")


# ---------------------------------------------------------------- 圖 4：消融實驗
def fig_ablation():
    rows = {r["method"]: r for r in read_csv(RES / "extensions" / "ablation" / "ablation_table.csv")}
    order = ["1:0", "1:1", "2:1", "0:1"]
    labels = {"1:0": "1:0\n只看延遲", "1:1": "1:1\n預設", "2:1": "2:1\n偏重延遲", "0:1": "0:1\n只看回程"}
    data = [rows[f"DQN w_d:w_b={k}"] for k in order]
    lru = rows["LRU"]

    metrics = [("hit_rate_mean", "hit_rate_std", "命中率", 100, "{:.1f}%"),
               ("delay_mean", "delay_std", "平均延遲（秒）", 1, "{:.2f}"),
               ("late_high_mean", "late_high_std", "時段後半選「高」頻寬的比例", 100, "{:.0f}%")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    x = np.arange(len(order))
    for ax, (m, s, title, k, fmt) in zip(axes, metrics):
        vals = np.array([float(r[m]) for r in data]) * k
        errs = np.array([float(r[s]) for r in data]) * k
        ax.bar(x, vals, width=0.6, color=METHOD_COLORS["DQN"], edgecolor="white", lw=2)
        ax.errorbar(x, vals, yerr=errs, fmt="none", ecolor=INK_2, elinewidth=0.9, capsize=3)
        for xi, v, e in zip(x, vals, errs):
            ax.text(xi, v + e, fmt.format(v), ha="center", va="bottom", fontsize=8.5, color=INK)
        if lru.get(m):
            ref = float(lru[m]) * k
            ax.axhline(ref, color=INK_2, lw=1.2, ls=(0, (4, 3)))
            ax.text(-0.45, ref, "LRU（頻寬固定中）", ha="left", va="bottom", fontsize=8.5, color=INK_2)
        ax.set_xticks(x, [labels[o] for o in order], fontsize=9)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.margins(y=0.15)
        style(ax)
    axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    axes[2].yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    fig.suptitle("Reward 權重 w_d : w_b 的消融實驗（DQN，3 個訓練 seed，誤差線為 ±1 標準差）",
                 x=0.01, ha="left", color=INK, fontsize=12.5, y=1.03)
    fig.tight_layout()
    save(fig, "fig4_ablation.png")


def main():
    table = summary_table()
    fig_overall(table)
    fig_hit_curve()
    fig_learning(table)
    fig_ablation()


if __name__ == "__main__":
    main()
