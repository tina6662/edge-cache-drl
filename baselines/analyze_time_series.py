"""執行多組隨機種子的快取策略實驗，輸出時序統計、CSV 與圖表。

請在專案根目錄執行：
    python -m baselines.analyze_time_series

本模組直接重用 evaluate()、LRU/LFU/Random 與 Belady，
所有策略均透過 EdgeCacheEnv 評估，避免出現兩套模擬邏輯。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

import config as cfg
from .belady import Belady
from .evaluate import evaluate
from .policies import LFU, LRU, Random


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results" / "baseline"
SEEDS = list(range(2026, 2036))  # 10 個可重現的隨機種子
POLICY_NAMES = ["LRU", "LFU", "Random", "Belady"]
MEDIUM_BANDWIDTH = float(cfg.BANDWIDTH_LEVELS[1])


def configure_chinese_font() -> str:
    """選取系統已安裝的繁體中文字型。"""
    candidates = [
        "Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC",
        "PingFang TC", "Heiti TC", "Microsoft YaHei", "SimHei",
        "Arial Unicode MS",
    ]
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return name

    plt.rcParams["axes.unicode_minus"] = False
    return "未找到繁體中文字型（建議安裝 Microsoft JhengHei 或 Noto Sans CJK TC）"


def build_policies(seed: int):
    """建立策略；同一 Seed 下 Random 使用相同的隨機種子設定。"""
    return [
        LRU(seed=seed),
        LFU(seed=seed),
        Random(seed=seed),
        Belady(seed=seed),
    ]


def evaluate_one_seed(seed: int) -> tuple[list[dict], list[dict]]:
    """透過統一評估器執行一個 Seed，並彙整逐時段與整體結果。"""
    slot_rows: list[dict] = []
    overall_rows: list[dict] = []
    requests_per_slot = int(cfg.REQUESTS_PER_SLOT)

    for policy in build_policies(seed):
        result = evaluate(policy, seed=seed)
        details = result["request_details"]

        if len(details) != int(cfg.SLOTS_PER_EPISODE) * requests_per_slot:
            raise RuntimeError(
                f"Seed {seed}、策略 {result['policy']} 的請求筆數與環境設定不一致"
            )

        for slot in range(int(cfg.SLOTS_PER_EPISODE)):
            start = slot * requests_per_slot
            end = start + requests_per_slot
            slot_details = details[start:end]
            slot_hits = np.asarray([row["hit"] for row in slot_details], dtype=float)
            slot_delays = np.asarray([row["delay_s"] for row in slot_details], dtype=float)
            slot_backhaul = np.asarray([row["backhaul_mb"] for row in slot_details], dtype=float)

            slot_rows.append({
                "seed": seed,
                "policy": result["policy"],
                "slot": slot,
                "hour": slot,
                "requests": len(slot_details),
                "hit_rate": float(slot_hits.mean()),
                "average_delay_s": float(slot_delays.mean()),
                "backhaul_traffic_mb": float(slot_backhaul.sum()),
            })

        overall_rows.append({
            "seed": seed,
            "policy": result["policy"],
            "hit_rate": result["hit_rate"],
            "average_delay_s": result["average_delay_s"],
            "backhaul_traffic_mb": result["backhaul_traffic_mb"],
        })

    return slot_rows, overall_rows


def save_time_series_plot(summary_df: pd.DataFrame) -> None:
    """繪製各時段平均命中率及 ±1 標準誤陰影。"""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    for name in POLICY_NAMES:
        part = summary_df[summary_df["policy"] == name].sort_values("hour")
        x = part["hour"].to_numpy()
        mean = part["hit_rate_mean"].to_numpy()
        se = part["hit_rate_se"].fillna(0).to_numpy()
        line, = ax1.plot(x, mean, marker="o", linewidth=2, markersize=3, label=name)
        ax1.fill_between(
            x, np.maximum(0, mean - se), np.minimum(1, mean + se),
            color=line.get_color(), alpha=0.14,
        )

    ax1.set_ylabel("快取命中率")
    ax1.set_title("各時段快取命中率（10 個 Seed 平均，陰影為 ±1 標準誤）")
    ax1.set_ylim(0, 1)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax1.grid(True, alpha=0.25)
    ax1.legend(ncol=4)

    hours = np.arange(int(cfg.SLOTS_PER_DAY))
    peak_weight = (
        1 + np.cos(2 * np.pi * (hours - cfg.PEAK_HOUR) / cfg.SLOTS_PER_DAY)
    ) / 2
    ax2.plot(hours, peak_weight, color="dimgray", linewidth=2)
    ax2.set_ylabel("尖峰時段\n混合權重")
    ax2.set_xlabel("一天中的時段（小時）")
    ax2.set_ylim(0, 1)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax2.set_xticks(hours)
    ax2.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "hit_rate_by_slot.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_overall_plot(overall_df: pd.DataFrame) -> None:
    """繪製跨 Seed 的整體效能比較；誤差棒表示 ±1 標準差。"""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    metrics = [
        ("hit_rate", "平均快取命中率", "命中率（%）", 100),
        ("average_delay_s", "平均延遲", "平均延遲（秒）", 1),
        ("backhaul_traffic_mb", "平均回程流量", "回程流量（MB / Episode）", 1),
    ]

    for ax, (column, title, ylabel, scale) in zip(axes, metrics):
        grouped = overall_df.groupby("policy")[column]
        means = grouped.mean().reindex(POLICY_NAMES)
        stds = grouped.std().reindex(POLICY_NAMES).fillna(0)
        ax.bar(POLICY_NAMES, means * scale, yerr=stds * scale, capsize=4)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "overall_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    font_name = configure_chinese_font()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_slot_rows: list[dict] = []
    all_overall_rows: list[dict] = []
    for seed in SEEDS:
        slot_rows, overall_rows = evaluate_one_seed(seed)
        all_slot_rows.extend(slot_rows)
        all_overall_rows.extend(overall_rows)

    slot_df = pd.DataFrame(all_slot_rows)
    overall_df = pd.DataFrame(all_overall_rows)

    # 每個 Seed、策略、時段各一筆資料：10 × 4 × 24 = 960 筆。
    slot_df.to_csv(RESULTS_DIR / "timeseries_seed_level.csv", index=False, encoding="utf-8-sig")

    # 各時段跨 Seed 的平均值、標準差、樣本數與標準誤。
    summary_df = (
        slot_df.groupby(["policy", "slot", "hour"], as_index=False)
        .agg(
            hit_rate_mean=("hit_rate", "mean"),
            hit_rate_std=("hit_rate", "std"),
            hit_rate_count=("hit_rate", "count"),
            average_delay_mean_s=("average_delay_s", "mean"),
            backhaul_mean_mb=("backhaul_traffic_mb", "mean"),
        )
    )
    summary_df["hit_rate_se"] = (
        summary_df["hit_rate_std"] / np.sqrt(summary_df["hit_rate_count"])
    )
    summary_df.to_csv(RESULTS_DIR / "timeseries_summary.csv", index=False, encoding="utf-8-sig")

    # 每個 Seed 的整體結果，以及跨 Seed 的平均值與標準差。
    overall_df.to_csv(
        RESULTS_DIR / "timeseries_overall_seed_level.csv",
        index=False, encoding="utf-8-sig",
    )
    overall_summary = (
        overall_df.groupby("policy", as_index=False)
        .agg(
            hit_rate_mean=("hit_rate", "mean"),
            hit_rate_std=("hit_rate", "std"),
            average_delay_mean_s=("average_delay_s", "mean"),
            average_delay_std_s=("average_delay_s", "std"),
            backhaul_mean_mb=("backhaul_traffic_mb", "mean"),
            backhaul_std_mb=("backhaul_traffic_mb", "std"),
        )
    )
    overall_summary.to_csv(
        RESULTS_DIR / "timeseries_overall_summary.csv",
        index=False, encoding="utf-8-sig",
    )

    save_time_series_plot(summary_df)
    save_overall_plot(overall_df)

    print(f"已完成 {len(SEEDS)} 個隨機種子 × {len(POLICY_NAMES)} 種策略的實驗。")
    print(f"固定頻寬：中等（Medium）= {MEDIUM_BANDWIDTH:g} MB/s")
    print(f"圖表使用字型：{font_name}")
    print("\n10 個隨機種子的整體平均結果：")
    print(overall_summary.to_string(index=False, formatters={
        "hit_rate_mean": "{:.2%}".format,
        "hit_rate_std": "{:.2%}".format,
        "average_delay_mean_s": "{:.4f}".format,
        "average_delay_std_s": "{:.4f}".format,
        "backhaul_mean_mb": "{:.2f}".format,
        "backhaul_std_mb": "{:.2f}".format,
    }))
    print(f"\nCSV 與圖表已儲存至：{RESULTS_DIR}")


if __name__ == "__main__":
    main()
