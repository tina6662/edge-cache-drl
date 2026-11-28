"""依照專案實際的 EdgeCacheEnv 環境進行效能評估。"""

import csv
from pathlib import Path
import config as cfg
from env import EdgeCacheEnv, make_trace, EPISODE_LEN
from .policies import make_policies
from .belady import Belady


def evaluate(policy, env=None, seed=cfg.TEST_SEED):
    """使用 make_trace 產生的確定性請求序列評估單一策略。

    參數：
        policy：已初始化的 CachePolicy 策略實例。
        env：可選的 EdgeCacheEnv 環境實例；若為 None，則建立新的環境。
        seed：make_trace(seed) 與 env.reset(seed=seed) 共用的固定隨機種子。

    回傳：
        dict，包含命中率、平均延遲、回程流量及逐筆請求的詳細資料。
        雖然環境中的 info['backhaul_bytes'] 沿用 bytes 作為欄位名稱，
        但 edge_cache_env.py 文件定義的實際單位是 MB，因此本函式
        會將累計結果以 MB 回報，避免錯誤標示單位。
    """
    file_ids, sizes = make_trace(seed=seed)
    if len(file_ids) != EPISODE_LEN:
        raise RuntimeError("make_trace 產生的請求序列長度與 EPISODE_LEN 不一致")

    env = EdgeCacheEnv() if env is None else env
    obs, _ = env.reset(seed=seed)
    policy.reset()

    if isinstance(policy, Belady):
        policy.prepare(file_ids)

    hits = 0
    delay_sum = 0.0
    backhaul_sum_mb = 0.0
    rows = []

    for step, expected_file_id in enumerate(file_ids):
        current_file_id = int(env.request)
        if current_file_id != int(expected_file_id):
            raise RuntimeError(
                f"第 {step} 筆請求序列不一致：環境={current_file_id}，"
                f"make_trace={int(expected_file_id)}"
            )

        cache_action = policy.select_cache_action(
            current_file_id,
            step,
            future_requests=file_ids if isinstance(policy, Belady) else None,
        )
        if not 0 <= int(cache_action) <= cfg.CACHE_SIZE:
            raise ValueError(f"無效的快取動作： {cache_action}")

        # 頻寬索引 1 代表中等頻寬（目前設定為 5.0 MB/s）。
        action = int(cache_action) * 3 + 1
        obs, reward, terminated, truncated, info = env.step(action)

        hit = bool(info["hit"])
        delay = float(info["delay"])
        backhaul_mb = float(info["backhaul_bytes"])

        hits += int(hit)
        delay_sum += delay
        backhaul_sum_mb += backhaul_mb
        rows.append({
            "step": step,
            "file_id": current_file_id,
            "file_size_mb": float(sizes[current_file_id]),
            "hit": hit,
            "delay_s": delay,
            "backhaul_mb": backhaul_mb,
            "bandwidth_mb_s": float(info["bandwidth"]),
        })

        if terminated or (truncated and step != EPISODE_LEN - 1):
            raise RuntimeError("環境在固定請求序列執行完畢前就已結束")

    n = len(file_ids)
    return {
        "policy": policy.__class__.__name__,
        "seed": int(seed),
        "requests": n,
        "cache_capacity": int(cfg.CACHE_SIZE),
        "bandwidth_mode": "Medium",
        "bandwidth_mb_s": float(cfg.BANDWIDTH_LEVELS[1]),
        "cache_hits": hits,
        "cache_misses": n - hits,
        "hit_rate": hits / n,
        "average_delay_s": delay_sum / n,
        "backhaul_traffic_mb": backhaul_sum_mb,
        "request_details": rows,
    }


def evaluate_all(seed=cfg.TEST_SEED, output_dir="results/baseline"):
    """讓 LRU、LFU、Random、Belady 使用完全相同的確定性請求序列進行測試。"""
    policies = make_policies(seed=seed)
    policies.append(Belady(seed=seed))
    results = [evaluate(policy, seed=seed) for policy in policies]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "baseline_comparison.csv"

    columns = [
        "policy", "seed", "requests", "cache_capacity", "bandwidth_mode",
        "bandwidth_mb_s", "cache_hits", "cache_misses", "hit_rate",
        "average_delay_s", "backhaul_traffic_mb",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for result in results:
            writer.writerow({key: result[key] for key in columns})

    return results, csv_path


if __name__ == "__main__":
    results, path = evaluate_all()
    print(f"{'策略':<12}{'命中率':>12}{'平均延遲(秒)':>16}{'回程流量(MB)':>16}")
    for r in results:
        print(
            f"{r['policy']:<12}{r['hit_rate']:>11.2%}"
            f"{r['average_delay_s']:>16.4f}"
            f"{r['backhaul_traffic_mb']:>16.2f}"
        )
    print(f"\n比較結果已儲存至： {path}")
