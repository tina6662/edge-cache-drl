"""檢查環境是否正常：通過 gymnasium 檢查、請求序列可重現、簡單策略的數字合理。

執行：python -m env.sanity_check
"""

import numpy as np
from gymnasium.utils.env_checker import check_env

import config as cfg
from env import EdgeCacheEnv, make_trace, EPISODE_LEN


def run(env, policy, seed=cfg.TEST_SEED):
    obs, _ = env.reset(seed=seed)
    stats = {"hit": 0, "delay": 0.0, "backhaul_bytes": 0.0, "reward": 0.0}
    ids = []
    for t in range(EPISODE_LEN):
        obs, r, terminated, truncated, info = env.step(policy(t))
        ids.append(info["file_id"])
        for key in ("hit", "delay", "backhaul_bytes"):
            stats[key] += info[key]
        stats["reward"] += r
    stats["hit"] /= EPISODE_LEN
    stats["delay"] /= EPISODE_LEN
    return stats, np.array(ids)


def main():
    env = EdgeCacheEnv()
    check_env(env.unwrapped, skip_render_check=True)
    print("gymnasium check_env：通過")

    rng = np.random.default_rng(0)
    policies = {
        "不快取、中頻寬": lambda t: 0 * 3 + 1,
        "輪流放入（FIFO）、中頻寬": lambda t: (t % cfg.CACHE_SIZE + 1) * 3 + 1,
        "輪流放入、永遠高頻寬": lambda t: (t % cfg.CACHE_SIZE + 1) * 3 + 2,
        "隨機": lambda t: int(rng.integers(env.action_space.n)),
    }
    trace, _ = make_trace(cfg.TEST_SEED)
    print(f"\n{'策略':<22}{'命中率':>8}{'平均延遲(s)':>12}{'回程(MB)':>10}{'總 reward':>10}")
    for name, policy in policies.items():
        s, ids = run(env, policy)
        assert (ids == trace).all(), "環境的請求序列和 make_trace 不一致"
        print(f"{name:<22}{s['hit']:>8.1%}{s['delay']:>12.2f}{s['backhaul_bytes']:>10.0f}{s['reward']:>10.1f}")
    print("\n所有策略看到的請求序列都和 make_trace 相同")


if __name__ == "__main__":
    main()
