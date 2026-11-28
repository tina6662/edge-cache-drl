import unittest
import config as cfg
from env import EdgeCacheEnv, make_trace, EPISODE_LEN
from baselines import LRU, LFU, Random, Belady, evaluate, evaluate_all


class TestBaselinePolicies(unittest.TestCase):
    def test_all_policy_runs_complete_episode(self):
        for policy in (
            LRU(), LFU(), Random(seed=17), Belady()
        ):
            result = evaluate(policy, EdgeCacheEnv(), seed=cfg.TEST_SEED)
            self.assertEqual(result["requests"], EPISODE_LEN)
            self.assertGreaterEqual(result["hit_rate"], 0.0)
            self.assertLessEqual(result["hit_rate"], 1.0)
            self.assertGreater(result["average_delay_s"], 0.0)
            self.assertGreaterEqual(result["backhaul_traffic_mb"], 0.0)

    def test_random_is_reproducible(self):
        a = evaluate(Random(seed=123), seed=cfg.TEST_SEED)
        b = evaluate(Random(seed=123), seed=cfg.TEST_SEED)
        self.assertEqual(a["hit_rate"], b["hit_rate"])
        self.assertEqual(a["backhaul_traffic_mb"], b["backhaul_traffic_mb"])

    def test_trace_matches_environment(self):
        ids, sizes = make_trace(cfg.TEST_SEED)
        env = EdgeCacheEnv()
        env.reset(seed=cfg.TEST_SEED)
        actual = []
        for _ in range(EPISODE_LEN):
            _, _, _, _, info = env.step(1)  # no insertion, Medium bandwidth
            actual.append(info["file_id"])
        self.assertEqual(ids.tolist(), actual)
        self.assertEqual(len(sizes), cfg.N_FILES)

    def test_medium_bandwidth_is_used(self):
        result = evaluate(LRU(), seed=cfg.TEST_SEED)
        self.assertEqual(result["bandwidth_mode"], "Medium")
        self.assertEqual(result["bandwidth_mb_s"], cfg.BANDWIDTH_LEVELS[1])


if __name__ == "__main__":
    unittest.main()
