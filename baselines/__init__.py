"""提供 EdgeCacheEnv 的快取基準策略與統一評估介面。"""

from .policies import CachePolicy, LRU, LFU, Random, make_policies
from .belady import Belady
from .evaluate import evaluate, evaluate_all

__all__ = [
    "CachePolicy", "LRU", "LFU", "Random", "Belady",
    "make_policies", "evaluate", "evaluate_all",
]
