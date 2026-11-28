"""線上快取替換策略。

每種策略都會回傳介於 [0, C] 的 cache_action：
    0：不將目前請求的檔案放入快取。
    i：將檔案放入第 i-1 個快取槽位（動作編號從 1 開始）。

環境實際使用的動作由 evaluate() 組合：
    action = cache_action * 3 + 1
其中 +1 用來固定使用中等頻寬（BANDWIDTH_LEVELS[1]）。
"""

from abc import ABC, abstractmethod
import random
import config as cfg


class CachePolicy(ABC):
    def __init__(self, capacity=None, seed=cfg.TEST_SEED):
        self.capacity = int(cfg.CACHE_SIZE if capacity is None else capacity)
        if self.capacity <= 0:
            raise ValueError("快取容量必須大於 0")
        self.seed = int(seed)
        self.reset()

    def reset(self):
        """在新的一回合開始前，重設策略的所有狀態。"""
        self.slots = [None] * self.capacity
        self.last_used = {}
        self.frequency = {}
        self.step_count = 0

    def _find_slot(self, file_id):
        try:
            return self.slots.index(int(file_id))
        except ValueError:
            return None

    def _empty_slot(self):
        try:
            return self.slots.index(None)
        except ValueError:
            return None

    def _insert(self, file_id, slot):
        old = self.slots[slot]
        if old is not None:
            self.last_used.pop(old, None)
            self.frequency.pop(old, None)
        self.slots[slot] = int(file_id)
        self.last_used[int(file_id)] = self.step_count
        self.frequency.setdefault(int(file_id), 0)

    @abstractmethod
    def select_cache_action(self, file_id, step, future_requests=None):
        """回傳 cache_action（0 = 不插入；1..C = 要替換的快取槽位）。"""


class LRU(CachePolicy):
    """最近最少使用（LRU）；優先填滿空的快取槽位，再進行淘汰。"""

    def select_cache_action(self, file_id, step, future_requests=None):
        file_id = int(file_id)
        self.step_count = int(step)

        hit_slot = self._find_slot(file_id)
        if hit_slot is not None:
            self.last_used[file_id] = self.step_count
            return 0

        empty = self._empty_slot()
        if empty is not None:
            self._insert(file_id, empty)
            return empty + 1

        victim = min(self.slots, key=lambda f: self.last_used.get(f, -1))
        slot = self.slots.index(victim)
        self._insert(file_id, slot)
        return slot + 1


class LFU(CachePolicy):
    """最不常使用（LFU）；使用頻率相同時，以最近最少使用者優先淘汰。"""

    def select_cache_action(self, file_id, step, future_requests=None):
        file_id = int(file_id)
        self.step_count = int(step)

        hit_slot = self._find_slot(file_id)
        if hit_slot is not None:
            self.frequency[file_id] = self.frequency.get(file_id, 0) + 1
            self.last_used[file_id] = self.step_count
            return 0

        empty = self._empty_slot()
        if empty is not None:
            self._insert(file_id, empty)
            self.frequency[file_id] = 1
            return empty + 1

        victim = min(
            self.slots,
            key=lambda f: (
                self.frequency.get(f, 0),
                self.last_used.get(f, -1),
            ),
        )
        slot = self.slots.index(victim)
        self._insert(file_id, slot)
        self.frequency[file_id] = 1
        return slot + 1


class Random(CachePolicy):
    """隨機替換策略，使用可重現結果的區域隨機數產生器。"""

    def reset(self):
        super().reset()
        self.rng = random.Random(self.seed)

    def select_cache_action(self, file_id, step, future_requests=None):
        file_id = int(file_id)
        self.step_count = int(step)

        if self._find_slot(file_id) is not None:
            return 0

        empty = self._empty_slot()
        if empty is not None:
            slot = empty
        else:
            slot = self.rng.randrange(self.capacity)

        self._insert(file_id, slot)
        return slot + 1


def make_policies(capacity=None, seed=cfg.TEST_SEED):
    """建立新的策略實例，以進行公平且可重現的比較。"""
    return [
        LRU(capacity=capacity, seed=seed),
        LFU(capacity=capacity, seed=seed),
        Random(capacity=capacity, seed=seed),
    ]
