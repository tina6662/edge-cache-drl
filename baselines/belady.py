"""Belady MIN（離線最佳）快取替換策略。"""

from collections import defaultdict, deque
import math
import config as cfg
from .policies import CachePolicy


class Belady(CachePolicy):
    """淘汰下一次請求距離目前最遠的快取檔案。

    此策略屬於離線策略，必須事先取得完整的 file_ids 請求序列。
    它是理論比較基準，並非可直接部署的線上策略。
    """

    def reset(self):
        super().reset()
        self.positions = None

    def prepare(self, file_ids):
        positions = defaultdict(deque)
        for index, file_id in enumerate(file_ids):
            positions[int(file_id)].append(index)
        self.positions = positions

    def select_cache_action(self, file_id, step, future_requests=None):
        if self.positions is None:
            if future_requests is None:
                raise ValueError(
                    "Belady 必須取得完整的請求序列；請傳入 future_requests。"
                )
            self.prepare(future_requests)

        file_id = int(file_id)
        self.step_count = int(step)

        # 將目前這次請求從該檔案的未來使用佇列中移除。
        q = self.positions[file_id]
        if q and q[0] == step:
            q.popleft()

        if self._find_slot(file_id) is not None:
            self.last_used[file_id] = self.step_count
            return 0

        empty = self._empty_slot()
        if empty is not None:
            self._insert(file_id, empty)
            return empty + 1

        next_positions = {}
        for cached_id in self.slots:
            future = self.positions[cached_id]
            next_positions[cached_id] = future[0] if future else math.inf

        victim = max(self.slots, key=lambda f: next_positions[f])
        slot = self.slots.index(victim)
        self._insert(file_id, slot)
        return slot + 1
