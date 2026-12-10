"""训练容错：单张图读不出来时换个 index 重试，避免个别坏图/NFS 抖动直接崩掉整个训练。

背景：跑第 1 个 epoch 时 cv2.imdecode 拿到空 buffer（`!buf.empty()` 断言失败）导致
整个 job 挂掉。这里在 dataset.__getitem__ 层面兜底：失败就用随机 index 换一张，
连续失败才抛异常。
"""
import random
import sys

import numpy as np
from mmrotate.datasets.builder import ROTATED_DATASETS

from .allobb_dataset import AllObbRBoxDataset


@ROTATED_DATASETS.register_module()
class AllObbRBoxDatasetRetry(AllObbRBoxDataset):
    def __init__(self, *args, max_retry=8, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_retry = max_retry
        self._bad = set()

    def __getitem__(self, idx):
        last = None
        for attempt in range(self.max_retry):
            try:
                return super().__getitem__(idx)
            except Exception as e:      # noqa: BLE001
                last = e
                path = ''
                try:
                    path = self.data_infos[idx]['filename']
                except Exception:
                    pass
                self._bad.add(idx)
                print(f'[AllObbRBoxDatasetRetry] 读图失败 idx={idx} {path} '
                      f'({type(e).__name__}: {e}); 重试第 {attempt + 1} 次',
                      file=sys.stderr, flush=True)
                idx = random.randrange(len(self))
        raise last
