"""验证时同时输出【检测 mAP】+【场景分类指标】的 hook。

mmrotate 自带的 EvalHook 只会输出 mAP；而带场景分支的模型可以用
`model(return_loss=False, rescale=True, return_scene=True, **data)` 一次性
拿到 bbox_results 和 scene_prob，所以这里一次前向同时算两套指标：

  mAP                        旋转框检测
  scene_acc / precision / recall / f1   瓦片「有无建筑」二分类（0 个框=负，>=3 个框=正）
  sparse_recall              1~2 个框的稀疏瓦片被召回的比例（这类瓦片不进分类 loss）

用法：config 里设 `evaluation = None`，然后在 custom_hooks 里挂本 hook。
"""
import json
import os
import time

import mmcv
import numpy as np
import torch
from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class SceneEvalHook(Hook):
    def __init__(self, val_cfg, interval=2, nproc=8, by_epoch=True,
                 save_best='mAP', out_file='scene_metrics.jsonl',
                 threshold=0.5, min_pos_instances=3,
                 samples_per_gpu=2, workers_per_gpu=8):
        self.val_cfg = val_cfg
        self.samples_per_gpu = samples_per_gpu
        self.workers_per_gpu = workers_per_gpu
        self._loader = None
        self.interval = interval
        self.nproc = nproc
        self.by_epoch = by_epoch
        self.save_best = save_best
        self.out_file = out_file
        self.threshold = threshold
        self.min_pos = min_pos_instances
        self.best = -1.0

    def _build_loader(self):
        from mmrotate.datasets import build_dataset
        from torch.utils.data import DataLoader
        from mmdet.datasets import build_dataloader
        if self._loader is None:
            dataset = build_dataset(self.val_cfg)
            self._loader = build_dataloader(
                dataset, self.samples_per_gpu, self.workers_per_gpu, dist=False,
                shuffle=False, seed=0, runner_type='EvalSampler')
        return self._loader

    def _should_evaluate(self, runner):
        if self.by_epoch:
            return self.every_n_epochs(runner, self.interval)
        return self.every_n_iters(runner, self.interval)

    @torch.no_grad()
    def _infer(self, model, data_loader):
        results = []
        prog = mmcv.ProgressBar(len(data_loader.dataset))
        for data in data_loader:
            out = model(return_loss=False, rescale=True, return_scene=True, **data)
            results.extend(out)
            for _ in range(len(out)):
                prog.update()
        return results

    def after_train_epoch(self, runner):
        if not self._should_evaluate(runner):
            return
        rank = getattr(runner, 'rank', 0)
        runner.model.eval()
        loader = self._build_loader()
        dataset = loader.dataset
        raw = self._infer(runner.model, loader)
        bbox_results = [r['bbox_results'] for r in raw]
        probs = np.asarray([float(np.asarray(r['scene_prob']).reshape(-1)[1]) for r in raw])

        det = dataset.evaluate(bbox_results, metric='mAP', logger=runner.logger,
                               nproc=self.nproc)
        counts = np.asarray([len(dataset.data_infos[i]['ann']['bboxes'])
                             for i in range(len(dataset))])
        pred = probs >= self.threshold
        pos = counts >= self.min_pos
        neg = counts == 0
        sparse = (counts > 0) & (counts < self.min_pos)
        tp = int((pred & pos).sum()); fp = int((pred & neg).sum())
        fn = int((~pred & pos).sum()); tn = int((~pred & neg).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scene = dict(tp=tp, fp=fp, fn=fn, tn=tn,
                     precision=prec, recall=rec,
                     accuracy=(tp + tn) / max(1, tp + fp + fn + tn),
                     f1=2 * prec * rec / max(1e-12, prec + rec),
                     sparse_count=int(sparse.sum()),
                     sparse_recall=float(pred[sparse].mean()) if sparse.any() else None)

        record = dict(epoch=runner.epoch + 1, iter=runner.iter + 1, ts=time.time(),
                      mAP=float(det['mAP']), threshold=self.threshold, **scene)
        if rank != 0:          # 多卡时只让主进程落盘/存 ckpt，避免写冲突
            return
        with open(os.path.join(runner.work_dir, self.out_file), 'a') as f:
            f.write(json.dumps(record) + '\n')

        runner.logger.info(
            'Epoch(val) [%d][mAP: %.4f | scene: acc %.4f, P %.4f, R %.4f, F1 %.4f, '
            'sparse_recall %s]' % (
                runner.epoch + 1, det['mAP'], scene['accuracy'], scene['precision'],
                scene['recall'], scene['f1'],
                'n/a' if scene['sparse_recall'] is None else '%.4f' % scene['sparse_recall']))

        score = det[self.save_best] if self.save_best in det else det['mAP']
        if score > self.best:
            self.best = score
            runner.logger.info('Saving best checkpoint at epoch %d (mAP=%.4f)'
                               % (runner.epoch + 1, score))
            runner.save_checkpoint(
                runner.work_dir, save_optimizer=False,
                filename_tmpl='best_mAP_epoch_{}.pth')

    def after_train_iter(self, runner):
        if not self.by_epoch and self._should_evaluate(runner):
            # 仅支持按 epoch 评；按 iter 时退化到 epoch 边界
            return
