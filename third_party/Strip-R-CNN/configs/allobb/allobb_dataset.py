"""all_building_obb_detector 的旋转框数据集（直接吃统一 COCO-rbox json）。

与 `configs/gzda/gzda_dataset.py` 的区别：
  * 标注字段用 `rbbox = [cx, cy, W, H, theta_deg]`（角度是**度**）；兼容 gzda 原始文件的
    `bbox = [cx, cy, w, h, angle_rad]`（角度是**弧度**）。
  * 图片路径直接用 json 里的 `abs_path`（软链接没建全也能训），不再依赖 img_prefix。
  * img_id 用 `rel_path`，跨源唯一（避免 spacenet 的 "1002.jpg" 之类重名污染 mAP 统计）。
"""
import json

import numpy as np
from mmrotate.datasets.builder import ROTATED_DATASETS
from mmrotate.datasets.dota import DOTADataset


@ROTATED_DATASETS.register_module()
class AllObbRBoxDataset(DOTADataset):
    CLASSES = ('building',)
    PALETTE = [(0, 255, 0)]

    def load_annotations(self, ann_file):
        with open(ann_file) as f:
            data = json.load(f)
        boxes = {im['id']: [] for im in data['images']}
        n_skip = 0
        for ann in data['annotations']:
            if ann.get('iscrowd', 0):
                continue
            if 'rbbox' in ann:
                cx, cy, w, h, ang = [float(v) for v in ann['rbbox']]
                ang = np.deg2rad(ang)            # 度 -> 弧度
            elif 'bbox' in ann and len(ann['bbox']) == 5:
                cx, cy, w, h, ang = [float(v) for v in ann['bbox']]   # 已是弧度
            else:
                n_skip += 1
                continue
            if w <= 1.0 or h <= 1.0:
                n_skip += 1
                continue
            ang = (ang + np.pi / 2) % np.pi - np.pi / 2          # le90
            boxes[ann['image_id']].append([cx, cy, w, h, ang])

        infos = []
        for im in data['images']:
            b = np.asarray(boxes[im['id']], dtype=np.float32).reshape(-1, 5)
            path = im.get('abs_path') or im.get('rel_path') or im['file_name']
            infos.append(dict(
                filename=path,
                width=im['width'], height=im['height'],
                id=im.get('rel_path') or im['file_name'],
                ann=dict(bboxes=b, labels=np.zeros(len(b), dtype=np.int64),
                         bboxes_ignore=np.zeros((0, 5), dtype=np.float32),
                         labels_ignore=np.zeros(0, dtype=np.int64))))
        self.img_ids = [x['id'] for x in infos]
        if n_skip:
            print(f'[AllObbRBoxDataset] {ann_file}: 跳过 {n_skip} 条退化标注')
        return infos
