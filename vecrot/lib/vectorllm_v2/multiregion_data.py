"""通用多区域（global + local crops）数据集 —— 支持任意 COCO 数据集与 N 分块。

支持三种数据格式（`data_format`）：
  * `'multi'`：粗尺度 + 聚焦窗口 + N 个局部裁片 → 联合输出 N 段多边形
  * `'perbox'`：逐框格式（可选 `neighbor_prompt=True` 接入同坐标系邻框/邻轮廓文本条件，方案二）
  * `'cluster_perbox'`：方案一（Focus 簇全景 + 全框坐标共享前缀 + 单目标局部裁片 → 逐框输出）
"""
from __future__ import annotations

import json
import math
import os.path as osp
import random

import torch
from torch.utils.data import Dataset

from .image_processor import VectorLLMImageProcessor
from .joint_regions import polygons_to_interleaved_target
from .rbox import fast_rbox_crop, min_area_rect


def segmentation_to_polygon(seg):
    """COCO segmentation（polygon 列表 或 RLE dict）→ 单条最大轮廓多边形。"""
    if seg is None:
        return None
    if isinstance(seg, list):
        if not seg:
            return None
        s = seg[0]
        if isinstance(s, dict):
            seg = s
        else:
            return [(s[i], s[i + 1]) for i in range(0, len(s) - 1, 2)]
    if isinstance(seg, dict):
        import numpy as np
        from pycocotools import mask as maskUtils
        rle = seg
        if isinstance(rle.get('counts'), list):
            rle = maskUtils.frPyObjects([rle], rle['size'][0], rle['size'][1])[0]
        m = maskUtils.decode(rle)
        import cv2
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        if len(c) < 3:
            return None
        return [(float(pt[0][0]), float(pt[0][1])) for pt in c]
    return None


def _poly_to_box(poly, box_mode: str):
    """将多边形转为统一 5 元组框 (cx, cy, w, h, angle)。"""
    if box_mode == 'hbox':
        xs = [q[0] for q in poly]
        ys = [q[1] for q in poly]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        return ((x0 + x1) / 2.0, (y0 + y1) / 2.0, max(1.0, x1 - x0), max(1.0, y1 - y0), 0.0)
    return min_area_rect(poly)


def _sample_crop_box(box, rng, expand: float, expand_range, center_jitter: float,
                     wh_jitter: float = 0.0, angle_jitter_deg: float = 0.0,
                     jitter_prob: float = 1.0, base_center_jitter: float = 0.03):
    """对裁剪框施加外扩比、中心、宽高与角度随机抖动，返回 (jittered_box, expand_ratio)。"""
    ex = float(rng.uniform(*expand_range)) if expand_range is not None else float(expand)
    cx, cy, w, h, ang = [float(v) for v in box]
    use_full = (jitter_prob >= 1.0) or (rng.random() < jitter_prob)
    eff_cj = float(center_jitter) if use_full else min(float(center_jitter), float(base_center_jitter))
    eff_wh = float(wh_jitter) if use_full else 0.0
    eff_ang = float(angle_jitter_deg) if use_full else 0.0
    if eff_cj > 0:
        dg = eff_cj * max(w, h)
        cx += rng.uniform(-dg, dg)
        cy += rng.uniform(-dg, dg)
    if eff_wh > 0:
        w = max(2.0, w * rng.uniform(1.0 - eff_wh, 1.0 + eff_wh))
        h = max(2.0, h * rng.uniform(1.0 - eff_wh, 1.0 + eff_wh))
    if eff_ang > 0:
        ang += math.radians(rng.uniform(-eff_ang, eff_ang))
        while ang >= math.pi / 2.0:
            ang -= math.pi
        while ang < -math.pi / 2.0:
            ang += math.pi
    return (cx, cy, w, h, ang), ex


def _pick_knn_indices(polys_all, sc: float, k: int, rng) -> list[int]:
    """从同图建筑中按空间最近邻链选出 k 个聚簇索引。"""
    if k >= len(polys_all):
        return list(range(len(polys_all)))
    cents = []
    for pi in range(len(polys_all)):
        bx = min_area_rect([(p[0] * sc, p[1] * sc) for p in polys_all[pi]])
        cents.append((bx[0], bx[1]))
    picked = [rng.randrange(len(polys_all))]
    rest = [i for i in range(len(polys_all)) if i != picked[0]]
    while len(picked) < k and rest:
        cx = sum(cents[i][0] for i in picked) / len(picked)
        cy = sum(cents[i][1] for i in picked) / len(picked)
        rest.sort(key=lambda i: (cents[i][0] - cx) ** 2 + (cents[i][1] - cy) ** 2)
        top = rest[:max(1, min(len(rest), 3))]
        pick = top[rng.randrange(len(top))]
        picked.append(pick)
        rest.remove(pick)
    return picked


class MultiRegionDataset(Dataset):
    """支持 multi / perbox(+neighbor_prompt) / cluster_perbox 三种格式的数据集。"""

    def __init__(self, coco_path, img_root, image_processor, tokenizer,
                 n_regions=8, global_res=256, local_res=128, expand=1.45,
                 samples_per_tile=4, max_length=2560, seed=0,
                 min_region_side=4.0, max_side=2048, min_regions=1,
                 global_mode='focus', two_scale=True, focus_margin=0.2,
                 focus_min_side=128, sort_spatial=True, head_mode='concat', box_mode='rbox',
                 expand_range=None, center_jitter=0.0, wh_jitter=0.0, angle_jitter_deg=0.0, jitter_prob=1.0,
                 clip_target=False,
                 n_pool=32, sample_mode='random', coarse_res=128,
                 data_format='multi', var_n=0.0,
                 neighbor_prompt=False, neighbor_k=3, neighbor_box_k=4,
                 use_memory_map=False, use_excl_mask=False,
                 in_crop_neighbors=False, excl_margin=2,
                 target_map_mode='edge', excl_mode='erode',
                 excl_margin_px=1.0, nbr_jitter_px=0.0, var_cluster_k=False,
                 tile_bld_lo=None, tile_bld_hi=None,
                 dense_excl_thresh=0, dense_nbr_close_px=0.0,
                 group_k=4,
                 use_ngp_aux=False,
                 ram_cache=False,
                 det_views=None, det_prob=0.0,
                 box_source='dp20', raw_coco_path=None,
                 neighbor_box_source='dp20', nbr_drop_prob=0.10,
                 nbr_wh_jitter=None, nbr_ang_jitter=None,
                 contact_weight_alpha=0.0, occlude_nbr_prob=0.0, min_nbr_occ=0.0,
                 pe_k=0):
        self.img_root = img_root
        self.tok = tokenizer
        self.ip = image_processor                      # 局部 128
        self.n_regions = n_regions
        self.global_res = global_res
        self.local_res = local_res
        self.expand = expand
        # 打破"恒定外接框"捷径：训练期在外扩比与裁片中心上做抖动
        self.expand_range = tuple(expand_range) if expand_range else None
        self.center_jitter = float(center_jitter)
        self.wh_jitter = float(wh_jitter)
        self.angle_jitter_deg = float(angle_jitter_deg)
        self.jitter_prob = float(jitter_prob)
        self.clip_target = bool(clip_target)
        self.samples_per_tile = samples_per_tile
        self.max_length = max_length
        self.min_region_side = min_region_side
        self.min_regions = min(min_regions, n_regions)
        self.global_mode = global_mode          # 'focus'=目标区域窗口 / 'whole'=整幅
        self.two_scale = two_scale              # 额外加 128² 整幅粗尺度块
        self.focus_margin = focus_margin
        self.focus_min_side = focus_min_side
        # 裁剪几何：rbox=最小外接旋转框 / hbox=水平轴对齐框
        self.box_mode = str(box_mode)
        self.sort_spatial = sort_spatial
        self.head_mode = head_mode      # 'concat'=拼接 / 'pos'=位置 / 'msa'=聚合器压缩
        self.n_pool = n_pool
        self.sample_mode = sample_mode   # 'random'=均匀随机 / 'knn'=空间最近邻聚簇
        # 'multi' / 'perbox' / 'cluster_perbox'
        self.data_format = data_format
        self.var_n = float(var_n)
        self.coarse_res = int(coarse_res)
        self.n_coarse_tokens = (self.coarse_res // 16) ** 2 if two_scale else 0
        self.max_side = max_side
        self.n_global_tokens = (global_res // 16) ** 2
        self.n_local_tokens = (local_res // 16) ** 2
        # 方案二：同局部坐标系邻框 + 已提取邻轮廓文本条件
        self.neighbor_prompt = bool(neighbor_prompt)
        self.neighbor_k = int(neighbor_k)
        self.neighbor_box_k = int(neighbor_box_k)
        self.use_memory_map = bool(use_memory_map)
        self.use_excl_mask = bool(use_excl_mask)
        self.in_crop_neighbors = bool(in_crop_neighbors)
        self.excl_margin = int(excl_margin)
        self.target_map_mode = str(target_map_mode)
        self.excl_mode = str(excl_mode)
        self.excl_margin_px = float(excl_margin_px)
        self.nbr_jitter_px = float(nbr_jitter_px)
        # J11: 邻居框来源 / 丢邻居概率 / 邻居 wh、ang 抖动幅度（None = 旧行为：nbr2 0.14/0.08，其它 0.08/0）
        self.neighbor_box_source = str(neighbor_box_source)
        self.nbr_drop_prob = float(nbr_drop_prob)
        self.nbr_wh_jitter = None if nbr_wh_jitter is None else float(nbr_wh_jitter)
        self.nbr_ang_jitter = None if nbr_ang_jitter is None else float(nbr_ang_jitter)
        # D1 (GPT 20261220): 按目标边“贴邻居真实边界”的弧长比例加权实例损失
        self.contact_weight_alpha = float(contact_weight_alpha)
        # 遮挡增强: 以该概率把裁片上其它楼的框区域涂黑（两臂同分布）
        self.occlude_nbr_prob = float(occlude_nbr_prob)
        # 只保留“邻居重叠较多”的样本（中央 88x88 邻框占用格数 >= 阈值）；0 = 不过滤
        self.min_nbr_occ = float(min_nbr_occ)
        # PairExchange: 每样本额外带 K 个邻居裁片（0=关）
        self.pe_k = int(pe_k)
        self.var_cluster_k = bool(var_cluster_k)
        self.tile_bld_lo = int(tile_bld_lo) if tile_bld_lo is not None else None
        self.tile_bld_hi = int(tile_bld_hi) if tile_bld_hi is not None else None
        self.dense_excl_thresh = int(dense_excl_thresh)
        self.dense_nbr_close_px = float(dense_nbr_close_px)
        self.group_k = int(group_k)
        self.use_ngp_aux = bool(use_ngp_aux)
        # A1：真实检测框视图。det_views[iid] = [{gt_idx, box, score, iou, vis}, ...]，按 det_prob 概率替代 GT+jitter 视图
        self.det_views = det_views
        self.det_prob = float(det_prob)
        if det_views:
            print(f'[MultiRegion:det_views] {len(det_views)} tiles with det views, det_prob={self.det_prob}',
                  flush=True)

        if two_scale:
            self.ip_coarse = VectorLLMImageProcessor(
                do_resize=True, do_rescale=True, do_normalize=False,
                do_convert_rgb=True, pre_resize_size=None,
                resized_size=self.coarse_res, patch_size=16)
        if global_res != local_res:
            self.ip_global = VectorLLMImageProcessor(
                do_resize=True, do_rescale=True, do_normalize=False,
                do_convert_rgb=True, pre_resize_size=None,
                resized_size=global_res, patch_size=16)
        else:
            # 128² Focus 块仍使用 pre_resize_size=None（与 ip_coarse 同款直缩）
            self.ip_global = VectorLLMImageProcessor(
                do_resize=True, do_rescale=True, do_normalize=False,
                do_convert_rgb=True, pre_resize_size=None,
                resized_size=global_res, patch_size=16)

        coco = json.load(open(coco_path))
        by_img = {}
        by_img_aid = {}
        for ann in coco['annotations']:
            poly = segmentation_to_polygon(ann.get('segmentation'))
            if poly and len(poly) >= 3:
                xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
                if (max(xs) - min(xs)) < min_region_side or (max(ys) - min(ys)) < min_region_side:
                    continue
                by_img.setdefault(ann['image_id'], []).append(poly)
                by_img_aid.setdefault(ann['image_id'], []).append(ann.get('id'))
        files = {x['id']: x['file_name'] for x in coco['images']}
        self.files, self.polys = {}, {}
        self.polys_ids = {}
        for iid, polys in by_img.items():
            nb = len(polys)
            if nb < self.min_regions:
                continue
            if self.tile_bld_lo is not None and nb < self.tile_bld_lo:
                continue
            if self.tile_bld_hi is not None and nb > self.tile_bld_hi:
                continue
            self.files[iid] = files[iid]
            self.polys[iid] = polys
            self.polys_ids[iid] = by_img_aid[iid]
        self.ids = sorted(self.files)
        # J8: 裁剪基础框来源。'dp20'=原行为（DP20 简化轮廓 min_area_rect）；'raw'=RAW 多边形 min_area_rect（目标顶点仍用 DP20）
        self.box_source = str(box_source)
        self.raw_boxes = None
        if self.box_source == 'raw':
            if not raw_coco_path:
                raise ValueError("box_source=raw requires raw_coco_path (precomputed boxes json)")
            _rb = json.load(open(raw_coco_path))
            _boxes = _rb.get('boxes', _rb) if isinstance(_rb, dict) else _rb
            self.raw_boxes = {}
            n_miss = 0
            for iid in self.ids:
                arr = _boxes.get(str(iid))
                if arr is None or len(arr) != len(self.polys[iid]):
                    raise ValueError(f'raw boxes mismatch image {iid}: '
                                     f'{None if arr is None else len(arr)} vs {len(self.polys[iid])}')
                self.raw_boxes[iid] = [None if b is None else tuple(float(v) for v in b) for b in arr]
                n_miss += sum(1 for b in arr if b is None)
            print(f'[box_source=raw] tiles={len(self.ids)} '
                  f'boxes={sum(len(v) for v in self.raw_boxes.values())} missing={n_miss}', flush=True)
        self.poly_aabbs = {
            iid: [(min(p[0] for p in poly), min(p[1] for p in poly),
                   max(p[0] for p in poly), max(p[1] for p in poly)) for poly in plist]
            for iid, plist in self.polys.items()
        }
        self.seed = seed
        self._ram_mmap = None
        self._ram_meta = {}
        print(f'[MultiRegion:{self.data_format}] n_regions<={n_regions} 可用瓦片 {len(self.ids)} '
              f'(box_mode={self.box_mode}, nbr={self.neighbor_prompt})', flush=True)
        if not self.ids:
            raise ValueError(f'没有满足 n_regions={n_regions} 的样本')
        if ram_cache:
            _dims = {x['id']: (int(x.get('width', 1024)), int(x.get('height', 1024))) for x in coco['images']}
            self._build_ram_cache(_dims)

    def _build_ram_cache(self, coco_dims: dict):
        """Preload raw decoded RGB images into a shared anonymous RAM mmap (zero disk cache, fork CoW safe)."""
        import mmap
        import threading
        import time as _t
        from concurrent.futures import ThreadPoolExecutor
        from PIL import Image
        import numpy as np

        t0 = _t.time()
        est = 0
        for iid in self.ids:
            w, h = coco_dims.get(iid, (1024, 1024))
            if max(w, h) > self.max_side:
                sc = self.max_side / max(w, h)
                w, h = int(w * sc), int(h * sc)
            est += max(1, w) * max(1, h) * 3
        cap = int(est * 1.02) + (64 << 20)
        buf = mmap.mmap(-1, cap, flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
        lock = threading.Lock()
        cursor = [0]
        meta = {}

        def _load_one(iid):
            path = osp.join(self.img_root, self.files[iid])
            img = Image.open(path).convert('RGB')
            sc = 1.0
            if max(img.size) > self.max_side:
                sc = self.max_side / max(img.size)
                img = img.resize((int(img.size[0] * sc), int(img.size[1] * sc)), Image.BICUBIC)
            arr = np.ascontiguousarray(img, dtype=np.uint8)
            h, w, _ = arr.shape
            raw = arr.tobytes()
            n = len(raw)
            with lock:
                off = cursor[0]
                if off + n > cap:
                    raise MemoryError(f"RAM cache buffer overflow: {off + n} > {cap}")
                cursor[0] = off + n
                meta[iid] = (off, h, w, sc)
            buf[off:off + n] = raw

        with ThreadPoolExecutor(max_workers=16) as ex:
            for _ in ex.map(_load_one, self.ids):
                pass
        self._ram_mmap = buf
        self._ram_meta = meta
        print(f'[MultiRegion:ram_cache] preloaded {len(meta)} tiles '
              f'({cursor[0] / (1024**3):.2f} GiB anonymous mmap) in {_t.time() - t0:.1f}s', flush=True)

    def __len__(self):
        return len(self.ids) * self.samples_per_tile

    def _load_image(self, iid):
        from PIL import Image
        if self._ram_mmap is not None:
            m = self._ram_meta.get(iid)
            if m is not None:
                off, h, w, sc = m
                import numpy as np
                arr = np.frombuffer(self._ram_mmap, dtype=np.uint8, count=h * w * 3, offset=off).reshape(h, w, 3)
                return Image.fromarray(arr, mode='RGB'), sc
        path = osp.join(self.img_root, self.files[iid])
        img = Image.open(path).convert('RGB')
        sc = 1.0
        if max(img.size) > self.max_side:
            sc = self.max_side / max(img.size)
            img = img.resize((int(img.size[0] * sc), int(img.size[1] * sc)), Image.BICUBIC)
        return img, sc

    def _marker(self, i, n_local, box=None, img_size=None):
        """局部区域标记。head_mode='pos' 时附加该区域在整幅瓦片中的归一化格点位置。"""
        if self.head_mode == 'pos' and box is not None and img_size is not None:
            W, H = img_size
            gx = int(min(15, max(0, round(box[0] / W * 16))))
            gy = int(min(15, max(0, round(box[1] / H * 16))))
            pos = f'<x{gx}><y{gy}>'
            return (f'Local region {i + 1} at {pos}: ' + '<pixel>' * n_local + '\n')
        return f'Local region {i + 1}: ' + '<pixel>' * n_local + '\n'

    def _encode_perbox_sample(self, head: str, coords: str, crop, extra: dict | None = None):
        """将单目标逐框头文本 + 规范坐标编码为张量样本（仅监督坐标与结尾 <|im_end|>）。"""
        text = head + coords + '\n' + '<|im_end|>'
        ids_all = self.tok(text, add_special_tokens=False)['input_ids']
        if len(ids_all) > self.max_length:
            return None
        ids = torch.tensor(ids_all, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        pos = len(self.tok(head, add_special_tokens=False)['input_ids'])
        cid = self.tok(coords + '\n', add_special_tokens=False)['input_ids']
        end = min(pos + len(cid), len(labels))
        if end <= pos:
            return None
        labels[pos:end] = torch.tensor(cid[:end - pos], dtype=torch.long)
        pos += len(cid)
        if pos < len(labels):
            labels[pos] = self.tok.convert_tokens_to_ids('<|im_end|>')
        out = dict(
            pixel_values=torch.stack([self.ip(crop, return_tensors='pt')['pixel_values'][0]]),
            n_regions=1,
            input_ids=ids,
            labels=labels,
            attention_mask=torch.ones(len(ids), dtype=torch.long),
        )
        if extra:
            out.update(extra)
        return out

    @staticmethod
    def _contact_ratio(target_poly, other_polys, tfm, grid=128, near=3.0, n_samp=64):
        """D1: 目标多边形边界上“到最近邻居多边形 <= near 格”的弧长比例 c (crop 128 网格)."""
        import numpy as np, cv2
        if not other_polys or tfm is None or not tfm.get('ok', True):
            return 0.0
        c0, s0 = np.cos(tfm['angle']), np.sin(tfm['angle'])
        R = np.array([[c0, -s0], [s0, c0]])
        size = np.asarray(tfm['size'], dtype=float)
        cen = np.asarray(tfm['c'], dtype=float)

        def to_crop(poly):
            p = np.asarray(poly, dtype=float)
            return ((p - cen) @ R / size + 0.5) * grid

        m = np.zeros((grid, grid), np.uint8)
        for op in other_polys:
            q = to_crop(op)
            if len(q) >= 3:
                cv2.fillPoly(m, [np.rint(q).astype(np.int32)], 1)
        if m.max() == 0:
            return 0.0
        dist = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 3)
        t = to_crop(target_poly)
        if len(t) < 3:
            return 0.0
        # 等弧长采样 n_samp 点
        closed = np.vstack([t, t[:1]])
        seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        tot = seg.sum()
        if tot <= 1e-6:
            return 0.0
        cum = np.r_[0.0, np.cumsum(seg)]
        s = (np.arange(n_samp) + 0.5) / n_samp * tot
        xs = np.interp(s, cum, closed[:, 0]); ys = np.interp(s, cum, closed[:, 1])
        xi = np.clip(np.floor(xs).astype(int), 0, grid - 1); yi = np.clip(np.floor(ys).astype(int), 0, grid - 1)
        d = dist[yi, xi]
        return float((d <= near).mean())

    def _build_v3_extras(self, other_polys, other_boxes, target_poly, target_box, expand_val, tfm,
                         other_aabbs=None, excl_active=True):
        """为 VectorSep-v3/v3.1 构造空间记忆图 memory_maps 与排斥损失掩码 excl_mask。"""
        import numpy as np
        extra = {}
        if self.use_memory_map:
            if self.target_map_mode == 'sdf_voronoi_poly':
                # Polygon-exact neighbour occupancy. A rotated *box* over-states
                # a neighbour's occupied area by ~22.6% on GZDA (44.1% of
                # buildings fill under 80% of their own box), which makes the
                # repulsion signal push the target away from empty space. GT
                # polygons are available at training time, so use them.
                import sys as _sys
                import os.path as _osp
                _here = _osp.dirname(_osp.dirname(_osp.dirname(_osp.abspath(__file__))))
                _tmp = _osp.join(_here, 'tools', '_tmp')
                if _tmp not in _sys.path:
                    _sys.path.insert(0, _tmp)
                from neighbor_polygon import build_polygon_spatial_maps
                mm = build_polygon_spatial_maps(target_box, other_polys, tfm,
                                                expand=expand_val, out_size=64)
                extra['memory_maps'] = torch.from_numpy(mm).float()
            elif self.target_map_mode == 'occam_nbr2':
                from .instance_memory import build_occam_nbr2_maps
                mm = build_occam_nbr2_maps(target_box, other_boxes, tfm, expand=expand_val, out_size=128)
                extra['memory_maps'] = torch.from_numpy(mm).float()
            elif self.target_map_mode == 'occam_nbr3':
                from .instance_memory import build_occam_nbr3_maps
                mm = build_occam_nbr3_maps(target_box, other_boxes, tfm, expand=expand_val, out_size=128)
                extra['memory_maps'] = torch.from_numpy(mm).float()
            elif self.target_map_mode == 'occam_clean':
                from .instance_memory import build_occam_spatial_maps
                mm = build_occam_spatial_maps(target_box, other_boxes, tfm, expand=expand_val, out_size=128)
                extra['memory_maps'] = torch.from_numpy(mm).float()
            elif self.target_map_mode == 'occam_nbr2_64':
                # Same pure-neighbour prior as occam_nbr2 but at 64x64, the size
                # InstanceMemory expects (its 8x8 pooling assumes 64 input).
                from .instance_memory import build_occam_nbr2_maps
                mm = build_occam_nbr2_maps(target_box, other_boxes, tfm,
                                           expand=expand_val, out_size=64)
                extra['memory_maps'] = torch.from_numpy(mm).float()
            elif self.target_map_mode == 'sdf_voronoi':
                from .instance_memory import build_multibox_spatial_maps
                mm = build_multibox_spatial_maps(target_box, other_boxes, tfm, expand=expand_val, out_size=64)
                extra['memory_maps'] = torch.from_numpy(mm).float()
            else:
                from .neighbor_prompt import rasterize_neighbor_boxes_crop
                occ = rasterize_neighbor_boxes_crop(other_boxes, tfm, out_size=64)
                if self.target_map_mode == 'sdf':
                    from .instance_memory import rbox_target_sdf_map
                    edge = rbox_target_sdf_map(64, 64, target_box, transform=tfm, expand=expand_val)
                else:
                    from .instance_memory import rbox_edge_map
                    edge = rbox_edge_map(64, 64, target_box, expand=expand_val, width=2)
                extra['memory_maps'] = torch.from_numpy(np.stack([occ, edge], axis=0)).float()
        if self.use_excl_mask:
            if not excl_active:
                extra['excl_mask'] = np.zeros((128, 128), dtype=np.float32)
                extra['excl_mask'] = torch.from_numpy(extra['excl_mask']).float()
            elif self.excl_mode == 'sdf_sym':
                from .neighbor_prompt import rasterize_neighbor_sdf_grid
                mask = rasterize_neighbor_sdf_grid(
                    other_polys, target_poly, tfm, grid=128,
                    margin_px=self.excl_margin_px, other_aabbs=other_aabbs)
                extra['excl_mask'] = torch.from_numpy(mask).float()
            else:
                from .neighbor_prompt import rasterize_neighbor_interior_grid
                mask = rasterize_neighbor_interior_grid(
                    other_polys, target_poly, tfm, grid=128, margin=self.excl_margin,
                    other_aabbs=other_aabbs)
                extra['excl_mask'] = torch.from_numpy(mask).float()
        if self.use_ngp_aux:
            from .instance_memory import rasterize_ngp_aux_targets
            aux_t = rasterize_ngp_aux_targets(target_poly, other_polys, tfm, out_size=64, other_aabbs=other_aabbs)
            extra['ngp_aux'] = torch.from_numpy(aux_t).float()
        return extra

    def _build(self, iid, rng):
        """构造多框联合样本（方案 B）；失败返回 None。"""
        img, sc = self._load_image(iid)
        polys_all = self.polys[iid]
        want = self.n_regions
        if self.var_n > 0 and rng.random() < self.var_n:
            want = rng.randint(1, self.n_regions)
        k = min(want, len(polys_all))
        if self.sample_mode == 'knn' and k < len(polys_all):
            picked = _pick_knn_indices(polys_all, sc, k, rng)
        else:
            picked = rng.sample(range(len(polys_all)), k)
        cand = []
        for pi in picked:
            poly = [(p[0] * sc, p[1] * sc) for p in polys_all[pi]]
            cand.append((_poly_to_box(poly, self.box_mode), poly))
        if self.sort_spatial:
            cand.sort(key=lambda bp: (round(bp[0][1], 1), round(bp[0][0], 1)))
        crops, tfms, polys, boxes_local = [], [], [], []
        for box, poly in cand:
            jbox, ex = _sample_crop_box(box, rng, self.expand, self.expand_range, self.center_jitter)
            crop, tfm = fast_rbox_crop(img, jbox, expand=ex)
            if crop is None:
                return None
            crops.append(crop); tfms.append(tfm); polys.append(poly); boxes_local.append(box)
        target, n = polygons_to_interleaved_target(polys, tfms)
        if n != k or n < 1:
            return None

        if self.global_mode == 'focus':
            g_img = _focus_crop(img, boxes_local, self.focus_margin, self.focus_min_side)
        else:
            g_img = img
        if self.head_mode == 'msa':
            head = ('<|im_start|>user\nScene context: ' + '<pixel>' * self.n_pool + '\n'
                    f'Generate all {n} polygons in their labeled local regions. '
                    f'Use each local {self.local_res} by {self.local_res} grid and close every polygon.\n')
        elif self.two_scale:
            head = ('<|im_start|>user\nScene image: ' + '<pixel>' * self.n_coarse_tokens + '\n')
            head += ('Focus region: ' + '<pixel>' * self.n_global_tokens + '\n'
                     f'Generate all {n} polygons in their labeled local regions. '
                     f'Use each local {self.local_res} by {self.local_res} grid and close every polygon.\n')
        else:
            head = '<|im_start|>user\nGlobal image: ' + '<pixel>' * self.n_global_tokens + '\n'
            head += (f'Generate all {n} polygons in their labeled local regions. '
                     f'Use each local {self.local_res} by {self.local_res} grid and close every polygon.\n')
        text = head
        parts = target.split('\n')
        for i, part in enumerate(parts):
            bx = boxes_local[i] if i < len(boxes_local) else None
            text += self._marker(i, self.n_local_tokens, bx, img.size) + part + '\n'
        text += '<|im_end|><|im_start|>assistant\n'
        ids_all = self.tok(text, add_special_tokens=False)['input_ids']
        if len(ids_all) > self.max_length:
            return None
        ids = torch.tensor(ids_all, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        pos = len(self.tok(head, add_special_tokens=False)['input_ids'])
        for i, part in enumerate(parts):
            bx = boxes_local[i] if i < len(boxes_local) else None
            marker = self._marker(i, self.n_local_tokens, bx, img.size)
            pos += len(self.tok(marker, add_special_tokens=False)['input_ids'])
            part_ids = self.tok(part + '\n', add_special_tokens=False)['input_ids']
            end = min(pos + len(part_ids), len(labels))
            if end > pos:
                labels[pos:end] = torch.tensor(part_ids[:end - pos], dtype=torch.long)
            pos += len(part_ids)
        if pos < len(labels):
            labels[pos] = self.tok.convert_tokens_to_ids('<|im_end|>')

        pv_local = [self.ip(c, return_tensors='pt')['pixel_values'][0] for c in crops]
        pv_global = self.ip_global(g_img, return_tensors='pt')['pixel_values'][0]
        out = dict(pixel_values=torch.stack(pv_local),
                   pixel_values_global=pv_global,
                   n_regions=n,
                   input_ids=ids, labels=labels,
                   attention_mask=torch.ones(len(ids), dtype=torch.long))
        if self.two_scale:
            out['pixel_values_coarse'] = self.ip_coarse(img, return_tensors='pt')['pixel_values'][0]
        return out

    PERBOX_INSTR = ('Please extract the regular vector contour of the central building '
                    'in the image, start from the left top corner and in clockwise.')

    def _occlude_nbr_boxes(self, crop, tfm, polys_all, sc, pi):
        import numpy as np, cv2
        from PIL import Image as _Image
        from .neighbor_prompt import _box5_corners
        from .rbox import tile_to_crop
        arr = np.asarray(crop).copy()
        for j in range(len(polys_all)):
            if j == pi:
                continue
            try:
                ob = _poly_to_box([(p[0] * sc, p[1] * sc) for p in polys_all[j]], self.box_mode)
            except Exception:
                continue
            pts = np.asarray(tile_to_crop(_box5_corners(ob), tfm), dtype=np.float32)
            cv2.fillPoly(arr, [np.rint(pts).astype(np.int32)], (0, 0, 0))
        return _Image.fromarray(arr)

    def _build_pe_pack(self, img, iid, polys_all, sc, pi, jbox, tfm):
        """PairExchange 数据包：目标(行0) + 按投影面积选的 K 个邻居裁片(行1..K)。"""
        import numpy as np
        import torch
        from .neighbor_prompt import _box5_corners, clip_poly_to_box
        from .instance_memory import filter_neighbor_boxes, build_occam_nbr2_maps
        from .rbox import fast_rbox_crop, tile_to_crop
        K = int(self.pe_k); G = K + 1
        others = []
        for j in range(len(polys_all)):
            if j == pi:
                continue
            if self.raw_boxes is not None and self.raw_boxes[iid][j] is not None:
                ob = tuple(float(v) for v in self.raw_boxes[iid][j])
            else:
                ob = _poly_to_box([(p[0] * sc, p[1] * sc) for p in polys_all[j]], self.box_mode)
            others.append(ob)
        tgt_obb = tuple(float(v) for v in jbox)
        W, H = float(tfm['size'][0]), float(tfm['size'][1])

        def parea(ob):
            try:
                pts = tile_to_crop(_box5_corners(ob), tfm)
                cl = clip_poly_to_box(pts, W, H)
                if len(cl) < 3:
                    return 0.0
                x = np.asarray(cl, dtype=np.float64)
                return float(abs(0.5 * np.sum(x[:, 0] * np.roll(x[:, 1], -1) - np.roll(x[:, 0], -1) * x[:, 1])))
            except Exception:
                return 0.0

        clean = list(filter_neighbor_boxes(tgt_obb, others))
        clean = sorted(clean, key=lambda b: -parea(b))[:K]

        crop_arr = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0]] * G, dtype=torch.float32)
        obb_arr = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0]] * G, dtype=torch.float32)
        crop_arr[0] = torch.tensor([float(tfm['c'][0]), float(tfm['c'][1]), W, H, float(tfm['angle'])])
        obb_arr[0] = torch.tensor([float(v) for v in tgt_obb])
        links = torch.full((G, K), -1, dtype=torch.long)
        pv_pad = None; mem_pad = None
        for i, nb in enumerate(clean):
            c_n, t_n = fast_rbox_crop(img, nb, expand=1.45)
            if c_n is None:
                continue
            pv = self.ip(c_n, return_tensors='pt')['pixel_values'][0]
            if pv_pad is None:
                pv_pad = torch.zeros(K, *pv.shape, dtype=pv.dtype)
                mem_pad = torch.zeros(K, 2, 128, 128, dtype=torch.float32)
            other_nb = [tgt_obb] + [b for b in others if b is not nb]
            mm = build_occam_nbr2_maps(nb, other_nb, t_n, expand=1.45, out_size=128)
            pv_pad[i] = pv
            mem_pad[i] = torch.from_numpy(mm).float()
            crop_arr[1 + i] = torch.tensor([float(t_n['c'][0]), float(t_n['c'][1]),
                                            float(t_n['size'][0]), float(t_n['size'][1]), float(t_n['angle'])])
            obb_arr[1 + i] = torch.tensor([float(v) for v in nb])
            links[0, i] = 1 + i
        if pv_pad is None:
            pv_pad = torch.zeros(K, 3, 224, 224, dtype=torch.float32)
            mem_pad = torch.zeros(K, 2, 128, 128, dtype=torch.float32)
        return {"pe_pv": pv_pad, "pe_mem": mem_pad, "pe_crop": crop_arr, "pe_obb": obb_arr, "pe_links": links}

    def _build_perbox(self, iid, rng, pi=None):
        """逐框格式样本（可选 neighbor_prompt 注入同坐标系邻框与已提取邻轮廓，方案二）。

        A1：当 det_views 提供且命中 det_prob 时，用配对的真实检测框当裁剪框（不再叠加 jitter），
        目标多边形仍是该检测框匹配到的 GT 多边形（按检测框自身局部坐标重新编码）。
        """
        img, sc = self._load_image(iid)
        polys_all = self.polys[iid]
        if not polys_all:
            return None
        det_view = None
        if self.det_views and self.det_prob > 0.0:
            cand = self.det_views.get(iid)
            if cand and rng.random() < self.det_prob:
                det_view = cand[rng.randrange(len(cand))]
        if det_view is not None:
            pi = int(det_view['gt_idx'])
            if pi < 0 or pi >= len(polys_all):
                return None
            poly = [(p[0] * sc, p[1] * sc) for p in polys_all[pi]]
            db = det_view['box']
            jbox = (float(db[0]) * sc, float(db[1]) * sc, float(db[2]) * sc,
                    float(db[3]) * sc, float(db[4]))
            if self.expand_range is not None:
                ex = float(rng.uniform(*self.expand_range))
            else:
                ex = float(self.expand)
        else:
            if pi is None:
                pi = rng.randrange(len(polys_all))
            poly = [(p[0] * sc, p[1] * sc) for p in polys_all[pi]]
            try:
                if self.raw_boxes is not None:
                    rb = self.raw_boxes[iid][pi]
                    if rb is None:
                        return None
                    box = (rb[0] * sc, rb[1] * sc, rb[2] * sc, rb[3] * sc, rb[4])
                else:
                    box = _poly_to_box(poly, self.box_mode)
            except Exception:
                return None
            jbox, ex = _sample_crop_box(box, rng, self.expand, self.expand_range, self.center_jitter, self.wh_jitter, self.angle_jitter_deg, jitter_prob=self.jitter_prob)
        crop, tfm = fast_rbox_crop(img, jbox, expand=ex)
        if crop is None:
            return None
        if self.occlude_nbr_prob > 0.0 and rng.random() < self.occlude_nbr_prob:
            try:
                crop = self._occlude_nbr_boxes(crop, tfm, polys_all, sc, pi)
            except Exception:
                pass
        target, n = polygons_to_interleaved_target([poly], [tfm],
                                                  clip_to_crop=self.clip_target)
        if n != 1:
            return None
        coords = target.split(': ', 1)[-1].strip()
        nbr_block = ''
        if self.neighbor_prompt:
            from .neighbor_prompt import build_spatial_neighbor_context, filter_crop_neighbors
            other_polys = [[(p[0] * sc, p[1] * sc) for p in polys_all[j]]
                           for j in range(len(polys_all)) if j != pi]
            other_boxes = []
            for op in other_polys:
                try:
                    ob = _poly_to_box(op, self.box_mode)
                    if self.nbr_jitter_px > 0:
                        ob = (ob[0] + rng.uniform(-self.nbr_jitter_px, self.nbr_jitter_px),
                              ob[1] + rng.uniform(-self.nbr_jitter_px, self.nbr_jitter_px),
                              max(2.0, ob[2] * (1.0 + rng.uniform(-0.1, 0.1))),
                              max(2.0, ob[3] * (1.0 + rng.uniform(-0.1, 0.1))), ob[4])
                    other_boxes.append(ob)
                except Exception:
                    pass
            true_nbrs = filter_crop_neighbors(other_polys, tfm)
            k_done = rng.randint(0, min(self.neighbor_k, len(true_nbrs))) if true_nbrs else 0
            done_nbrs = rng.sample(true_nbrs, k_done) if k_done > 0 else []
            nbr_block = build_spatial_neighbor_context(
                other_boxes, done_nbrs, tfm,
                max_boxes=self.neighbor_box_k, max_polys=self.neighbor_k)
        head = ('<|im_start|>user\n' + '<pixel>' * self.n_local_tokens + '\n'
                + nbr_block + self.PERBOX_INSTR + '<|im_end|>\n<|im_start|>assistant\n')
        extra = None
        if self.use_memory_map or self.use_excl_mask:
            j_idx = [j for j in range(len(polys_all)) if j != pi]
            op = [[(p[0] * sc, p[1] * sc) for p in polys_all[j]] for j in j_idx]
            raw_aabbs = self.poly_aabbs.get(iid)
            other_aabbs = ([(b[0] * sc, b[1] * sc, b[2] * sc, b[3] * sc)
                            for j, b in enumerate(raw_aabbs) if j != pi]
                           if raw_aabbs is not None else None)
            ob = []
            if self.use_memory_map:
                is_nbr_occam = self.target_map_mode in ('occam_clean', 'occam_nbr2', 'occam_nbr2_64')
                is_nbr2 = self.target_map_mode in ('occam_nbr2', 'occam_nbr2_64')
                wh_jit = self.nbr_wh_jitter if self.nbr_wh_jitter is not None else (0.14 if is_nbr2 else 0.08)
                ang_jit = self.nbr_ang_jitter if self.nbr_ang_jitter is not None else (0.08 if is_nbr2 else 0.0)
                for k_i, item_p in enumerate(op):
                    try:
                        # J11: 每个邻居固定抽 7 个标准均匀数（1 drop + 6 jitter），
                        # 换阈值/幅度不改变其它邻居的随机数消耗 -> 各 arm 可配对
                        u_drop = rng.random()
                        u = [rng.random() for _ in range(6)]
                        if is_nbr_occam and u_drop < self.nbr_drop_prob:
                            continue
                        if self.neighbor_box_source == 'raw' and self.raw_boxes is not None:
                            rb = self.raw_boxes[iid][j_idx[k_i]]
                            if rb is None:
                                continue
                            b_n = (rb[0] * sc, rb[1] * sc, rb[2] * sc, rb[3] * sc, rb[4])
                        else:
                            b_n = _poly_to_box(item_p, self.box_mode)
                        if self.nbr_jitter_px > 0:
                            jx, jy = u[0] * 2.0 - 1.0, u[1] * 2.0 - 1.0
                            jw0, jw1 = u[2] * 2.0 - 1.0, u[3] * 2.0 - 1.0
                            ja = u[4] * 2.0 - 1.0
                            b_n = (
                                b_n[0] + jx * self.nbr_jitter_px,
                                b_n[1] + jy * self.nbr_jitter_px,
                                max(2.0, b_n[2] * (1.0 + jw0 * wh_jit)),
                                max(2.0, b_n[3] * (1.0 + jw1 * wh_jit)),
                                b_n[4] + (ja * ang_jit if ang_jit > 0 else 0.0),
                            )
                        ob.append(b_n)
                    except Exception:
                        pass
            extra = self._build_v3_extras(op, ob, poly, jbox, ex, tfm, other_aabbs=other_aabbs)
            if self.contact_weight_alpha > 0:
                try:
                    c = self._contact_ratio(poly, op, tfm)
                    w = 1.0 + 0.5 * min(c / 0.25, 1.0)
                    extra['cweight'] = torch.tensor([float(w)], dtype=torch.float32)
                except Exception:
                    pass
            if self.min_nbr_occ > 0:
                mm_ = extra.get('memory_maps')
                if mm_ is None:
                    return None
                occ = float((mm_[0][16:112, 16:112] > 0.5).sum())
                if occ < self.min_nbr_occ:
                    return None
        if self.pe_k and self.pe_k > 0:
            try:
                extra.update(self._build_pe_pack(img, iid, polys_all, sc, pi, jbox, tfm))
            except Exception:
                return None
        return self._encode_perbox_sample(head, coords, crop, extra=extra)

    def _build_cluster_perbox(self, iid, rng):
        """方案一：Shared Focus 簇全景 + 全框坐标排布 → 单目标逐框输出。"""
        from .neighbor_prompt import format_cluster_focus_prompt
        img, sc = self._load_image(iid)
        polys_all = self.polys[iid]
        if not polys_all:
            return None
        if self.var_cluster_k and len(polys_all) >= 4:
            k = rng.randint(4, min(self.n_regions, len(polys_all)))
        else:
            k = min(self.n_regions, len(polys_all))
        picked = _pick_knn_indices(polys_all, sc, k, rng)
        cand = []
        for pi in picked:
            poly = [(p[0] * sc, p[1] * sc) for p in polys_all[pi]]
            try:
                cand.append((_poly_to_box(poly, self.box_mode), poly, pi))
            except Exception:
                pass
        if not cand:
            return None
        if self.sort_spatial:
            cand.sort(key=lambda bp: (round(bp[0][1], 1), round(bp[0][0], 1)))
        cluster_boxes = [b for b, _, _ in cand]
        focus_img, focus_rect = _focus_crop_box(
            img, cluster_boxes, self.focus_margin, self.focus_min_side)
        target_idx = rng.randrange(len(cand))
        t_box, t_poly, t_pi = cand[target_idx]
        jbox, ex = _sample_crop_box(t_box, rng, self.expand, self.expand_range, self.center_jitter)
        crop, tfm = fast_rbox_crop(img, jbox, expand=ex)
        if crop is None:
            return None
        target, n = polygons_to_interleaved_target([t_poly], [tfm])
        if n != 1:
            return None
        coords = target.split(': ', 1)[-1].strip()
        need_nbr = (self.in_crop_neighbors or self.use_memory_map or self.use_excl_mask)
        other_polys = ([[(p[0] * sc, p[1] * sc) for p in polys_all[j]]
                        for j in range(len(polys_all)) if j != t_pi]
                       if need_nbr else [])
        raw_aabbs = self.poly_aabbs.get(iid)
        other_aabbs = ([(b[0] * sc, b[1] * sc, b[2] * sc, b[3] * sc)
                        for j, b in enumerate(raw_aabbs) if j != t_pi]
                       if (need_nbr and raw_aabbs is not None) else None)
        excl_active = True
        if self.dense_excl_thresh > 0 and len(polys_all) < self.dense_excl_thresh:
            excl_active = False
        if excl_active and self.dense_nbr_close_px > 0 and raw_aabbs is not None:
            ta = raw_aabbs[t_pi]
            tx0, ty0, tx1, ty1 = ta[0] * sc, ta[1] * sc, ta[2] * sc, ta[3] * sc
            dp = self.dense_nbr_close_px
            excl_active = bool(other_aabbs and any(
                b[2] >= tx0 - dp and b[0] <= tx1 + dp and b[3] >= ty0 - dp and b[1] <= ty1 + dp
                for b in other_aabbs))
        gated_sparse = (self.dense_excl_thresh > 0 or self.dense_nbr_close_px > 0) and (not excl_active)
        other_boxes = []
        if (self.in_crop_neighbors or self.use_memory_map) and (not gated_sparse):
            for op in other_polys:
                try:
                    ob = _poly_to_box(op, self.box_mode)
                    if self.nbr_jitter_px > 0 and (self.dense_excl_thresh > 0 or self.dense_nbr_close_px > 0):
                        ob = (ob[0] + rng.uniform(-self.nbr_jitter_px, self.nbr_jitter_px),
                              ob[1] + rng.uniform(-self.nbr_jitter_px, self.nbr_jitter_px),
                              max(2.0, ob[2] * (1.0 + rng.uniform(-0.1, 0.1))),
                              max(2.0, ob[3] * (1.0 + rng.uniform(-0.1, 0.1))), ob[4])
                    other_boxes.append(ob)
                except Exception:
                    pass
        extra_nbr = ''
        if self.in_crop_neighbors and other_boxes:
            from .neighbor_prompt import neighbor_boxes_tokens
            extra_nbr = neighbor_boxes_tokens(other_boxes, tfm, max_boxes=self.neighbor_box_k)
        head = format_cluster_focus_prompt(
            cluster_boxes, focus_rect, target_idx,
            self.n_global_tokens, self.n_local_tokens, self.PERBOX_INSTR,
            extra_nbr=extra_nbr)
        pv_global = self.ip_global(focus_img, return_tensors='pt')['pixel_values'][0]
        extra = {'pixel_values_global': pv_global}
        if self.use_memory_map or self.use_excl_mask:
            extra.update(self._build_v3_extras(other_polys, other_boxes, t_poly, t_box, ex, tfm, other_aabbs=other_aabbs, excl_active=excl_active))
        return self._encode_perbox_sample(head, coords, crop, extra=extra)

    def _build_group_perbox(self, iid, rng):
        """V5.1 群组并行逐框样本：同邻域至多 group_k 栋建筑成组，各保留独立 perbox 视觉+多框空间先验+rbox_geom。"""
        img, sc = self._load_image(iid)
        polys_all = self.polys[iid]
        if not polys_all:
            return None
        k = min(self.group_k, len(polys_all))
        picked = _pick_knn_indices(polys_all, sc, k, rng)
        raw_aabbs = self.poly_aabbs.get(iid)
        head = ('<|im_start|>user\n' + '<pixel>' * self.n_local_tokens + '\n'
                + self.PERBOX_INSTR + '<|im_end|>\n<|im_start|>assistant\n')
        items = []
        for pi in picked:
            poly = [(p[0] * sc, p[1] * sc) for p in polys_all[pi]]
            try:
                box = _poly_to_box(poly, self.box_mode)
            except Exception:
                continue
            jbox, ex = _sample_crop_box(box, rng, self.expand, self.expand_range, self.center_jitter)
            crop, tfm = fast_rbox_crop(img, jbox, expand=ex)
            if crop is None:
                continue
            target, n = polygons_to_interleaved_target([poly], [tfm],
                                                  clip_to_crop=self.clip_target)
            if n != 1:
                continue
            coords = target.split(': ', 1)[-1].strip()
            extra = {}
            if self.use_memory_map or self.use_excl_mask:
                op = [[(p[0] * sc, p[1] * sc) for p in polys_all[j]]
                      for j in range(len(polys_all)) if j != pi]
                other_aabbs = ([(b[0] * sc, b[1] * sc, b[2] * sc, b[3] * sc)
                                for j, b in enumerate(raw_aabbs) if j != pi]
                               if raw_aabbs is not None else None)
                ob = []
                if self.use_memory_map:
                    for item_p in op:
                        try:
                            is_nbr2 = (self.target_map_mode == 'occam_nbr2')
                            if self.target_map_mode in ('occam_clean', 'occam_nbr2') and rng.random() < 0.10:
                                continue
                            b_n = _poly_to_box(item_p, self.box_mode)
                            if self.nbr_jitter_px > 0:
                                wh_jit = 0.14 if is_nbr2 else 0.08
                                ang_jit = 0.08 if is_nbr2 else (0.05 if self.target_map_mode == 'occam_clean' else 0.0)
                                b_n = (
                                    b_n[0] + rng.uniform(-self.nbr_jitter_px, self.nbr_jitter_px),
                                    b_n[1] + rng.uniform(-self.nbr_jitter_px, self.nbr_jitter_px),
                                    max(2.0, b_n[2] * (1.0 + rng.uniform(-wh_jit, wh_jit))),
                                    max(2.0, b_n[3] * (1.0 + rng.uniform(-wh_jit, wh_jit))),
                                    b_n[4] + (rng.uniform(-ang_jit, ang_jit) if ang_jit > 0 else 0.0),
                                )
                            ob.append(b_n)
                        except Exception:
                            pass
                extra.update(self._build_v3_extras(op, ob, poly, box, ex, tfm, other_aabbs=other_aabbs))
            extra['rbox_geom'] = torch.tensor(jbox, dtype=torch.float32)
            sample = self._encode_perbox_sample(head, coords, crop, extra=extra)
            if sample is not None:
                items.append(sample)
        return {'group_items': items} if items else None

    def __getitem__(self, index):
        tile_i = index // self.samples_per_tile
        attempt = index % self.samples_per_tile
        for k in range(12):
            iid = self.ids[(tile_i + k * 7919) % len(self.ids)]
            rng = random.Random((self.seed * 1_000_003) ^ (iid * 31) ^ (attempt * 7 + k))
            if self.data_format == 'perbox':
                s = self._build_perbox(iid, rng)
            elif self.data_format == 'group_perbox':
                s = self._build_group_perbox(iid, rng)
            elif self.data_format == 'cluster_perbox':
                s = self._build_cluster_perbox(iid, rng)
            else:
                s = self._build(iid, rng)
            if s is not None:
                return s
        raise RuntimeError(f'无法为 index={index} 构造有效多区域样本')


def _focus_crop_box(img, boxes, margin=0.2, min_side=128):
    """由 N 个旋转框/水平框求外接窗口，返回 (裁剪图, (x0, y0, x1, y1))。"""
    import math
    W, H = img.size
    pts = []
    for cx, cy, w, h, th in boxes:
        c, s = math.cos(th), math.sin(th)
        for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
            pts.append((cx + c * dx - s * dy, cy + s * dx + c * dy))
    x0 = min(p[0] for p in pts); x1 = max(p[0] for p in pts)
    y0 = min(p[1] for p in pts); y1 = max(p[1] for p in pts)
    mx = (x1 - x0) * margin; my = (y1 - y0) * margin
    x0, x1, y0, y1 = x0 - mx, x1 + mx, y0 - my, y1 + my
    cw, ch = x1 - x0, y1 - y0
    if cw < min_side:
        c = (x0 + x1) / 2; x0, x1 = c - min_side / 2, c + min_side / 2
    if ch < min_side:
        c = (y0 + y1) / 2; y0, y1 = c - min_side / 2, c + min_side / 2
    x0 = max(0, x0); y0 = max(0, y0); x1 = min(W, x1); y1 = min(H, y1)
    if x1 - x0 < min_side:
        if x0 <= 0:
            x1 = min(W, x0 + min_side)
        else:
            x0 = max(0, x1 - min_side)
    if y1 - y0 < min_side:
        if y0 <= 0:
            y1 = min(H, y0 + min_side)
        else:
            y0 = max(0, y1 - min_side)
    x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return img, (0, 0, W, H)
    return img.crop((x0, y0, x1, y1)), (x0, y0, x1, y1)


def _focus_crop(img, boxes, margin=0.2, min_side=128):
    """兼容旧接口：只返回裁剪后的 Focus 图像。"""
    return _focus_crop_box(img, boxes, margin=margin, min_side=min_side)[0]
