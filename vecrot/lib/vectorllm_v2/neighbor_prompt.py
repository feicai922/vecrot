"""邻域几何文本条件（方案一共享前缀 & 方案二同坐标系邻框/邻轮廓）。

核心原则：上下文不用黑盒跨注意力注入，直接翻译成模型原生 `<xN><yN>` 词表坐标，
与输出共享同一 128×128 网格语义。
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from .rbox import crop_to_tile, tile_to_crop

_ERODE_KERNELS = {}

GRID = 128


def clip_poly_to_box(poly: Sequence[Tuple[float, float]],
                     w: float, h: float) -> List[Tuple[float, float]]:
    """Sutherland–Hodgman 多边形-矩形裁剪：只留框内部分（框外顶点丢弃）。"""
    def inside(p, edge):
        x, y = p
        if edge == 0:
            return x >= 0
        if edge == 1:
            return x <= w
        if edge == 2:
            return y >= 0
        return y <= h

    def intersect(p1, p2, edge):
        (x1, y1), (x2, y2) = p1, p2
        if edge == 0:
            t = (0 - x1) / (x2 - x1) if x2 != x1 else 0
            return (0.0, y1 + t * (y2 - y1))
        if edge == 1:
            t = (w - x1) / (x2 - x1) if x2 != x1 else 0
            return (w, y1 + t * (y2 - y1))
        if edge == 2:
            t = (0 - y1) / (y2 - y1) if y2 != y1 else 0
            return (x1 + t * (x2 - x1), 0.0)
        t = (h - y1) / (y2 - y1) if y2 != y1 else 0
        return (x1 + t * (x2 - x1), h)

    pts = list(poly)
    if len(pts) < 3:
        return []
    for edge in range(4):
        out = []
        for i in range(len(pts)):
            cur, prev = pts[i], pts[i - 1]
            if inside(cur, edge):
                if not inside(prev, edge):
                    out.append(intersect(prev, cur, edge))
                out.append(cur)
            elif inside(prev, edge):
                out.append(intersect(prev, cur, edge))
        pts = out
        if not pts:
            return []
    return pts


def _clamp_grid(val: float, size: float, grid_size: int = GRID) -> int:
    if size <= 0:
        return 0
    return min(max(int(round(val / size * grid_size - 0.5)), 0), grid_size - 1)


def _box5_corners(box5: Sequence[float]) -> List[Tuple[float, float]]:
    cx, cy, w, h, th = [float(v) for v in box5]
    c, s = math.cos(th), math.sin(th)
    return [
        (cx + c * dx - s * dy, cy + s * dx + c * dy)
        for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))
    ]


def _box5_to_crop_aabb(box5: Sequence[float], transform: dict, min_px: float = 4.0):
    """把瓦片系 5 元组框映射到裁剪框内 AABB，返回 (dist_sq, u0, v0, u1, v1) 或 None。"""
    if not transform.get("ok"):
        return None
    W, H = transform["size"]
    pts = tile_to_crop(_box5_corners(box5), transform)
    u0 = max(0.0, min(p[0] for p in pts))
    u1 = min(float(W), max(p[0] for p in pts))
    v0 = max(0.0, min(p[1] for p in pts))
    v1 = min(float(H), max(p[1] for p in pts))
    if (u1 - u0) < min_px or (v1 - v0) < min_px:
        return None
    cu, cv = (u0 + u1) / 2.0 - W / 2.0, (v0 + v1) / 2.0 - H / 2.0
    return (cu * cu + cv * cv, u0, v0, u1, v1)


def neighbor_boxes_tokens(other_boxes: Sequence[Sequence[float]],
                          transform: dict, max_boxes: int = 4,
                          min_px: float = 4.0) -> str:
    """将落入当前裁剪框内的邻居框转为当前 128 网格坐标串（无交叠返回空串）。"""
    if not other_boxes or not transform.get("ok") or max_boxes <= 0:
        return ""
    W, H = transform["size"]
    hits = []
    for b in other_boxes:
        res = _box5_to_crop_aabb(b, transform, min_px=min_px)
        if res is not None:
            hits.append(res)
    if not hits:
        return ""
    hits.sort(key=lambda x: x[0])
    parts = []
    for _, u0, v0, u1, v1 in hits[:max_boxes]:
        gx0, gy0 = _clamp_grid(u0, W), _clamp_grid(v0, H)
        gx1, gy1 = _clamp_grid(u1, W), _clamp_grid(v1, H)
        parts.append(f"<x{gx0}><y{gy0}><x{gx1}><y{gy1}>")
    return "Neighbor boxes in crop: " + "; ".join(parts) + "\n"


def filter_crop_neighbors(polys: Sequence[Sequence[Tuple[float, float]]],
                          transform: dict,
                          min_px: float = 4.0) -> List[Sequence[Tuple[float, float]]]:
    """筛选并按距离裁剪中心升序返回真正落入当前裁剪框内的邻居多边形。"""
    if not polys or not transform.get("ok"):
        return []
    W, H = transform["size"]
    scored = []
    for poly in polys:
        if len(poly) < 3:
            continue
        clipped = clip_poly_to_box(tile_to_crop(poly, transform), W, H)
        if len(clipped) < 3:
            continue
        xs = [p[0] for p in clipped]
        ys = [p[1] for p in clipped]
        if (max(xs) - min(xs)) < min_px or (max(ys) - min(ys)) < min_px:
            continue
        cx = sum(xs) / len(xs) - W / 2.0
        cy = sum(ys) / len(ys) - H / 2.0
        scored.append((cx * cx + cy * cy, poly))
    scored.sort(key=lambda x: x[0])
    return [p for _, p in scored]


def neighbor_grid_tokens(neighbor_poly: Sequence[Tuple[float, float]],
                         transform: dict, max_side: int = 8) -> str:
    """邻居多边形 → 当前裁剪框 128 网格 token 串。框外/退化返回 ""（该邻居跳过）。"""
    if not transform.get("ok") or len(neighbor_poly) < 3:
        return ""
    W, H = transform["size"]
    crop = tile_to_crop(neighbor_poly, transform)
    clipped = clip_poly_to_box(crop, W, H)
    if len(clipped) < 3:
        return ""
    # 降采样顶点（邻居只需要形状级精度，省 token）
    if len(clipped) > max_side:
        step = len(clipped) / max_side
        clipped = [clipped[int(i * step)] for i in range(max_side)]
    toks = []
    for u, v in clipped:
        x = _clamp_grid(u, W, GRID)
        y = _clamp_grid(v, H, GRID)
        toks.append(f"<x{x}><y{y}>")
    return "".join(toks)


def neighbors_prompt_block(neighbors: Sequence[str]) -> str:
    """K 个邻居 token 串 → prompt 文本块。空列表返回 ""（保持原 prompt 不变）。"""
    valid = [t for t in neighbors if t]
    if not valid:
        return ""
    lines = ["Adjacent buildings already extracted:"]
    for i, t in enumerate(valid, 1):
        lines.append(f"{i}: {t}")
    return "\n".join(lines) + "\n"


def build_neighbor_context(done_polys: Sequence[Sequence[Tuple[float, float]]],
                           transform: dict, max_neighbors: int = 3,
                           max_side: int = 8) -> str:
    """已完成多边形（瓦片坐标）→ 拼好的 prompt 上下文块。"""
    if not done_polys or not transform.get("ok"):
        return ""
    toks = [neighbor_grid_tokens(p, transform, max_side=max_side)
            for p in done_polys[:max_neighbors]]
    return neighbors_prompt_block(toks)


def build_spatial_neighbor_context(
    other_boxes: Sequence[Sequence[float]],
    done_polys: Sequence[Sequence[Tuple[float, float]]],
    transform: dict,
    max_boxes: int = 4,
    max_polys: int = 3,
    max_side: int = 8,
    min_px: float = 4.0,
) -> str:
    """方案二上下文：当前裁剪框内邻居框 + 已抽取邻居轮廓，均映射到当前 128 网格。"""
    if not transform.get("ok"):
        return ""
    box_blk = neighbor_boxes_tokens(other_boxes, transform, max_boxes=max_boxes, min_px=min_px)
    valid_done = filter_crop_neighbors(done_polys, transform, min_px=min_px)
    poly_blk = build_neighbor_context(valid_done, transform, max_neighbors=max_polys, max_side=max_side)
    return box_blk + poly_blk


def _crop_tile_aabb(w: float, h: float, transform: dict) -> Tuple[float, float, float, float]:
    pts = crop_to_tile([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)], transform)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _aabb_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _erode_kernel(k: int):
    import numpy as np
    ker = _ERODE_KERNELS.get(k)
    if ker is None:
        ker = np.ones((k, k), np.uint8)
        _ERODE_KERNELS[k] = ker
    return ker


def rasterize_neighbor_boxes_crop(
    other_boxes: Sequence[Sequence[float]],
    transform: dict,
    out_size: int = 64,
    min_px: float = 3.0,
):
    """将瓦片坐标的邻居框(rbox/hbox)精确仿射投影到当前裁剪框的 [out_size, out_size] 占用图。"""
    import numpy as np
    from PIL import Image, ImageDraw

    if not other_boxes or not transform.get("ok"):
        return np.zeros((out_size, out_size), dtype=np.float32)
    W, H = transform["size"]
    if W <= 0 or H <= 0:
        return np.zeros((out_size, out_size), dtype=np.float32)
    sx, sy = out_size / float(W), out_size / float(H)
    canvas = Image.new("L", (out_size, out_size), 0)
    draw = ImageDraw.Draw(canvas)
    any_hit = False
    for b in other_boxes:
        pts = tile_to_crop(_box5_corners(b), transform)
        clipped = clip_poly_to_box(pts, float(W), float(H))
        if len(clipped) < 3:
            continue
        xs = [p[0] for p in clipped]
        ys = [p[1] for p in clipped]
        if (max(xs) - min(xs)) < min_px or (max(ys) - min(ys)) < min_px:
            continue
        draw.polygon([(p[0] * sx, p[1] * sy) for p in clipped], fill=255)
        any_hit = True
    if not any_hit:
        return np.zeros((out_size, out_size), dtype=np.float32)
    return (np.asarray(canvas, dtype=np.float32) / 255.0).clip(0.0, 1.0)


def rasterize_neighbor_interior_grid(
    other_polys: Sequence[Sequence[Tuple[float, float]]],
    target_poly: Optional[Sequence[Tuple[float, float]]],
    transform: dict,
    grid: int = GRID,
    margin: int = 2,
    min_px: float = 3.0,
    other_aabbs: Optional[Sequence[Tuple[float, float, float, float]]] = None,
):
    """构造训练期邻域内部排斥掩码 [grid, grid] ∈ {0, 1}。

    仅惩罚严格落入邻居多边形腐蚀内部（保留 margin 个网格共享墙带）的像素，
    并显式扣除目标建筑自身 GT 区域，避免任何合法共界/贴墙被误伤。
    """
    import numpy as np
    from PIL import Image, ImageDraw

    if not other_polys or not transform.get("ok"):
        return np.zeros((grid, grid), dtype=np.float32)
    W, H = transform["size"]
    if W <= 0 or H <= 0:
        return np.zeros((grid, grid), dtype=np.float32)
    sx, sy = grid / float(W), grid / float(H)
    nbr_img = Image.new("L", (grid, grid), 0)
    nbr_draw = ImageDraw.Draw(nbr_img)
    any_hit = False
    for poly in other_polys:
        if len(poly) < 3:
            continue
        clipped = clip_poly_to_box(tile_to_crop(poly, transform), float(W), float(H))
        if len(clipped) < 3:
            continue
        xs = [p[0] for p in clipped]
        ys = [p[1] for p in clipped]
        if (max(xs) - min(xs)) < min_px or (max(ys) - min(ys)) < min_px:
            continue
        nbr_draw.polygon([(p[0] * sx, p[1] * sy) for p in clipped], fill=255)
        any_hit = True
    if not any_hit:
        return np.zeros((grid, grid), dtype=np.float32)
    occ = (np.asarray(nbr_img, dtype=np.uint8) > 127).astype(np.uint8)
    if margin > 0:
        import cv2
        k = 2 * int(margin) + 1
        occ = cv2.erode(occ, _erode_kernel(k),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if target_poly and len(target_poly) >= 3:
        t_clip = clip_poly_to_box(tile_to_crop(target_poly, transform), float(W), float(H))
        if len(t_clip) >= 3:
            t_img = Image.new("L", (grid, grid), 0)
            ImageDraw.Draw(t_img).polygon([(p[0] * sx, p[1] * sy) for p in t_clip], fill=255)
            t_mask = np.asarray(t_img, dtype=np.uint8) > 127
            occ[t_mask] = 0
    return occ.astype(np.float32)


def format_cluster_focus_prompt(
    cluster_boxes: Sequence[Sequence[float]],
    focus_rect: Tuple[int, int, int, int],
    target_idx: int,
    n_global_tokens: int,
    n_local_tokens: int,
    instr: str,
    grid_size: int = GRID,
    extra_nbr: str = "",
) -> str:
    """方案一共享前缀 + 单目标逐框查询（训练与推理共用同一格式化逻辑）。"""
    fx0, fy0, fx1, fy1 = focus_rect
    fw, fh = max(1.0, float(fx1 - fx0)), max(1.0, float(fy1 - fy0))
    box_strs = []
    for idx, b in enumerate(cluster_boxes):
        pts = _box5_corners(b)
        x0 = _clamp_grid(min(p[0] for p in pts) - fx0, fw, grid_size)
        y0 = _clamp_grid(min(p[1] for p in pts) - fy0, fh, grid_size)
        x1 = _clamp_grid(max(p[0] for p in pts) - fx0, fw, grid_size)
        y1 = _clamp_grid(max(p[1] for p in pts) - fy0, fh, grid_size)
        box_strs.append(f"{idx + 1}:<x{x0}><y{y0}><x{x1}><y{y1}>")
    return (
        "<|im_start|>user\n"
        + "Focus region: " + "<pixel>" * n_global_tokens + "\n"
        + "Cluster boxes: " + " ".join(box_strs) + "\n"
        + f"Target box: {target_idx + 1}\n"
        + "Local region: " + "<pixel>" * n_local_tokens + "\n"
        + extra_nbr + instr + "<|im_end|>\n<|im_start|>assistant\n"
    )


def neighbor_exclusion_loss(shift_logits, shift_labels, excl_mask, x_cids, y_cids):
    """可微邻域内部排斥损失：直接惩罚预测分布落入相邻建筑腐蚀内部掩码的概率质量。

    Args:
        shift_logits: [B, L-1, V] float/bf16 logits
        shift_labels: [B, L-1] long labels (-100 ignored)
        excl_mask: [B, grid, grid] float32 in {0, 1}
        x_cids, y_cids: 1D long tensors of length `grid` mapping 0..grid-1 -> vocab id
    """
    import torch

    if excl_mask is None or shift_labels.shape[1] < 2:
        return shift_logits.new_zeros((), dtype=torch.float32)
    dev = shift_logits.device
    vocab = shift_logits.shape[-1]
    grid = int(excl_mask.shape[1])
    x_lut = torch.full((vocab,), -1, dtype=torch.long, device=dev)
    y_lut = torch.full((vocab,), -1, dtype=torch.long, device=dev)
    idx_ar = torch.arange(grid, dtype=torch.long, device=dev)
    x_lut[x_cids] = idx_ar
    y_lut[y_cids] = idx_ar

    safe = shift_labels.clamp(min=0)
    gx = torch.where(shift_labels >= 0, x_lut[safe], -1)
    gy = torch.where(shift_labels >= 0, y_lut[safe], -1)
    pair_mask = (gx[:, :-1] >= 0) & (gy[:, 1:] >= 0)
    if not pair_mask.any():
        return shift_logits.new_zeros((), dtype=torch.float32)

    b_idx, pos_idx = pair_mask.nonzero(as_tuple=True)
    x_gt = gx[b_idx, pos_idx]
    y_gt = gy[b_idx, pos_idx + 1]
    em = excl_mask.to(device=dev, dtype=torch.float32)

    p_x = torch.softmax(shift_logits[b_idx, pos_idx][:, x_cids].float(), dim=-1)
    row_pen = em[b_idx, y_gt, :]
    loss_x = (p_x * row_pen).sum(dim=-1)

    p_y = torch.softmax(shift_logits[b_idx, pos_idx + 1][:, y_cids].float(), dim=-1)
    col_pen = em[b_idx, :, x_gt]
    loss_y = (p_y * col_pen).sum(dim=-1)
    return 0.5 * (loss_x.mean() + loss_y.mean())



def rasterize_neighbor_sdf_grid(
    other_polys: Sequence[Sequence[Tuple[float, float]]],
    target_poly: Optional[Sequence[Tuple[float, float]]],
    transform: dict,
    grid: int = GRID,
    margin_px: float = 1.0,
    tau: float = 2.0,
    min_px: float = 3.0,
    other_aabbs: Optional[Sequence[Tuple[float, float, float, float]]] = None,
):
    """F3/F5/F6 修复：AABB 预筛 + 瓦片物理像素对称保护带 + 软惩罚场 `[grid, grid]`。"""
    import numpy as np
    from PIL import Image, ImageDraw
    import cv2

    if not transform or not transform.get("ok") or not other_polys:
        return np.zeros((grid, grid), dtype=np.float32)
    W, H = transform["size"]
    if W <= 0 or H <= 0:
        return np.zeros((grid, grid), dtype=np.float32)
    crop_bb = _crop_tile_aabb(float(W), float(H), transform)
    nbr_img = Image.new("L", (grid, grid), 0)
    nbr_draw = ImageDraw.Draw(nbr_img)
    sx, sy = grid / float(W), grid / float(H)
    any_hit = False
    for idx_p, poly in enumerate(other_polys):
        if other_aabbs is not None and not _aabb_overlap(other_aabbs[idx_p], crop_bb):
            continue
        if len(poly) < 3:
            continue
        clipped = clip_poly_to_box(tile_to_crop(poly, transform), float(W), float(H))
        if len(clipped) < 3:
            continue
        xs = [p[0] for p in clipped]
        ys = [p[1] for p in clipped]
        if (max(xs) - min(xs)) < min_px or (max(ys) - min(ys)) < min_px:
            continue
        nbr_draw.polygon([(p[0] * sx, p[1] * sy) for p in clipped], fill=255)
        any_hit = True
    if not any_hit:
        return np.zeros((grid, grid), dtype=np.float32)
    nbr_occ = (np.asarray(nbr_img, dtype=np.uint8) > 127).astype(np.uint8)
    t_occ = None
    if target_poly and len(target_poly) >= 3:
        t_clip = clip_poly_to_box(tile_to_crop(target_poly, transform), float(W), float(H))
        if len(t_clip) >= 3:
            t_img = Image.new("L", (grid, grid), 0)
            ImageDraw.Draw(t_img).polygon([(p[0] * sx, p[1] * sy) for p in t_clip], fill=255)
            t_occ = (np.asarray(t_img, dtype=np.uint8) > 127).astype(np.uint8)
    if float(margin_px) <= 0.0:
        pen = (nbr_occ > 0) & (t_occ == 0) if t_occ is not None else (nbr_occ > 0)
    else:
        m_cells = max(1, min(8, int(round(float(margin_px) * grid / max(1.0, 0.5 * (W + H))))))
        ker = _erode_kernel(2 * m_cells + 1)
        nbr_dil = cv2.dilate(nbr_occ, ker, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        if t_occ is not None:
            t_dil = cv2.dilate(t_occ, ker, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            pen = (nbr_dil > 0) & (t_dil == 0)
        else:
            pen = nbr_dil > 0
    pen_u8 = pen.astype(np.uint8)
    if not pen_u8.any():
        return np.zeros((grid, grid), dtype=np.float32)
    dist_in = cv2.distanceTransform(pen_u8, cv2.DIST_L2, 5)
    soft = np.where(pen_u8 > 0, 0.5 + 0.5 * np.tanh(dist_in / max(0.5, float(tau))), 0.0)
    return soft.astype(np.float32)


def neighbor_exclusion_loss_v2(shift_logits, shift_labels, excl_mask, x_cids, y_cids,
                               eps: float = 1e-4):
    """F3 修复：仅按存在排斥区域的激活坐标对归一化，消除 5–20× 分母稀释。"""
    import torch

    if excl_mask is None or shift_labels.shape[1] < 2:
        return shift_logits.new_zeros((), dtype=torch.float32)
    dev = shift_logits.device
    vocab = shift_logits.shape[-1]
    grid = int(excl_mask.shape[1])
    x_lut = torch.full((vocab,), -1, dtype=torch.long, device=dev)
    y_lut = torch.full((vocab,), -1, dtype=torch.long, device=dev)
    idx_ar = torch.arange(grid, dtype=torch.long, device=dev)
    x_lut[x_cids] = idx_ar
    y_lut[y_cids] = idx_ar

    safe = shift_labels.clamp(min=0)
    gx = torch.where(shift_labels >= 0, x_lut[safe], -1)
    gy = torch.where(shift_labels >= 0, y_lut[safe], -1)
    pair_mask = (gx[:, :-1] >= 0) & (gy[:, 1:] >= 0)
    if not pair_mask.any():
        return shift_logits.new_zeros((), dtype=torch.float32)

    b_idx, pos_idx = pair_mask.nonzero(as_tuple=True)
    x_gt = gx[b_idx, pos_idx]
    y_gt = gy[b_idx, pos_idx + 1]
    em = excl_mask.to(device=dev, dtype=torch.float32)

    row_pen = em[b_idx, y_gt, :]
    col_pen = em[b_idx, :, x_gt]
    act_x = row_pen.max(dim=-1).values > eps
    act_y = col_pen.max(dim=-1).values > eps

    total = shift_logits.new_zeros((), dtype=torch.float32)
    parts = 0
    if act_x.any():
        bx, px = b_idx[act_x], pos_idx[act_x]
        p_x = torch.softmax(shift_logits[bx, px][:, x_cids].float(), dim=-1)
        total = total + (p_x * row_pen[act_x]).sum(dim=-1).mean()
        parts += 1
    if act_y.any():
        by, py = b_idx[act_y], pos_idx[act_y]
        p_y = torch.softmax(shift_logits[by, py + 1][:, y_cids].float(), dim=-1)
        total = total + (p_y * col_pen[act_y]).sum(dim=-1).mean()
        parts += 1
    return total / max(1, parts)


def polygon_geom_loss(shift_logits, shift_labels, x_cids, y_cids,
                      coord_l1_w: float = 0.0, geom_w: float = 0.0,
                      sample_weights=None):
    """连续坐标期望平滑 L1 + 可微 Shoelace 面积/边向量几何损失（全 fp32 计算）。"""
    import torch
    import torch.nn.functional as F

    if (coord_l1_w <= 0.0 and geom_w <= 0.0) or shift_labels.shape[1] < 2:
        return shift_logits.new_zeros((), dtype=torch.float32)
    dev = shift_logits.device
    vocab = shift_logits.shape[-1]
    grid = int(len(x_cids))
    x_lut = torch.full((vocab,), -1, dtype=torch.long, device=dev)
    y_lut = torch.full((vocab,), -1, dtype=torch.long, device=dev)
    idx_ar = torch.arange(grid, dtype=torch.long, device=dev)
    x_lut[x_cids] = idx_ar
    y_lut[y_cids] = idx_ar

    safe = shift_labels.clamp(min=0)
    gx = torch.where(shift_labels >= 0, x_lut[safe], -1)
    gy = torch.where(shift_labels >= 0, y_lut[safe], -1)
    pair_mask = (gx[:, :-1] >= 0) & (gy[:, 1:] >= 0)
    if not pair_mask.any():
        return shift_logits.new_zeros((), dtype=torch.float32)

    grid_norm = torch.linspace(0.0, 1.0, grid, device=dev, dtype=torch.float32)
    denom = float(max(1, grid - 1))
    total = shift_logits.new_zeros((), dtype=torch.float32)
    w_sum = 0.0
    B = int(shift_labels.shape[0])
    for b in range(B):
        pos_b = pair_mask[b].nonzero(as_tuple=True)[0]
        if pos_b.numel() == 0:
            continue
        sw = float(sample_weights[b]) if sample_weights is not None else 1.0
        gt_x = gx[b, pos_b].float() / denom
        gt_y = gy[b, pos_b + 1].float() / denom
        px = torch.softmax(shift_logits[b, pos_b][:, x_cids].float(), dim=-1)
        py = torch.softmax(shift_logits[b, pos_b + 1][:, y_cids].float(), dim=-1)
        pred_x = (px * grid_norm).sum(dim=-1)
        pred_y = (py * grid_norm).sum(dim=-1)
        loss_b = shift_logits.new_zeros((), dtype=torch.float32)
        if coord_l1_w > 0.0:
            l1 = (F.smooth_l1_loss(pred_x, gt_x, beta=1.0 / denom)
                  + F.smooth_l1_loss(pred_y, gt_y, beta=1.0 / denom))
            loss_b = loss_b + float(coord_l1_w) * l1
        if geom_w > 0.0 and pos_b.numel() >= 3:
            gt_xn, gt_yn = torch.roll(gt_x, -1), torch.roll(gt_y, -1)
            pr_xn, pr_yn = torch.roll(pred_x, -1), torch.roll(pred_y, -1)
            area_gt = 0.5 * torch.abs((gt_x * gt_yn - gt_xn * gt_y).sum())
            area_pr = 0.5 * torch.abs((pred_x * pr_yn - pr_xn * pred_y).sum())
            l_area = F.smooth_l1_loss(torch.sqrt(area_pr + 1e-6), torch.sqrt(area_gt + 1e-6), beta=0.01)
            l_edge = (F.smooth_l1_loss(pr_xn - pred_x, gt_xn - gt_x, beta=1.0 / denom)
                      + F.smooth_l1_loss(pr_yn - pred_y, gt_yn - gt_y, beta=1.0 / denom))
            loss_b = loss_b + float(geom_w) * (l_area + l_edge)
        total = total + sw * loss_b
        w_sum += sw
    return total / max(1e-6, w_sum)
