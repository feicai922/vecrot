"""旋转框（oriented bbox）裁剪工具：把建筑按其最小外接矩形转正、裁剪、框外填黑。

为什么要它（遥感专用）：
1. **框外填黑**：密集联排/城中村里，邻楼像素进了裁剪框是"一个 prompt 画出两栋楼"的直接来源；
   把 rbox 外的内容涂黑，等于把"邻居"这个干扰源从输入里物理删掉。
2. **转正**：把建筑的最长边对齐到图像坐标轴，消除"斜着放"带来的最优裁剪框松紧差异
   （我们实测外扩比 1.0 vs 1.2 就会让 pass@0.75 从 0.20 跳到 0.78，说明框紧度极其敏感）。

rbox 定义与 `gzda_v1/annotations/*_rbox.json` 的 `bbox` 字段一致：`[cx, cy, w, h, angle]`，
`angle` 为弧度，表示从 x 轴正方向起的最小外接矩形旋转角（范围 (-π/2, π/2]）。

坐标约定：
* 裁剪图坐标 `(u, v)`：左上角为原点；
* 反变换 `crop_to_tile()` 把裁剪图坐标映射回瓦片坐标（预测要落回瓦片算 IoU）。
"""
from __future__ import annotations

import math
import os
from typing import Optional, Sequence, Tuple

from PIL import Image, ImageDraw


def min_area_rect(poly: Sequence[Sequence[float]]) -> Tuple[float, float, float, float, float]:
    """多边形 → 最小外接旋转框 `(cx, cy, w, h, angle)`（angle ∈ (-π/2, π/2]）。"""
    n = len(poly)
    best = None
    for i in range(n):
        x1, y1 = float(poly[i][0]), float(poly[i][1])
        x2, y2 = float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])
        ang = math.atan2(y2 - y1, x2 - x1)
        c, s = math.cos(-ang), math.sin(-ang)
        rs = [(c * float(p[0]) - s * float(p[1]), s * float(p[0]) + c * float(p[1])) for p in poly]
        xs = [p[0] for p in rs]
        ys = [p[1] for p in rs]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        if best is None or w * h < best[0]:
            best = (w * h, ang, w, h, (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2)
    """用 (area, ang, w, h, cx', cy') 记录，最后把中心转回原坐标。"""
    _, ang, w, h, cxr, cyr = best
    c2, s2 = math.cos(ang), math.sin(ang)
    cx = c2 * cxr - s2 * cyr
    cy = s2 * cxr + c2 * cyr
    # 归一化角度到 (-90°, 90°]，并把 w 放成"长边"
    if w < h:
        w, h = h, w
        ang += math.pi / 2
    while ang <= -math.pi / 2:
        ang += math.pi
    while ang > math.pi / 2:
        ang -= math.pi
    return float(cx), float(cy), float(w), float(h), float(ang)


def rbox_crop(image: Image.Image, rbox, expand: float = 1.35, mask_outside: bool = True,
              mask_expand: float = 1.12, min_side: int = 8) -> Tuple[Optional[Image.Image], dict]:
    """按旋转框把图像转正并裁剪；`mask_outside=True` 时把 rbox（略放大 `mask_expand`）外涂黑。

    Returns: `(crop | None, transform)`
        `transform = {"c": (cx, cy), "angle": a, "size": (W, H), "ok": bool}`
        反变换用 `crop_to_tile()`。
    """
    cx, cy, w, h, ang = [float(v) for v in rbox]
    if min(w, h) < min_side:
        return None, {"ok": False}
    # 裁剪窗口（在转正后的图像里，以 (cx,cy) 为中心、轴对齐）
    W = int(round(w * expand))
    H = int(round(h * expand))
    W, H = max(W, min_side), max(H, min_side)
    deg = math.degrees(ang)
    # PIL 的 rotate(A) 把内容点映射到 R(-A)·p（y 向下坐标系）；实测要让 +θ 的矩形转正必须传 +deg
    rot = image.rotate(deg, resample=Image.BICUBIC, center=(cx, cy), expand=False)
    box = (int(round(cx - W / 2)), int(round(cy - H / 2)),
           int(round(cx - W / 2)) + W, int(round(cy - H / 2)) + H)
    crop = rot.crop(box)
    if crop.size != (W, H):      # 越界裁剪时 PIL 会给小图 → 补黑到目标尺寸
        pad = Image.new("RGB", (W, H), (0, 0, 0))
        pad.paste(crop, (0, 0))
        crop = pad
    if mask_outside:
        # rbox 在转正坐标系里是一个以 (cx,cy) 为中心、边长 (w,h) 的轴对齐矩形
        mw, mh = w * mask_expand, h * mask_expand
        left = cx - W / 2
        top = cy - H / 2
        cover = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(cover)
        d.rectangle([cx - mw / 2 - left, cy - mh / 2 - top,
                     cx + mw / 2 - left, cy + mh / 2 - top], fill=255)
        black = Image.new("RGB", (W, H), (0, 0, 0))
        crop = Image.composite(crop, black, cover)
    return crop, {"ok": True, "c": (cx, cy), "angle": ang, "size": (W, H)}


# 极细建筑的最小短边门限。默认 8 保持历史行为；
# 评测时设 VEC_MIN_SIDE=1 可避免把「原框短边<8px 但外扩后裁剪够大」的实例整条丢掉
# （xBD-pre 上该门限会丢 3.2%~5.2% 实例，且 rbox 比 hbox 丢得更多 → 系统性压低 rbox 臂）。
_MIN_SIDE_ENV = int(os.environ.get("VEC_MIN_SIDE", "8"))


def fast_rbox_crop(image: Image.Image, rbox, expand: float = 1.35,
                   min_side: Optional[int] = None) -> Tuple[Optional[Image.Image], dict]:
    """`rbox_crop(..., mask_outside=False)` 的 OpenCV 窗口仿射加速版。

    只 warp 目标窗口，不旋转整幅 1024² 图；坐标 transform 与 PIL 版完全一致。
    注意 bicubic 插值实现不同，输出并非逐像素一致，正式对比须统一 crop 实现。
    """
    import cv2
    import numpy as np

    if min_side is None:
        min_side = _MIN_SIDE_ENV
    cx, cy, w, h, ang = [float(v) for v in rbox]
    if min(w, h) < min_side:
        return None, {"ok": False}
    # 裁剪尺寸下限固定 8px：min_side 可放宽到 1 以保留极细建筑，
    # 但 1~2px 的裁剪会让 PIL/timm 预处理拿到退化数组而崩，故此处不跟随 min_side。
    _FLOOR = 8
    W = max(int(round(w * expand)), _FLOOR)
    H = max(int(round(h * expand)), _FLOOR)
    c, s = math.cos(ang), math.sin(ang)
    # dst→src: src = R(ang) @ (u-W/2, v-H/2) + (cx,cy)。
    M = np.array([[c, -s, cx - c * W / 2.0 + s * H / 2.0],
                  [s, c, cy - s * W / 2.0 - c * H / 2.0]], dtype=np.float64)
    src = np.asarray(image.convert("RGB"))
    dst = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return Image.fromarray(dst), {"ok": True, "c": (cx, cy), "angle": ang, "size": (W, H)}


def batch_rbox_crop_gpu(image, rboxes, expand: float = 1.35,
                        pre_size: int = 432, out_size: int = 128,
                        min_side: Optional[int] = None, device=None,
                        chunk: int = 64):
    """把同一张图上的全部旋转框一次完成裁剪、转正和预处理。

    这是 :func:`fast_rbox_crop` + ``VectorLLMImageProcessor(432 -> 128)`` 的
    批量 GPU 实现，推理时每个框不再重复执行 ``PIL -> NumPy`` 和串行 resize。

    Args:
        image: PIL RGB 图，或 ``uint8`` 的 CHW/HWC torch/numpy 图。
        rboxes: ``(N, 5)``，每行是 ``(cx, cy, w, h, angle)``。
        pre_size: 与训练口径一致的第一段 resize 边长；传 ``None`` 则直接到
            ``out_size``，仅用于速度消融，不能用于正式评测。
        out_size: 模型输入边长。

    Returns:
        ``(pixel_values, transforms)``。``pixel_values`` 是 ``(N,3,out_size,
        out_size)``、范围 ``[0,1]`` 的 float tensor；无效框不进入 batch。

    Notes:
        * 坐标映射与 ``fast_rbox_crop`` 相同：``src = R(angle) @
          (u-W/2, v-H/2) + center``，越界补零。
        * bicubic 的 GPU/PIL 实现不同，输出不保证逐像素相同。正式切换前应
          同时检查像素 MAE、RADIO 特征余弦相似度和端到端 mAP。
    """
    import numpy as np
    import torch
    import torch.nn.functional as TF

    if min_side is None:
        min_side = _MIN_SIDE_ENV
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)

    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert('RGB'))
        src = torch.from_numpy(arr).permute(2, 0, 1)
    elif isinstance(image, np.ndarray):
        src = torch.from_numpy(image)
        src = src.permute(2, 0, 1) if src.ndim == 3 and src.shape[-1] == 3 else src
    else:
        src = image.detach()
        src = src.permute(2, 0, 1) if src.ndim == 3 and src.shape[-1] == 3 else src
    if src.ndim != 3 or src.shape[0] != 3:
        raise ValueError('image 必须是 RGB CHW/HWC')
    src = src.to(device=device, dtype=torch.float32).div_(255.0).unsqueeze(0)
    _, _, sh, sw = src.shape

    boxes = torch.as_tensor(np.asarray(rboxes, dtype=np.float64), device=device)
    if boxes.numel() == 0:
        return (torch.empty(0, 3, out_size, out_size, device=device), [])
    if boxes.ndim != 2 or boxes.shape[1] != 5:
        raise ValueError('rboxes 必须是 (N,5)')

    valid = boxes[:, 2:4].amin(1) >= float(min_side)
    boxes = boxes[valid]
    n = len(boxes)
    if n == 0:
        return (torch.empty(0, 3, out_size, out_size, device=device), [])

    # 输出像素中心 -> 原始 crop 坐标；保持与 PIL resize 相同的半像素中心约定。
    first = int(pre_size or out_size)
    # Normalised output-pixel centre in [0,1]. PIL resize maps output pixel i to
    # source crop coordinate (i+0.5)*W/first - 0.5, i.e. the -0.5 is a *pixel*
    # offset and must NOT be scaled by W. Folding it into a normalised ``pos``
    # would subtract 0.5*(W-1) source pixels and misalign every non-square crop.
    frac = (torch.arange(first, device=device, dtype=torch.float64) + 0.5) / first
    outs = []
    # Bound the first-stage intermediate at ``chunk`` boxes. A dense tile can
    # contain >100 boxes; materialising every 432x432 crop at once needlessly
    # spikes peak memory. Chunking is mathematically identical to one call each.
    for s in range(0, n, chunk):
        b = boxes[s:s + chunk]
        m = len(b)
        cx, cy, w, h, ang = b.unbind(1)
        crop_w = torch.round(w * expand).clamp(min=8)
        crop_h = torch.round(h * expand).clamp(min=8)
        # ``pos`` indexes OUTPUT pixels of the square 432x432 first stage, so the
        # same normalised offset applies to both axes. Mapping each axis through
        # its own crop extent keeps W!=H boxes correct; broadcasting pos as
        # (1,1,F)/(1,F,1) would silently transpose a non-square crop.
        pu = frac.view(1, 1, first) * crop_w.view(m, 1, 1) - 0.5
        pv = frac.view(1, first, 1) * crop_h.view(m, 1, 1) - 0.5
        u = pu - crop_w.view(m, 1, 1) / 2
        v = pv - crop_h.view(m, 1, 1) / 2
        c, s_ = torch.cos(ang).view(m, 1, 1), torch.sin(ang).view(m, 1, 1)
        src_x = cx.view(m, 1, 1) + c * u - s_ * v
        src_y = cy.view(m, 1, 1) + s_ * u + c * v
        # grid_sample(align_corners=False) maps continuous source pixel coordinate
        # x to (2x+1)/S-1. PIL/OpenCV use x+0.5 as the centre of pixel x, and our
        # ``src_x`` is already in that continuous convention, so the correct
        # normalisation is 2*src_x/S-1 (an extra +0.5 shifts the whole sampling
        # grid by half a source pixel and destroys feature alignment).
        grid = torch.stack((2 * src_x / sw - 1,
                            2 * src_y / sh - 1), -1).to(torch.float32)
        # Stage 1 samples straight into the 432x432 first-stage grid; stage 2 is a
        # plain square 432->128 bicubic antialias resize, matching
        # VectorLLMImageProcessor (pre_resize_size=432 -> resized_size=128).
        o = TF.grid_sample(src.expand(m, -1, -1, -1), grid, mode='bicubic',
                           padding_mode='zeros', align_corners=False)
        if first != out_size:
            o = TF.interpolate(o, size=(out_size, out_size), mode='bicubic',
                               align_corners=False, antialias=True)
        # PIL 路径最终是 uint8 再 /255；量化并截断，避免 bicubic 过冲改变输入分布。
        outs.append(o.clamp_(0, 1).mul_(255).round_().div_(255))
    out = torch.cat(outs, 0)

    cx, cy, w, h, ang = boxes.unbind(1)
    crop_w = torch.round(w * expand).clamp(min=8)
    crop_h = torch.round(h * expand).clamp(min=8)
    transforms = [{'ok': True, 'c': (float(cx[i]), float(cy[i])),
                   'angle': float(ang[i]), 'size': (int(crop_w[i]), int(crop_h[i]))}
                  for i in range(n)]
    return out, transforms


def crop_to_tile(points: Sequence[Sequence[float]], transform: dict) -> list:
    """裁剪图坐标 → 瓦片坐标（`rbox_crop` 的逆变换）。"""
    if not transform.get("ok"):
        return []
    cx, cy = transform["c"]
    ang = transform["angle"]
    W, H = transform["size"]
    c, s = math.cos(ang), math.sin(ang)
    out = []
    for u, v in points:
        du, dv = float(u) - W / 2.0, float(v) - H / 2.0
        # 裁剪图是"转正后"的图：先转回去（+ang），再加中心
        out.append((cx + c * du - s * dv, cy + s * du + c * dv))
    return out


def tile_to_crop(points, transform: dict) -> list:
    """瓦片坐标 → 裁剪图坐标（`crop_to_tile` 的正变换）。"""
    if not transform.get("ok"):
        return []
    cx, cy = transform["c"]
    ang = transform["angle"]
    W, H = transform["size"]
    c, s = math.cos(ang), math.sin(ang)
    out = []
    for x, y in points:
        dx, dy = float(x) - cx, float(y) - cy
        # 逆：crop_rel = R(-ang)·tile_rel
        out.append((W / 2.0 + c * dx + s * dy, H / 2.0 - s * dx + c * dy))
    return out


def aabb_mask_crop(image: Image.Image, box, expand: float = 1.35, mask_expand: float = 1.02):
    """**不转正**、只把轴对齐框外涂黑的版本（部署友好：检测框就是轴对齐的）。"""
    x1, y1, x2, y2 = [float(v) for v in box]
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    W = int(round(w * expand))
    H = int(round(h * expand))
    left, top = int(round(cx - W / 2)), int(round(cy - H / 2))
    crop = Image.new("RGB", (W, H), (0, 0, 0))
    src = image.crop((left, top, left + W, top + H))
    crop.paste(src, (0, 0))
    mw, mh = w * mask_expand, h * mask_expand
    cover = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(cover)
    d.rectangle([cx - mw / 2 - left, cy - mh / 2 - top,
                 cx + mw / 2 - left, cy + mh / 2 - top], fill=255)
    black = Image.new("RGB", (W, H), (0, 0, 0))
    crop = Image.composite(crop, black, cover)
    return crop, {"ok": True, "c": (cx, cy), "angle": 0.0, "size": (W, H)}
