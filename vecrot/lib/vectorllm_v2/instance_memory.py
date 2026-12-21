"""跨实例空间记忆（Instance Memory）：让 Qwen 感知同图已完成建筑的占用与边界。

设计依据（docs/18_INSTANCE_MEMORY_DESIGN_2026-11-08.md）：
* 全量证据表明 GF 的 cross-attention 通路（ls1≈0.002~0.007）没有打开，四种 K/V 来源全负；
  历史实例信息不走 attention，走 ScaleCond 已验证有效的**加性 FiLM 通路**。
* 编码：已完成多边形栅格化为 64×64 占用图 + 当前 rbox 边界图 → 双通道 depthwise CNN
  → 8×8 网格的 64 个记忆 token → 逐通道门控加性注入（gate 零初始化，step0 恒等）。
* 约束：不增加视觉 token 数（64 不变）、不改 RADIO/Qwen 结构、参数 ~0.1M。

坐标约定：与 vectorllm.rbox 完全一致——
* `occ_canvas` 是瓦片坐标系的全图占用（推理期逐框累积）；
* warp 到裁剪框坐标用 rbox_crop 的同一仿射矩阵（几何零成本）。
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEM_SIZE = 64      # 与 RADIO 8×8 patch token 数一致（不增加序列长度）
MEM_SIDE = 8       # 64 = 8×8


def rasterize_polys(polys: Sequence[Sequence[Sequence[float]]],
                    h: int, w: int, weight: float = 1.0) -> np.ndarray:
    """瓦片（或裁剪框）坐标的多边形列表 → float32 占用图 `[h,w]`。

    `weight < 1` 用于推理期低置信度多边形的衰减写入（防止误差累积）。
    """
    from PIL import Image, ImageDraw

    if not polys:
        return np.zeros((h, w), dtype=np.float32)
    canvas = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(canvas)
    for poly in polys:
        pts = [(float(p[0]), float(p[1])) for p in poly]
        if len(pts) >= 3:
            d.polygon(pts, fill=255)
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return arr * float(weight)


def warp_occ_to_crop(occ_tile: np.ndarray, transform: dict,
                     crop_w: int, crop_h: int) -> np.ndarray:
    """瓦片坐标占用图 → 裁剪框坐标占用图（复用 fast_rbox_crop 的仿射矩阵）。

    与 `rbox.py::crop_to_tile` 互逆：crop = R(-ang)·(tile-c)+center 的窗口采样。
    """
    import cv2

    if not transform.get("ok"):
        return np.zeros((crop_h, crop_w), dtype=np.float32)
    cx, cy = transform["c"]
    ang = transform["angle"]
    W, H = transform["size"]
    c, s = np.cos(ang), np.sin(ang)
    # dst(裁剪)→src(瓦片)：src = R(ang)·(u-W/2, v-H/2) + (cx,cy)，与 fast_rbox_crop 相同
    M = np.array([[c, -s, cx - c * W / 2.0 + s * H / 2.0],
                  [s, c, cy - s * W / 2.0 - c * H / 2.0]], dtype=np.float64)
    out = cv2.warpAffine(occ_tile.astype(np.float32), M, (W, H),
                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return out.astype(np.float32)


def rbox_edge_map(crop_w: int, crop_h: int, rbox, expand: float = 1.45,
                  width: int = 2) -> np.ndarray:
    """当前 rbox（expand 后）在裁剪框内的边界图 `[crop_h,crop_w]`。"""
    from PIL import Image, ImageDraw

    cx, cy, w, h = crop_w / 2.0, crop_h / 2.0, float(rbox[2]) * expand, float(rbox[3]) * expand
    canvas = Image.new("L", (crop_w, crop_h), 0)
    d = ImageDraw.Draw(canvas)
    d.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                outline=255, width=max(1, int(width)))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def rbox_target_sdf_map(crop_w: int, crop_h: int, rbox, transform: Optional[dict] = None,
                        expand: float = 1.45) -> np.ndarray:
    """F2 修复：目标 rbox 在裁剪画布 `[crop_h, crop_w]` 上的有符号距离场（SDF，归一化到 [-1, 1]）。

    统一换算到 crop 像素并经由 `transform` 注入 `--center-jitter` 与旋转偏移：
    内部为正、外部为负，建筑尺寸 >44px 不会全零，且精确反映目标在裁片内的真实偏移与比例。
    """
    import cv2
    from PIL import Image, ImageDraw
    from .rbox import tile_to_crop
    from .neighbor_prompt import _box5_corners

    pts_tile = _box5_corners(rbox)
    if transform is not None and transform.get("ok"):
        Wpx, Hpx = (max(1.0, float(x)) for x in transform["size"])
        pts_crop = tile_to_crop(pts_tile, transform)
        pts_canvas = [(u * (crop_w / Wpx), v * (crop_h / Hpx)) for u, v in pts_crop]
    else:
        bw = crop_w / max(1.0, float(expand))
        bh = crop_h / max(1.0, float(expand))
        cx, cy = crop_w / 2.0, crop_h / 2.0
        pts_canvas = [(cx - bw / 2, cy - bh / 2), (cx + bw / 2, cy - bh / 2),
                      (cx + bw / 2, cy + bh / 2), (cx - bw / 2, cy + bh / 2)]

    canvas = Image.new("L", (crop_w, crop_h), 0)
    ImageDraw.Draw(canvas).polygon(pts_canvas, fill=255)
    inside = (np.asarray(canvas, dtype=np.uint8) > 127).astype(np.uint8)
    if not inside.any():
        return np.zeros((crop_h, crop_w), dtype=np.float32)
    dist_in = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    dist_out = cv2.distanceTransform((1 - inside).astype(np.uint8), cv2.DIST_L2, 5)
    signed = dist_in - dist_out
    scale = max(4.0, 0.15 * max(crop_w, crop_h))
    return np.tanh(signed / scale).astype(np.float32)


def build_multibox_spatial_maps(
    target_box,
    other_boxes,
    transform: Optional[dict],
    expand: float = 1.45,
    out_size: int = 64,
    min_px: float = 3.0,
    voronoi_sigma: float = 6.0,
) -> np.ndarray:
    """Construct 3-channel multi-box spatial prior `[3, out_size, out_size]`:
    ch0=neighbor box occupancy [0,1], ch1=target rbox SDF [-1,1], ch2=Voronoi competition [-1,1].
    """
    import cv2
    from .neighbor_prompt import rasterize_neighbor_boxes_crop

    ch0 = rasterize_neighbor_boxes_crop(other_boxes, transform, out_size=out_size, min_px=min_px)
    ch1 = rbox_target_sdf_map(out_size, out_size, target_box, transform=transform, expand=expand)
    tgt_in = (ch1 > 0).astype(np.uint8)
    nbr_in = (ch0 > 0.5).astype(np.uint8)
    if tgt_in.any() and nbr_in.any():
        d_tgt = cv2.distanceTransform((1 - tgt_in).astype(np.uint8), cv2.DIST_L2, 5)
        d_nbr = cv2.distanceTransform((1 - nbr_in).astype(np.uint8), cv2.DIST_L2, 5)
        ch2 = np.tanh((d_nbr - d_tgt) / max(1.0, float(voronoi_sigma))).astype(np.float32)
    else:
        ch2 = np.zeros((out_size, out_size), dtype=np.float32)
    return np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)


def rbox_target_mask_map(crop_w: int, crop_h: int, rbox, transform: Optional[dict] = None,
                         expand: float = 1.45) -> np.ndarray:
    """Clean binary mask `[0, 1]` of target rbox inside the crop canvas."""
    from PIL import Image, ImageDraw
    from .rbox import tile_to_crop
    from .neighbor_prompt import _box5_corners

    pts_tile = _box5_corners(rbox)
    if transform is not None and transform.get("ok"):
        Wpx, Hpx = (max(1.0, float(x)) for x in transform["size"])
        pts_crop = tile_to_crop(pts_tile, transform)
        pts_canvas = [(u * (crop_w / Wpx), v * (crop_h / Hpx)) for u, v in pts_crop]
    else:
        bw = crop_w / max(1.0, float(expand))
        bh = crop_h / max(1.0, float(expand))
        cx, cy = crop_w / 2.0, crop_h / 2.0
        pts_canvas = [(cx - bw / 2, cy - bh / 2), (cx + bw / 2, cy - bh / 2),
                      (cx + bw / 2, cy + bh / 2), (cx - bw / 2, cy + bh / 2)]
    canvas = Image.new("L", (crop_w, crop_h), 0)
    ImageDraw.Draw(canvas).polygon(pts_canvas, fill=255)
    return (np.asarray(canvas, dtype=np.uint8) > 127).astype(np.float32)


def filter_neighbor_boxes(
    target_box,
    other_boxes,
    other_scores=None,
    min_score: float = 0.40,
    max_ioa: float = 0.30,
    max_nbrs: int = 32,
):
    """Filter weak (<min_score) and duplicate/self-overlapping (IoA>=max_ioa) detector boxes."""
    import math
    import cv2
    from .neighbor_prompt import _box5_corners

    if not other_boxes:
        return []
    tcx, tcy, tw, th, _ = [float(v) for v in target_box[:5]]
    ta = max(tw * th, 1e-6)
    rt = 0.5 * math.hypot(tw, th)
    tc = np.asarray(_box5_corners(target_box), dtype=np.float32)

    kept = []
    for idx, b in enumerate(other_boxes):
        if other_scores is not None and float(other_scores[idx]) < min_score:
            continue
        bcx, bcy, bw, bh, _ = [float(v) for v in b[:5]]
        if bw <= 0.0 or bh <= 0.0:
            continue
        rb = 0.5 * math.hypot(bw, bh)
        if abs(bcx - tcx) <= (rt + rb) and abs(bcy - tcy) <= (rt + rb):
            nc = np.asarray(_box5_corners(b), dtype=np.float32)
            inter, _ = cv2.intersectConvexConvex(tc, nc)
            ba = bw * bh
            if inter / max(ta + ba - inter, 1e-6) >= max_ioa:
                # Use symmetric OBB IoU rather than min(ta, ba) so small courtyard
                # neighbors nested inside an L/U-shaped building OBB are preserved.
                continue
        d2 = (bcx - tcx) ** 2 + (bcy - tcy) ** 2
        kept.append((d2, b))
    kept.sort(key=lambda x: x[0])
    return [b for _, b in kept[:max_nbrs]]


def build_occam_spatial_maps(
    target_box,
    other_boxes,
    transform: Optional[dict],
    other_scores=None,
    expand: float = 1.45,
    out_size: int = 128,
    min_score: float = 0.40,
    max_ioa: float = 0.30,
    min_px: float = 3.0,
) -> np.ndarray:
    """OccamNGP 2-ch full-resolution [2, out_size, out_size] prior:
    ch0 = clean deduplicated neighbor box occupancy [0, 1]
    ch1 = target rbox binary mask [0, 1]
    """
    from .neighbor_prompt import rasterize_neighbor_boxes_crop

    clean_other = filter_neighbor_boxes(
        target_box, other_boxes, other_scores=other_scores,
        min_score=min_score, max_ioa=max_ioa,
    )
    ch0 = rasterize_neighbor_boxes_crop(clean_other, transform, out_size=out_size, min_px=min_px)
    ch1 = rbox_target_mask_map(out_size, out_size, target_box, transform=transform, expand=expand)
    return np.stack([ch0, ch1], axis=0).astype(np.float32)



def build_occam_nbr2_maps(
    target_box,
    other_boxes,
    transform: Optional[dict],
    other_scores=None,
    expand: float = 1.45,
    out_size: int = 128,
    min_score: float = 0.40,
    max_ioa: float = 0.30,
    min_px: float = 2.0,
) -> np.ndarray:
    """OccamNGP v5 neighbor-only 2-ch [2, out_size, out_size] prior:
    ch0 = clean deduplicated neighbor box occupancy [0, 1]
    ch1 = neighbor wall proximity exp(-d_nbr / 6.0) [0, 1]
    Strictly zeros everywhere if no deduplicated neighbor falls inside crop.
    """
    import cv2
    from .neighbor_prompt import rasterize_neighbor_boxes_crop

    if not other_boxes or transform is None or not transform.get("ok"):
        return np.zeros((2, out_size, out_size), dtype=np.float32)
    clean_other = filter_neighbor_boxes(
        target_box, other_boxes, other_scores=other_scores,
        min_score=min_score, max_ioa=max_ioa,
    )
    if not clean_other:
        return np.zeros((2, out_size, out_size), dtype=np.float32)
    ch0 = rasterize_neighbor_boxes_crop(clean_other, transform, out_size=out_size, min_px=min_px)
    if float(ch0.max()) <= 1e-6:
        return np.zeros((2, out_size, out_size), dtype=np.float32)
    fg = (ch0 > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(1 - fg, cv2.DIST_L2, 3)
    ch1 = np.exp(-dist / 6.0).astype(np.float32)
    return np.stack([ch0.astype(np.float32), ch1], axis=0).astype(np.float32)


def build_occam_nbr3_maps(
    target_box,
    other_boxes,
    transform: Optional[dict],
    other_scores=None,
    expand: float = 1.45,
    out_size: int = 128,
    min_score: float = 0.40,
    max_ioa: float = 0.30,
    min_px: float = 2.0,
    edge_decay: float = 3.0,
) -> np.ndarray:
    """nbr2 的 2 通道 + 第 3 通道 = 邻居框「边场」 exp(-d_edge/3)。"""
    base = build_occam_nbr2_maps(target_box, other_boxes, transform, other_scores=other_scores,
                                 expand=expand, out_size=out_size, min_score=min_score,
                                 max_ioa=max_ioa, min_px=min_px)
    if float(base.max()) <= 1e-6 or transform is None or not transform.get("ok"):
        return np.zeros((3, out_size, out_size), dtype=np.float32)
    import cv2
    from .neighbor_prompt import _box5_corners
    from .rbox import tile_to_crop
    clean = filter_neighbor_boxes(target_box, other_boxes, other_scores=other_scores,
                                  min_score=min_score, max_ioa=max_ioa)
    if not clean:
        return np.zeros((3, out_size, out_size), dtype=np.float32)
    W, H = transform["size"]
    sx, sy = out_size / float(W), out_size / float(H)
    canvas = np.zeros((out_size, out_size), np.uint8)
    for b in clean:
        try:
            pts = tile_to_crop(_box5_corners(b), transform)
        except Exception:
            continue
        pts = (np.asarray(pts, dtype=np.float32) * np.array([sx, sy], dtype=np.float32))
        cv2.polylines(canvas, [np.rint(pts).astype(np.int32)], True, 255, 1)
    if canvas.max() == 0:
        return np.stack([base[0], base[1], np.zeros((out_size, out_size), np.float32)], axis=0)
    dist = cv2.distanceTransform((canvas == 0).astype(np.uint8), cv2.DIST_L2, 3)
    ch2 = np.exp(-dist / float(edge_decay)).astype(np.float32)
    return np.stack([base[0].astype(np.float32), base[1].astype(np.float32), ch2], axis=0).astype(np.float32)


class OccamDualNGP(nn.Module):
    """OccamNGP v5: Zero-on-Isolated Dual-Point Neighbor Field (<0.45M params)."""

    is_pre_vit: bool = True
    is_dual_ngp: bool = True

    def __init__(
        self,
        embed_dim: int = 1024,
        vis_dim: int = 1024,
        hidden: int = 48,
        proj_dim: int = 192,
        in_ch: int = 2,
        patch_size: int = 16,
        pre_cap: float = 0.10,
        res_cap: float = 0.12,
        gate_film: bool = True,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.dim = int(vis_dim)
        self.hidden = int(hidden)
        self.proj_dim = int(proj_dim)
        self.in_ch = int(in_ch)
        self.patch_size = int(patch_size)
        self.pre_cap = float(pre_cap)
        self.res_cap = float(res_cap)
        self.gate_film = bool(gate_film)

        # 1) Pre-ViT bias-free micro-steerer (~164K params)
        self.pre_net = nn.Sequential(
            nn.Conv2d(self.in_ch, 16, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=self.patch_size, stride=self.patch_size, bias=False),
            nn.GELU(),
            nn.Conv2d(32, self.embed_dim, 1, bias=False),
        )
        nn.init.zeros_(self.pre_net[-1].weight)

        # 2) Post-ViT Gated-FiLM + AuxHead (~280K params)
        groups = min(8, self.hidden)
        self.stem_in = nn.Sequential(
            nn.Conv2d(self.in_ch, self.hidden, 3, padding=1),
            nn.GroupNorm(groups, self.hidden),
            nn.SiLU(),
        )
        self.stem_b1 = nn.Sequential(
            nn.Conv2d(self.hidden, self.hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.hidden, self.hidden, 3, padding=2, dilation=2),
            nn.GroupNorm(groups, self.hidden),
        )
        self.pool_proj = nn.Conv2d(self.hidden * 2, self.hidden, 1)

        self.norm_vis = nn.LayerNorm(self.dim)
        self.norm_ngp = nn.LayerNorm(self.hidden)
        self.vis_down = nn.Linear(self.dim, self.hidden)

        self.gate_mlp = nn.Sequential(
            nn.Linear(self.hidden * 2, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.proj_dim),
        )
        self.mem_proj = nn.Linear(self.hidden, self.proj_dim)
        self.mem_norm = nn.LayerNorm(self.proj_dim)
        self.w_out = nn.Linear(self.proj_dim, self.dim)

        self.film_mlp = nn.Sequential(
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, 2 * self.dim),
        )

        self.aux_head = nn.Sequential(
            nn.Conv2d(self.hidden, self.hidden, 3, padding=1),
            nn.GroupNorm(groups, self.hidden),
            nn.SiLU(),
            nn.Conv2d(self.hidden, 2, 1),
        )

        nn.init.zeros_(self.w_out.weight)
        nn.init.zeros_(self.w_out.bias)
        nn.init.zeros_(self.film_mlp[-1].weight)
        nn.init.zeros_(self.film_mlp[-1].bias)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    @staticmethod
    def _has_nbr(memory_maps: torch.Tensor) -> torch.Tensor:
        return (memory_maps.detach().abs().amax(dim=(1, 2, 3)) > 1e-6)

    def forward_pre(
        self,
        memory_maps: torch.Tensor,
        e_rgb: torch.Tensor,
        target_hw: Optional[tuple] = None,
        aux_out: Optional[dict] = None,
    ) -> torch.Tensor:
        x = memory_maps.to(device=self.pre_net[0].weight.device, dtype=self.pre_net[0].weight.dtype)
        if target_hw is not None and (int(x.shape[-2]), int(x.shape[-1])) != tuple(int(v) for v in target_hw):
            x = F.interpolate(x, size=tuple(int(v) for v in target_hw), mode="bilinear", align_corners=False)
        raw_pre = self.pre_net(x).flatten(2).transpose(1, 2)
        from .scale_edge import cap_residual
        delta = cap_residual(raw_pre, e_rgb.float(), self.pre_cap)
        has_nbr = self._has_nbr(memory_maps).to(device=delta.device, dtype=delta.dtype)
        delta = delta * has_nbr[:, None, None]
        if aux_out is not None and isinstance(aux_out, dict):
            aux_out["has_nbr"] = self._has_nbr(memory_maps)
            with torch.no_grad():
                e_rms = float(e_rgb.detach().float().pow(2).mean().sqrt().clamp(min=1e-6))
                d_rms = float(delta.detach().float().pow(2).mean().sqrt())
                aux_out["pre_rel"] = d_rms / e_rms
        return delta

    def forward_post(
        self,
        local: torch.Tensor,
        memory_maps: Optional[torch.Tensor],
        aux_out: Optional[dict] = None,
    ) -> torch.Tensor:
        if memory_maps is None:
            return local
        orig_dtype = local.dtype
        loc_f = local.float()
        b, n_tok, _ = loc_f.shape
        side = int(round(n_tok ** 0.5))
        occ_f = memory_maps.to(device=self.w_out.weight.device, dtype=torch.float32)
        if occ_f.shape[-2] != 64 or occ_f.shape[-1] != 64:
            occ_f = F.interpolate(occ_f, size=(64, 64), mode="bilinear", align_corners=False)

        f0 = self.stem_in(occ_f)
        f_high = F.silu(f0 + self.stem_b1(f0))

        k = max(1, 64 // max(1, side))
        p_avg = F.avg_pool2d(f_high, kernel_size=k)
        p_max = F.max_pool2d(f_high, kernel_size=k)
        p_cat = torch.cat([p_avg, p_max], dim=1)
        if p_cat.shape[-2] != side or p_cat.shape[-1] != side:
            p_cat = F.adaptive_avg_pool2d(p_cat, (side, side))
        grid = self.pool_proj(p_cat).permute(0, 2, 3, 1).reshape(b, n_tok, self.hidden)
        f_ngp = self.norm_ngp(grid)

        x_norm = self.norm_vis(loc_f)
        vis_d = F.silu(self.vis_down(x_norm))

        g = torch.sigmoid(self.gate_mlp(torch.cat([vis_d, f_ngp], dim=-1)))
        mem = self.mem_norm(self.mem_proj(f_ngp))
        gamma, beta = self.film_mlp(f_ngp).chunk(2, dim=-1)
        film_term = x_norm * gamma + beta
        if self.gate_film:
            g_s = g.mean(dim=-1, keepdim=True)
            film_term = g_s * film_term
        raw_res = self.w_out(g * mem) + film_term

        from .scale_edge import cap_residual
        res = cap_residual(raw_res, loc_f, self.res_cap)
        has_nbr_bool = self._has_nbr(memory_maps)
        has_nbr = has_nbr_bool.to(device=res.device, dtype=res.dtype)
        res = res * has_nbr[:, None, None]

        if aux_out is not None and isinstance(aux_out, dict):
            aux_out["has_nbr"] = has_nbr_bool
            if self.training:
                vis_2d = vis_d.transpose(1, 2).reshape(b, self.hidden, side, side)
                vis_up = F.interpolate(vis_2d, size=f_high.shape[-2:], mode="bilinear", align_corners=False)
                aux_out["ngp_aux_logits"] = self.aux_head(f_high + vis_up)
            aux_out["instance_memory_gate"] = float(g.mean().detach())
            aux_out["ngp_g_std"] = float(g.std().detach())
            aux_out["ngp_res_rel"] = float(
                (res.detach().norm(dim=-1) / loc_f.detach().norm(dim=-1).clamp(min=1e-6)).mean()
            )
            aux_out["arch_residual_memory"] = res.pow(2).mean()

        return local + res.to(orig_dtype)

class OccamPatchPrior(nn.Module):
    """Occam's Razor single-layer Pre-ViT spatial prior injector.

    Zero-initialized Conv2d(in_ch, embed_dim, patch_size, stride=patch_size, bias=False)
    added directly to RADIO ViT patch_generator.embedder output before all 24 ViT blocks.
    Step 0 is bit-for-bit identical to baseline; Step 1 has immediate un-gated gradient.
    """

    is_pre_vit: bool = True

    def __init__(self, embed_dim: int = 1024, in_ch: int = 2, patch_size: int = 16):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.in_ch = int(in_ch)
        self.patch_size = int(patch_size)
        self.proj = nn.Conv2d(self.in_ch, self.embed_dim,
                              kernel_size=self.patch_size, stride=self.patch_size, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, memory_maps: torch.Tensor, target_hw: Optional[tuple] = None,
                aux_out: Optional[dict] = None) -> torch.Tensor:
        x = memory_maps.to(device=self.proj.weight.device, dtype=self.proj.weight.dtype)
        if target_hw is not None and (int(x.shape[-2]), int(x.shape[-1])) != tuple(int(v) for v in target_hw):
            x = F.interpolate(x, size=tuple(int(v) for v in target_hw), mode="bilinear", align_corners=False)
        delta = self.proj(x).flatten(2).transpose(1, 2)
        if aux_out is not None and isinstance(aux_out, dict):
            with torch.no_grad():
                aux_out["occam_w_rms"] = float(self.proj.weight.detach().float().pow(2).mean().sqrt())
                aux_out["occam_delta_rms"] = float(delta.detach().float().pow(2).mean().sqrt())
        return delta


class InstanceMemory(nn.Module):
    """多通道空间条件（占用+目标SDF/边界+Voronoi分界）64×64 → depthwise CNN → 64 token 加性注入。

    输入 `[B,in_ch,64,64]`；输出与 local 同形的加性修正。
    门控零初始化 → step0 与基线逐位一致，可从任意 ckpt 热启动。
    """

    def __init__(self, dim: int = 1024, hidden: int = 64, ls_max: Optional[float] = None,
                 res_cap: Optional[float] = None, in_ch: int = 2,
                 has_nbr_gate: bool = False):
        super().__init__()
        self.dim = dim
        self.in_ch = int(in_ch)
        self.ls_max, self.res_cap = ls_max, res_cap
        self.has_nbr_gate = bool(has_nbr_gate)
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_ch, hidden, 3, padding=1, groups=1), nn.GELU(),      # 融合空间通道
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden), nn.GELU(),  # depthwise 几何
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden), nn.GELU(),
        )
        # 8×8 网格 → 64 token（与视觉 token 一一对应，不改序列长度）
        self.proj = nn.Linear(hidden, dim)
        # 逐通道门控：零初始化线性输出（非 sigmoid——sigmoid(0)=0.5 会破坏 step0 恒等）。
        # 零初始化 → step0 严格恒等，但 ∂(res)/∂(gate_mlp 权重) ≠ 0，第一步就能学。
        self.gate_mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                      nn.Linear(hidden, dim))
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(self, local: torch.Tensor, occ_edge: Optional[torch.Tensor],
                aux_out: Optional[dict] = None) -> torch.Tensor:
        """local `[B,64,D]`；occ_edge `[B,2,64,64]`（None = 恒等返回）。"""
        if occ_edge is None:
            return local
        b = local.shape[0]
        f = self.stem(occ_edge.to(self.proj.weight.dtype))          # [B,C,64,64]
        f = F.avg_pool2d(f, kernel_size=64 // MEM_SIDE)             # [B,C,8,8] → 对齐视觉网格
        grid = f.permute(0, 2, 3, 1).reshape(b, MEM_SIZE, -1)       # [B,64,C]
        mem = self.proj(grid)                                        # [B,64,D]
        g = torch.tanh(self.gate_mlp(grid))                         # [B,64,D] 零初始化=0，±1 限幅
        res = g * mem
        if self.has_nbr_gate:
            # Strict zero-on-isolated: a sample with no neighbour anywhere in the
            # prior receives exactly zero residual, so the module cannot alter
            # isolated buildings (the failure mode the occam design calls out).
            has = (occ_edge.abs().flatten(1).max(1)[0] > 1e-6).to(res.dtype)
            res = res * has[:, None, None]
        from .scale_edge import cap_residual
        res = cap_residual(res, local, self.res_cap)
        if aux_out is not None:
            aux_out["instance_memory_gate"] = float(g.mean().detach())
            aux_out["arch_residual_memory"] = res.pow(2).mean()
        return local + res



# === NGP-v2 (InstanceMemoryV2) ===
def rasterize_ngp_aux_targets(
    target_poly,
    other_polys,
    transform: Optional[dict],
    out_size: int = 64,
    min_px: float = 2.0,
    other_aabbs=None,
) -> np.ndarray:
    # Rasterize [2, out_size, out_size] auxiliary training masks in crop space:
    # ch0 = target building polygon GT mask, ch1 = neighbor polygons union mask.
    # Used ONLY as auxiliary loss supervision during training (never at inference).
    from PIL import Image, ImageDraw
    from .rbox import tile_to_crop
    from .neighbor_prompt import clip_poly_to_box, _crop_tile_aabb, _aabb_overlap

    out = np.zeros((2, out_size, out_size), dtype=np.float32)
    if transform is None or not transform.get("ok"):
        return out
    W, H = transform["size"]
    if W <= 0 or H <= 0:
        return out
    sx, sy = out_size / float(W), out_size / float(H)

    def _draw_list(polys, ch_idx: int, use_aabb: bool = False):
        canvas = Image.new("L", (out_size, out_size), 0)
        draw = ImageDraw.Draw(canvas)
        crop_bb = _crop_tile_aabb(float(W), float(H), transform) if use_aabb else None
        hit = False
        for idx_p, poly in enumerate(polys):
            if use_aabb and other_aabbs is not None and not _aabb_overlap(other_aabbs[idx_p], crop_bb):
                continue
            if not poly or len(poly) < 3:
                continue
            clipped = clip_poly_to_box(tile_to_crop(poly, transform), float(W), float(H))
            if len(clipped) < 3:
                continue
            xs = [pt[0] for pt in clipped]
            ys = [pt[1] for pt in clipped]
            if (max(xs) - min(xs)) < min_px or (max(ys) - min(ys)) < min_px:
                continue
            draw.polygon([(pt[0] * sx, pt[1] * sy) for pt in clipped], fill=255)
            hit = True
        if hit:
            out[ch_idx] = (np.asarray(canvas, dtype=np.float32) / 255.0).clip(0.0, 1.0)

    if target_poly is not None:
        _draw_list([target_poly], 0, use_aabb=False)
    if other_polys:
        _draw_list(other_polys, 1, use_aabb=(other_aabbs is not None))
    return out


class InstanceMemoryV2(nn.Module):
    # NGP-v2: Dual-Norm + Open-Start Content Gate + FiLM + Zero-Init Output Proj + Aux Spatial Head.

    def __init__(
        self,
        dim: int = 1024,
        hidden: int = 64,
        proj_dim: int = 256,
        res_cap: Optional[float] = 0.25,
        in_ch: int = 3,
        gate_film: bool = False,
    ):
        super().__init__()
        self.dim = int(dim)
        self.hidden = int(hidden)
        self.proj_dim = int(proj_dim)
        self.in_ch = int(in_ch)
        self.res_cap = res_cap
        # NGP-v2.1：门控 FiLM。False 时与 v55(NGP-v2) 逐位一致（旧 ckpt 完全向后兼容）
        self.gate_film = bool(gate_film)

        groups = min(8, self.hidden)
        self.stem_in = nn.Sequential(
            nn.Conv2d(self.in_ch, self.hidden, 3, padding=1),
            nn.GroupNorm(groups, self.hidden),
            nn.SiLU(),
        )
        self.stem_b1 = nn.Sequential(
            nn.Conv2d(self.hidden, self.hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.hidden, self.hidden, 3, padding=2, dilation=2),
            nn.GroupNorm(groups, self.hidden),
        )
        self.pool_proj = nn.Conv2d(self.hidden * 2, self.hidden, 1)

        self.norm_vis = nn.LayerNorm(self.dim)
        self.norm_ngp = nn.LayerNorm(self.hidden)
        self.vis_down = nn.Linear(self.dim, self.hidden)

        self.gate_mlp = nn.Sequential(
            nn.Linear(self.hidden * 2, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.proj_dim),
        )
        self.mem_proj = nn.Linear(self.hidden, self.proj_dim)
        self.mem_norm = nn.LayerNorm(self.proj_dim)
        self.w_out = nn.Linear(self.proj_dim, self.dim)

        self.film_mlp = nn.Sequential(
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, 2 * self.dim),
        )

        self.aux_head = nn.Sequential(
            nn.Conv2d(self.hidden, self.hidden, 3, padding=1),
            nn.GroupNorm(groups, self.hidden),
            nn.SiLU(),
            nn.Conv2d(self.hidden, 2, 1),
        )

        # Zero-init ONLY final output projections so step-0 is identity while gate ~ 0.5 stays alive.
        nn.init.zeros_(self.w_out.weight)
        nn.init.zeros_(self.w_out.bias)
        nn.init.zeros_(self.film_mlp[-1].weight)
        nn.init.zeros_(self.film_mlp[-1].bias)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(
        self,
        local: torch.Tensor,
        occ_edge: Optional[torch.Tensor],
        aux_out: Optional[dict] = None,
    ) -> torch.Tensor:
        if occ_edge is None:
            return local

        orig_dtype = local.dtype
        loc_f = local.float()
        b, n_tok, _ = loc_f.shape
        side = int(round(n_tok ** 0.5))
        occ_f = occ_edge.float()

        f0 = self.stem_in(occ_f)
        f_high = F.silu(f0 + self.stem_b1(f0))

        k = max(1, 64 // max(1, side))
        p_avg = F.avg_pool2d(f_high, kernel_size=k)
        p_max = F.max_pool2d(f_high, kernel_size=k)
        p_cat = torch.cat([p_avg, p_max], dim=1)
        if p_cat.shape[-2] != side or p_cat.shape[-1] != side:
            p_cat = F.adaptive_avg_pool2d(p_cat, (side, side))
        grid = self.pool_proj(p_cat).permute(0, 2, 3, 1).reshape(b, n_tok, self.hidden)
        f_ngp = self.norm_ngp(grid)

        x_norm = self.norm_vis(loc_f)
        vis_d = F.silu(self.vis_down(x_norm))

        g = torch.sigmoid(self.gate_mlp(torch.cat([vis_d, f_ngp], dim=-1)))
        mem = self.mem_norm(self.mem_proj(f_ngp))
        gamma, beta = self.film_mlp(f_ngp).chunk(2, dim=-1)
        film_term = x_norm * gamma + beta
        if self.gate_film:
            # NGP-v2.1：用内容门控的空间均值门控 FiLM 分支，
            # 避免"孤立建筑/无需修正区域"也被无条件注入 FiLM 扰动（v55 中该分支未过门控 → 顶死 res_cap）
            g_s = g.mean(dim=-1, keepdim=True)
            film_term = g_s * film_term
        raw_res = self.w_out(g * mem) + film_term

        from .scale_edge import cap_residual
        res = cap_residual(raw_res, loc_f, self.res_cap)

        if aux_out is not None:
            if self.training:
                vis_2d = vis_d.transpose(1, 2).reshape(b, self.hidden, side, side)
                vis_up = F.interpolate(vis_2d, size=f_high.shape[-2:], mode="bilinear", align_corners=False)
                aux_out["ngp_aux_logits"] = self.aux_head(f_high + vis_up)
            aux_out["instance_memory_gate"] = float(g.mean().detach())
            aux_out["ngp_g_std"] = float(g.std().detach())
            aux_out["ngp_res_rel"] = float(
                (res.detach().norm(dim=-1) / loc_f.detach().norm(dim=-1).clamp(min=1e-6)).mean()
            )
            aux_out["arch_residual_memory"] = res.pow(2).mean()

        return local + res.to(orig_dtype)


def attach_instance_memory(model, dim: int = 1024, hidden: int = 64,
                           ls_max: Optional[float] = None,
                           res_cap: Optional[float] = None, verbose: bool = True,
                           target_map_mode: str = "edge",
                           in_ch: Optional[int] = None,
                           ngp_version: int = 1,
                           proj_dim: int = 256,
                           gate_film: Optional[bool] = None,
                           res_l2_lambda: float = 0.0) -> dict:
    inner = getattr(model, "module", model)
    if in_ch is None:
        in_ch = 3 if str(target_map_mode) == "sdf_voronoi" else 2
    ver = int(ngp_version)
    if ver == 5 or str(target_map_mode) == "occam_nbr2":
        pg = inner.vision_model.radio_model.model.patch_generator
        patch_size = int(getattr(pg, "patch_size", 16))
        embed_dim = int(getattr(pg, "embed_dim", dim))
        ref = next(inner.projector.parameters())
        eff_hidden = 48 if int(hidden) == 64 else int(hidden)
        eff_proj = 192 if int(proj_dim) == 256 else int(proj_dim)
        eff_cap = 0.12 if res_cap is None else float(res_cap)
        mod = OccamDualNGP(
            embed_dim=embed_dim, vis_dim=dim, hidden=eff_hidden, proj_dim=eff_proj,
            in_ch=int(in_ch), patch_size=patch_size, pre_cap=0.10, res_cap=eff_cap,
            gate_film=True,
        )
        mod.target_map_mode = str(target_map_mode)
        inner.instance_memory = mod.to(device=ref.device, dtype=torch.float32)
        n = sum(p.numel() for p in mod.parameters())
        if verbose:
            print(f"[instance_memory v5 OccamDualNGP] attached(fp32, dual pre+post): embed_dim={embed_dim} "
                  f"vis_dim={dim} hidden={eff_hidden} proj_dim={eff_proj} in_ch={int(in_ch)} "
                  f"pre_cap=0.10 res_cap={eff_cap} map={target_map_mode} -> {n/1e6:.2f}M params", flush=True)
        return {"instance_memory": True, "ngp_version": 5, "dim": int(dim),
                "embed_dim": int(embed_dim), "memory_hidden": int(eff_hidden),
                "memory_proj_dim": int(eff_proj), "memory_in_ch": int(in_ch),
                "memory_params": int(n), "patch_size": int(patch_size),
                "res_cap": eff_cap, "gate_film": True, "target_map_mode": str(target_map_mode),
                "ngp_res_l2_lambda": float(res_l2_lambda), "pre_vit": True, "dual_ngp": True}
    if ver == 4 or str(target_map_mode) == "occam_clean":
        pg = inner.vision_model.radio_model.model.patch_generator
        patch_size = int(getattr(pg, "patch_size", 16))
        embed_dim = int(getattr(pg, "embed_dim", dim))
        ref = next(inner.projector.parameters())
        mod = OccamPatchPrior(embed_dim=embed_dim, in_ch=int(in_ch), patch_size=patch_size)
        mod.target_map_mode = str(target_map_mode)
        inner.instance_memory = mod.to(device=ref.device, dtype=torch.float32)
        n = sum(p.numel() for p in mod.parameters())
        if verbose:
            print(f"[instance_memory v4 OccamPatchPrior] attached(fp32, pre_vit): embed_dim={embed_dim} "
                  f"in_ch={int(in_ch)} patch={patch_size} map={target_map_mode} -> {n/1e6:.2f}M params", flush=True)
        return {"instance_memory": True, "ngp_version": 4, "dim": int(embed_dim),
                "memory_in_ch": int(in_ch), "memory_params": int(n),
                "patch_size": int(patch_size), "target_map_mode": str(target_map_mode),
                "pre_vit": True}
    if gate_film is None:
        gate_film = bool(ver >= 3)
    gate_film = bool(gate_film)
    if gate_film and ver < 3:
        ver = 3
    ref = next(inner.projector.parameters())
    if ver >= 2:
        eff_cap = 0.25 if res_cap is None else res_cap
        mod = InstanceMemoryV2(dim=dim, hidden=hidden, proj_dim=proj_dim,
                               res_cap=eff_cap, in_ch=int(in_ch),
                               gate_film=gate_film)
        mod.target_map_mode = str(target_map_mode)
        inner.instance_memory = mod.to(device=ref.device, dtype=torch.float32)
        n = sum(p.numel() for p in mod.parameters())
        if verbose:
            print(f"[instance_memory v{'2.1' if gate_film else '2'}] attached(fp32): hidden={hidden} "
                  f"proj_dim={proj_dim} in_ch={int(in_ch)} map={target_map_mode} res_cap={eff_cap} "
                  f"gate_film={gate_film} res_l2={res_l2_lambda} -> {n/1e6:.2f}M params", flush=True)
        return {"instance_memory": True, "ngp_version": int(ver), "dim": int(dim),
                "memory_hidden": int(hidden), "memory_proj_dim": int(proj_dim),
                "memory_in_ch": int(in_ch), "memory_params": int(n),
                "res_cap": eff_cap, "target_map_mode": str(target_map_mode),
                "gate_film": gate_film, "ngp_res_l2_lambda": float(res_l2_lambda)}

    mod = InstanceMemory(dim=dim, hidden=hidden, ls_max=ls_max, res_cap=res_cap, in_ch=int(in_ch))
    mod.target_map_mode = str(target_map_mode)
    inner.instance_memory = mod.to(device=ref.device, dtype=ref.dtype)
    n = sum(p.numel() for p in mod.parameters())
    if verbose:
        print(f"[instance_memory] attached: hidden={hidden} in_ch={int(in_ch)} map={target_map_mode} -> {n/1e6:.2f}M params", flush=True)
    return {"instance_memory": True, "ngp_version": 1, "dim": int(dim), "memory_hidden": int(hidden),
            "memory_in_ch": int(in_ch), "memory_params": int(n), "res_cap": res_cap,
            "target_map_mode": str(target_map_mode)}


def maybe_attach_from_ckpt(model, ckpt_dir, verbose: bool = True):
    import json
    from pathlib import Path

    path = Path(ckpt_dir) / "arch.json"
    if not path.exists():
        return None
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if not bool(cfg.get("instance_memory", False)):
        return None
    tmode = str(cfg.get("target_map_mode", "edge"))
    in_ch = int(cfg.get("memory_in_ch", 3 if tmode == "sdf_voronoi" else 2))
    ver = int(cfg.get("ngp_version", 1))
    proj_dim = int(cfg.get("memory_proj_dim", 256))
    gf = cfg.get("gate_film", None)
    info = attach_instance_memory(
        model, dim=int(cfg.get("dim", 1024)),
        hidden=int(cfg.get("memory_hidden", 64)),
        ls_max=cfg.get("ls_max"), res_cap=cfg.get("res_cap"), verbose=verbose,
        target_map_mode=tmode, in_ch=in_ch, ngp_version=ver, proj_dim=proj_dim,
        gate_film=(None if gf is None else bool(gf)),
        res_l2_lambda=float(cfg.get("ngp_res_l2_lambda", 0.0) or 0.0))
    return info
