"""方案 A：多局部视觉输入、单次联合多边形输出。

不改变任何既有坐标 token 的含义：每栋建筑沿用原 VectorLLM 的裁剪内 128 网格。
N 组局部视觉 token 按顺序拼入 prompt，输出 N 段普通 `<xN><yN>` 多边形。
第 i 段的生成既能看到全部局部视觉输入，也能通过因果注意力看到前 i-1 段的输出。
"""
from __future__ import annotations

from typing import Sequence

from .prompts import PIXEL_TOKEN

END = (0, 127)  # 段结束哨兵；段首用重复 (0,0)，不复用段尾


def greedy_decode_embeddings(model, input_embeds, attention_mask, eos_id, max_new_tokens=640,
                             use_cache=False, suppress_eos_steps=0):
    """联合视觉 prompt 的显式解码。

    默认 use_cache=False：每步重算 prompt+已生成坐标，保证 RoPE/cache_position
    与训练前向完全一致。多区域输入下 HF DynamicCache 的位置状态已观察到异常；
    这里优先正确性，之后可用静态 cache 优化速度。
    """
    import torch
    prompt_len = input_embeds.shape[1]
    generated = []
    embed_layer = model.language_model.get_input_embeddings()
    for _ in range(max_new_tokens):
        out = model.language_model(inputs_embeds=input_embeds,
                                   attention_mask=attention_mask,
                                   use_cache=False, return_dict=True)
        logits = out.logits[:, -1].clone()
        if len(generated) < suppress_eos_steps:
            logits[:, eos_id] = float('-inf')
        next_id = logits.argmax(dim=-1, keepdim=True)
        token = int(next_id[0, 0])
        generated.append(token)
        if token == eos_id:
            break
        new_embed = embed_layer(next_id)
        input_embeds = torch.cat([input_embeds, new_embed], dim=1)
        attention_mask = torch.cat([
            attention_mask,
            torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype,
                       device=attention_mask.device)], dim=1)
    return generated


def _unused_cached_decoder(model, input_embeds, attention_mask, eos_id, max_new_tokens=640):
    past = None
    generated = []
    embeds = input_embeds
    mask = attention_mask
    for step in range(max_new_tokens):
        if past is None:
            out = model.language_model(inputs_embeds=embeds, attention_mask=mask,
                                       use_cache=True, return_dict=True)
        else:
            out = model.language_model(input_ids=next_id, past_key_values=past,
                                       attention_mask=mask, use_cache=True,
                                       return_dict=True)
        past = out.past_key_values
        next_id = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        token = int(next_id[0, 0])
        generated.append(token)
        if token == eos_id:
            break
        mask = torch.cat([mask, torch.ones((mask.shape[0], 1), dtype=mask.dtype,
                                           device=mask.device)], dim=1)
    return generated


def prompt_for_global_regions(n_regions: int) -> str:
    """方案 B：整图全局 token + 顺序绑定的局部区域 token。

    每个 `Polygon i:` 文本条件紧邻第 i 个局部 crop，输入顺序就是监督输出顺序。
    """
    visual = [f"Global image: {PIXEL_TOKEN * 64}"]
    for i in range(n_regions):
        visual.append(f"Polygon {i + 1} local image: {PIXEL_TOKEN * 64}")
    visual_text = "\n".join(visual)
    question = (
        f"The global image contains {n_regions} target buildings. "
        "After each local image, output that region's polygon using its local "
        "128 by 128 coordinate grid, preserving the input order. Close every "
        "polygon by repeating its first vertex. Do not merge or omit regions."
    )
    return (f"<|im_start|>user\n{visual_text}\n{question}<|im_end|>\n"
            "<|im_start|>assistant\n")


def polygons_to_interleaved_target(polygons, transforms, grid_size=128, max_vertices=64,
                                   clip_to_crop=False):
    """方案 B 训练目标：`Polygon i:` + 局部多边形；视觉由数据管线交错注入。"""
    from .geometry import pixel_to_grid
    from .rbox import tile_to_crop
    parts=[]
    for poly,tfm in zip(polygons,transforms):
        if not tfm.get('ok') or len(poly)<3: continue
        cp = tile_to_crop(poly, tfm)
        if clip_to_crop:
            # Building partly outside the crop: supervise the VISIBLE part rather
            # than clamping the outside vertices onto the border. Clamping teaches
            # the model to pile vertices on the canvas edge (measured: 21.6% of
            # vertices became border vertices, and GT-box mAP dropped 0.076).
            cp = _clip_poly_to_rect(cp, tfm['size'])
            if cp is None:
                continue
        grid=pixel_to_grid(cp,tfm['size'],grid_size)
        # 统一起点(左上最近)与顺时针绕向：降低首顶点熵，与底座指令对齐
        from .geometry import canonicalize_polygon
        grid=canonicalize_polygon(grid)[:max_vertices]
        if len(grid)<3: continue
        if grid[-1]!=grid[0]: grid.append(grid[0])
        body=''.join(f'<{a}{v}>' for xy in grid for a,v in zip('xy',xy))
        parts.append(f'Polygon {len(parts)+1}: '+body)
    return '\n'.join(parts),len(parts)


def _clip_poly_to_rect(pts, size):
    """Clip a crop-frame polygon to the crop rectangle; None if <3 vertices remain."""
    try:
        from shapely.geometry import Polygon as _P, box as _box
        g = _P(pts)
        if not g.is_valid:
            g = g.buffer(0)
        if g.is_empty:
            return None
        g = g.intersection(_box(0, 0, size[0], size[1]))
        if g.is_empty:
            return None
        if g.geom_type == 'MultiPolygon':
            if not len(g.geoms):
                return None
            g = max(g.geoms, key=lambda x: x.area)
        if g.geom_type != 'Polygon' or g.area <= 0:
            return None
        c = list(g.exterior.coords)
        return c if len(c) >= 4 else None
    except Exception:
        return None


def prompt_for_regions(n_regions: int, tokens_per_region: int = 64) -> str:
    """N 组局部输入的严格 prompt；复用现有像素占位符，不扩词表。

    tokens_per_region：视觉 token 数（128 分辨率=64，HiRes 256=256）。
    直接乘 `PIXEL_TOKEN` 展开而不是调用含 replace 的旧辅助函数：
    placeholder 自身含 `<pixel>`，对多区域整段 replace 会错误展开成 64²。
    """
    visual = "\n".join(f"Building region {i + 1}: " + PIXEL_TOKEN * tokens_per_region
                       for i in range(n_regions))
    question = (
        f"There are {n_regions} ordered building regions above. "
        "Output exactly one polygon for each region in the same order, "
        "using its local 128 by 128 coordinate grid. Write 'Polygon 1:' before "
        "the first polygon and 'Polygon 2:' before the second polygon, and continue "
        "this pattern for all regions. Close every polygon by repeating its first "
        "vertex. Do not stop until every region has a polygon. Do not merge buildings."
    )
    return (f"<|im_start|>user\n{visual}\n{question}<|im_end|>\n"
            "<|im_start|>assistant\n")


def polygons_to_target(polygons, transforms, grid_size=128, max_vertices=64):
    """联合输出：每段以普通文本 `Building i:` 开头，随后是完整局部坐标。

    区域编号复用语言模型已有文本 token，不扩词表；局部 x/y 精度不变。
    文本显式分段，避免把段落语法隐含在坐标值里。
    """
    from .geometry import pixel_to_grid
    from .rbox import tile_to_crop
    parts=[]
    for poly,tfm in zip(polygons,transforms):
        if not tfm.get('ok') or len(poly)<3: continue
        cp = tile_to_crop(poly, tfm)
        if clip_to_crop:
            # Building partly outside the crop: supervise the VISIBLE part rather
            # than clamping the outside vertices onto the border. Clamping teaches
            # the model to pile vertices on the canvas edge (measured: 21.6% of
            # vertices became border vertices, and GT-box mAP dropped 0.076).
            cp = _clip_poly_to_rect(cp, tfm['size'])
            if cp is None:
                continue
        grid=pixel_to_grid(cp,tfm['size'],grid_size)
        # 统一起点(左上最近)与顺时针绕向：降低首顶点熵，与底座指令对齐
        from .geometry import canonicalize_polygon
        grid=canonicalize_polygon(grid)[:max_vertices]
        if len(grid)<3: continue
        if grid[-1]!=grid[0]: grid.append(grid[0])
        body=''.join(f'<{a}{v}>' for xy in grid for a,v in zip('xy',xy))
        parts.append(f'Polygon {len(parts)+1}: '+body)
    return '\n'.join(parts),len(parts)
