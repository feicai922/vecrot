"""LeJEPA 轮廓后端（32M：LeJEPA ViT-S/16 + OccamDualNGP + Qwen3，自回归逐框输出）。

推理契约与其它 vectorizer 完全一致：吃 coordinator 已经裁好的 ``crop_rgb``，
吐裁剪图像素坐标的多边形。差别只有模型本身：

* 输入分辨率由 checkpoint 的 ``arch.json`` 决定（J15 为 224，``n_vis=196``）；
* NGP 开关开着时，需要**同瓦片其它检测框**做邻居先验（2 通道 128×128 占用/墙距图）——
  这些框由 coordinator 放进 ``crop_meta["neighbor_rboxes"]``（源像素 rbox 列表）；
* 解码用 ``greedy_generate``，逐框最多 ``max_new_tokens``（默认 64）个坐标 token。

为什么单独一个后端、不并进 ``VecrotBackend``：两者模型结构、词表、预处理和
记忆图完全不同；LeJEPA 的代码是 ``vecrot/lib/vectorllm_v2`` 的自包含副本，
不改动老 VectorLLM 的 ``vecrot/lib/vectorllm``，避免把旧后端一起带崩。
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Sequence

import numpy as np

from .backends import PolygonResult, VectorizeNotAvailable, _OOM

#: 与训练一致的网格（128×128）与最少顶点数
GRID = 128
NMIN = 3


def _lib_dir() -> str:
    """``<repo>/vecrot/lib`` —— 里面有打包好的 ``vectorllm_v2``。"""
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    return os.path.join(repo, "vecrot", "lib")


def _ensure_lib_path() -> None:
    lib = _lib_dir()
    if os.path.isdir(lib) and lib not in sys.path:
        sys.path.insert(0, lib)


class LeJepaBackend:
    name = "lejepa"

    def __init__(self, options: dict):
        self.ckpt = options.get("vector_ckpt") or options.get("ckpt") or ""
        #: 可选覆盖 checkpoint arch.json 里的训练机绝对路径
        self.lejepa_dir = options.get("lejepa_dir") or ""
        self.radio_dir = options.get("radio_dir") or ""
        self.device = options.get("device") or "cuda:0"
        self.batch = max(int(options.get("vector_batch", 4)), 1)
        self.max_new_tokens = int(options.get("max_new_tokens", 64))
        self.valid_polygons = bool(options.get("valid_polygons", True))
        self.max_retries = int(options.get("max_retries", 1))
        self._model = None
        self._tok = None
        self._ip = None
        self._prefix_ids = None
        self._meta: dict = {}
        self._use_ngp = False
        self._ngp_in_ch = 2

    # ------------------------------------------------------------------ setup
    def _check_prereqs(self) -> None:
        if not self.ckpt or not os.path.isdir(self.ckpt):
            raise VectorizeNotAvailable(
                "VECTOR_CKPT_MISSING",
                f"LeJEPA checkpoint 目录不存在：{self.ckpt!r}；请在 model.json 的 "
                "vector.ckpt 指向含 arch.json + trainable.pt 的目录")
        for name in ("arch.json", "trainable.pt"):
            if not os.path.isfile(os.path.join(self.ckpt, name)):
                raise VectorizeNotAvailable(
                    "VECTOR_CKPT_INCOMPLETE",
                    f"{self.ckpt} 缺少 {name}（LeJEPA checkpoint 必须含 arch.json + trainable.pt）")
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            import timm  # noqa: F401
            import safetensors  # noqa: F401
        except ImportError as exc:
            raise VectorizeNotAvailable(
                "VECTOR_ENV_INCOMPLETE",
                f"当前解释器不是 vector 环境（缺 {exc.name}）；"
                "请用 deployment manifest 里 vecrot-vllm 的 python.exe") from exc

    def _resolved_meta(self) -> dict:
        with open(os.path.join(self.ckpt, "arch.json"), encoding="utf-8") as f:
            meta = json.load(f)
        return meta

    def prepare(self) -> dict:
        self._check_prereqs()
        _ensure_lib_path()
        import torch
        from vectorllm_v2.lejepa_model import LeJEPAVectorModel, perbox_prompt_prefix
        from vectorllm_v2.image_processor import VectorLLMImageProcessor

        meta = self._resolved_meta()
        self._meta = meta
        overrides = {}
        if self.lejepa_dir:
            overrides["lejepa_dir"] = self.lejepa_dir
        if self.radio_dir:
            overrides["radio_dir"] = self.radio_dir
        if meta.get("vision_arch", "lejepa_s16") == "lejepa_s16":
            trunk_dir = overrides.get("lejepa_dir") or meta.get("lejepa_dir", "")
            if not os.path.isfile(os.path.join(trunk_dir, "model.safetensors")):
                raise VectorizeNotAvailable(
                    "VECTOR_LEJEPA_TRUNK_MISSING",
                    f"LeJEPA 视觉塔权重不存在：{trunk_dir!r}/model.safetensors；"
                    "请把 lejepa-vits16-pretrain-in1k 目录放到模型包里，并在 "
                    "model.json 的 vector.lejepa_dir 指过去")
        if meta.get("pe_mode", "off") != "off":
            raise VectorizeNotAvailable(
                "VECTOR_PE_UNSUPPORTED",
                "PairExchange 模型（pe_mode != off）需要邻居裁片联合编码，"
                "当前插件只支持 pe_mode=off（J15 即 off）")

        try:
            model, tok = LeJEPAVectorModel.from_checkpoint(
                self.ckpt, device=self.device, override_ngp=overrides or None)
        except FileNotFoundError as exc:
            raise VectorizeNotAvailable(
                "VECTOR_CKPT_INCOMPLETE",
                f"加载 LeJEPA checkpoint 失败（缺文件）：{exc}") from exc
        model.eval()
        self._model = model
        self._tok = tok
        self._meta = dict(meta)
        self._meta.update(overrides)
        self._use_ngp = bool(meta.get("use_ngp", False))
        self._ngp_in_ch = int(meta.get("ngp_in_ch", 2))

        local = int(meta.get("local_res", 224))
        n_vis = int(meta.get("n_vis") or (local // 16) ** 2)
        self._local = local
        self._n_vis = n_vis
        self._ip = VectorLLMImageProcessor(
            do_resize=True, do_rescale=True, do_normalize=False,
            do_convert_rgb=True, pre_resize_size=None, resized_size=local,
            patch_size=16)

        dev = next(model.parameters()).device
        ids = tok(perbox_prompt_prefix(n_vis=n_vis), add_special_tokens=False)["input_ids"]
        self._prefix_ids = torch.tensor(ids, dtype=torch.long, device=dev)

        n_params = sum(p.numel() for p in model.parameters())
        return {
            "backend": self.name,
            "ckpt": self.ckpt,
            "lejepa_dir": self._meta.get("lejepa_dir"),
            "vision_arch": meta.get("vision_arch"),
            "local_res": local,
            "n_vis": n_vis,
            "use_ngp": self._use_ngp,
            "ngp_in_ch": self._ngp_in_ch,
            "vocab_size": meta.get("vocab_size"),
            "params": n_params,
            "device": self.device,
            "batch": self.batch,
            "max_new_tokens": self.max_new_tokens,
            "valid_polygons": self.valid_polygons,
        }

    # --------------------------------------------------------------- inference
    def predict(self, tasks: Sequence[dict]) -> list[PolygonResult]:
        if self._model is None:
            raise VectorizeNotAvailable("VECTOR_NOT_PREPARED", "prepare() 未成功调用")
        out: list[PolygonResult] = []
        for s in range(0, len(tasks), self.batch):
            chunk = list(tasks[s:s + self.batch])
            out.extend(self._predict_with_retry(chunk))
        return out

    def _predict_with_retry(self, chunk: list[dict]) -> list[PolygonResult]:
        attempts = 0
        current = list(chunk)
        while current:
            try:
                return self._predict_chunk(current)
            except _OOM:
                if attempts >= self.max_retries:
                    return [PolygonResult("error", reason=f"OOM after {attempts} retries")
                            for _ in current]
                attempts += 1
                if len(current) == 1:
                    return [PolygonResult("error", reason="OOM on single item")]
                half = max(len(current) // 2, 1)
                return (self._predict_with_retry(current[:half])
                        + self._predict_with_retry(current[half:]))
        return []

    def _ngp_maps(self, task: dict, crop_hw: tuple[int, int]) -> np.ndarray | None:
        """按 checkpoint 的 NGP 开关构造 2/3 通道邻居图；无邻居时返回全零。"""
        if not self._use_ngp:
            return None
        from vectorllm_v2.instance_memory import (build_occam_nbr2_maps,
                                                  build_occam_nbr3_maps)

        meta = task.get("crop_meta") or {}
        tfm = meta.get("transform") or {}
        src_rbox = tfm.get("det_rbox_source_px")
        crop_size = tfm.get("crop_size") or [crop_hw[1], crop_hw[0]]
        if not src_rbox or not crop_size:
            return np.zeros((self._ngp_in_ch, GRID, GRID), dtype=np.float32)
        c = (float(src_rbox[0]), float(src_rbox[1]))
        tf = {"ok": True, "c": c, "angle": float(src_rbox[4]),
              "size": (float(crop_size[0]), float(crop_size[1]))}
        others = meta.get("neighbor_rboxes") or []
        expand = float(tfm.get("expand", 1.45))
        if self._ngp_in_ch >= 3:
            maps = build_occam_nbr3_maps(src_rbox, others, tf, expand=expand,
                                         out_size=GRID)
        else:
            maps = build_occam_nbr2_maps(src_rbox, others, tf, expand=expand,
                                         out_size=GRID)
        return maps.astype(np.float32)

    def _predict_chunk(self, chunk: Sequence[dict]) -> list[PolygonResult]:
        import torch
        from PIL import Image
        from vectorllm_v2.geometry import grid_to_pixel, parse_polygon

        dev = next(self._model.parameters()).device
        t0 = time.perf_counter()
        try:
            pvs = []
            for t in chunk:
                rgb = np.asarray(t["crop_rgb"], dtype=np.uint8)
                img = Image.fromarray(rgb)
                pv = self._ip(img, return_tensors="pt")["pixel_values"][0]
                pvs.append(pv)
            pv = torch.stack(pvs).to(dev)
            mm = None
            if self._use_ngp:
                maps = []
                for t in chunk:
                    rgb = np.asarray(t["crop_rgb"])
                    ar = self._ngp_maps(t, (rgb.shape[0], rgb.shape[1]))
                    maps.append(torch.from_numpy(ar))
                mm = torch.stack(maps).to(dev)
            with torch.no_grad():
                texts, _lens = self._model.greedy_generate(
                    self._prefix_ids, pv, self._tok,
                    memory_maps=mm, max_new_tokens=self.max_new_tokens)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise _OOM(str(exc)) from exc
            return [PolygonResult("error", reason=f"RuntimeError:{str(exc)[:240]}")
                    for _ in chunk]

        elapsed = (time.perf_counter() - t0) / max(len(chunk), 1)
        try:
            from vectorllm_v2.poly_repair import make_polygon_valid
        except Exception:                          # noqa: BLE001 - 可选依赖
            make_polygon_valid = None

        out: list[PolygonResult] = []
        for t, text in zip(chunk, texts):
            pts = parse_polygon(text)
            if len(pts) < NMIN:
                out.append(PolygonResult("empty", reason=f"vertices<{NMIN}",
                                         elapsed_s=elapsed))
                continue
            rgb = np.asarray(t["crop_rgb"])
            poly = grid_to_pixel(pts, (rgb.shape[1], rgb.shape[0]), GRID)
            if len(poly) < NMIN:
                out.append(PolygonResult("empty", reason="degenerate",
                                         elapsed_s=elapsed))
                continue
            if self.valid_polygons and make_polygon_valid is not None:
                try:
                    poly = make_polygon_valid(poly)
                except Exception:                  # noqa: BLE001 - 修复失败就用原多边形
                    pass
            out.append(PolygonResult(
                "ok",
                polygon_crop_px=[[float(x), float(y)] for x, y in poly],
                elapsed_s=elapsed,
                extra={"raw_text_len": len(text)}))
        return out

    def close(self) -> None:
        self._model = None
        self._tok = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:                          # noqa: BLE001
            pass
