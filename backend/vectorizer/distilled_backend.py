"""Distilled-student contour backend (drop-in ``VectorizerBackend``).

Why this exists
---------------
The original ``VecrotBackend`` runs the 596M Qwen3-0.6B teacher autoregressively:
142.7 ms/box even with CUDA Graphs. The distilled student needs the RADIO vision
tower (320M, unchanged) plus a 4.64M non-autoregressive head, and decodes in
0.015 ms/box — roughly four orders of magnitude faster, with no LLM and no
projector loaded at all.

Accuracy, measured on the full GZDA test split (1,695 images / 21,700
instances, COCO segm, maxDets=300):

| Model | Params | mAP | AP75 | decode |
|---|---:|---:|---:|---:|
| Teacher (Qwen3-0.6B) | 596M | 0.6748 | 0.8051 | 142.7 ms/box |
| This student (strong280k) | 4.64M | 0.6612 | 0.7866 | 0.015 ms/box |

So the student trades 0.0136 mAP for ~9500x faster decoding. On the 60-image
subset it scores 0.7229 vs the teacher's 0.6995, but that subset is dense-tile
only and overstates the student; the full-split numbers are authoritative.

What the plugin needs to provide
--------------------------------
``radio_dir`` — a directory holding the RADIO vision tower. The student never
touches the language model, so a vision-only export is enough (and is what
``deployment/export_radio_tower.py`` produces). ``student_ckpt`` — the
``strong*.pt`` checkpoint. ``student_module`` — path to
``distill_student_strong.py`` (kept outside the plugin to avoid vendoring the
training code); the ``vectorllm`` package must be importable for the RADIO
builder and the polygon repair helper.
"""
from __future__ import annotations

import os
import sys
from typing import Sequence

import numpy as np

from .backends import PolygonResult, VectorizeNotAvailable, _OOM

#: Must match the training-time grid and the student's coordinate convention.
GRID = 128
NMIN = 3


def _load_student_module(module_path: str):
    """Import ``distill_student_strong`` by path, or from ``sys.path``.

    The module is shipped inside ``models/student/`` so the model folder is
    self-contained; the ``sys.path`` fallback keeps the backend usable when the
    plugin's own ``vecrot/lib`` already provides it.
    """
    import importlib.util

    if not module_path:
        import distill_student_strong as mod  # noqa: F401
        return mod
    if not os.path.isfile(module_path):
        raise VectorizeNotAvailable(
            "VECTOR_STUDENT_MODULE_MISSING",
            f"student 模块不存在：{module_path!r}；请把 distill_student_strong.py "
            "的路径写进 model.json 的 vector.student_module")
    spec = importlib.util.spec_from_file_location("distill_student_strong", module_path)
    if spec is None or spec.loader is None:
        raise VectorizeNotAvailable(
            "VECTOR_STUDENT_MODULE_BAD", f"无法加载 student 模块：{module_path!r}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("distill_student_strong", mod)
    spec.loader.exec_module(mod)
    return mod


class DistilledStudentBackend:
    """RADIO vision tower + 4.64M non-autoregressive polygon head.

    Reuses the teacher's crop/geometry conventions so results stay comparable:
    crops come in already cropped by the worker (``crop_rgb``), and polygons are
    returned in crop-pixel coordinates, exactly like ``VecrotBackend``.
    """

    name = "distilled"

    def __init__(self, options: dict):
        self.radio_dir = options.get("radio_dir") or ""
        self.student_ckpt = options.get("student_ckpt") or ""
        #: Directory holding ``distill_student_strong.py`` (shipped inside
        #: ``models/student/``). Optional: when empty, the module is imported
        #: from ``sys.path`` as ``distill_student_strong``.
        self.student_module = options.get("student_module") or ""
        self.device = options.get("device") or "cuda:0"
        self.batch = max(int(options.get("vector_batch", 32)), 1)
        self.max_retries = int(options.get("max_retries", 2))
        #: Emit guaranteed-valid simple polygons. On by default: the student is
        #: non-autoregressive and can place the last vertex within ~0.15px of the
        #: first, which Shapely reports as a self-intersection. Downstream GIS /
        #: topology work needs valid geometry.
        self.valid_polygons = bool(options.get("valid_polygons", True))
        self._tower = None
        self._stu = None
        self._cfg = None
        self._mod = None
        self._ip = None

    # ------------------------------------------------------------------ setup
    def _check_prereqs(self) -> None:
        if not self.radio_dir or not os.path.isdir(self.radio_dir):
            raise VectorizeNotAvailable(
                "VECTOR_RADIO_MISSING",
                f"RADIO 目录不存在：{self.radio_dir!r}")
        if not self.student_ckpt or not os.path.isfile(self.student_ckpt):
            raise VectorizeNotAvailable(
                "VECTOR_STUDENT_CKPT_MISSING",
                f"student 权重不存在：{self.student_ckpt!r}")
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise VectorizeNotAvailable(
                "VECTOR_ENV_INCOMPLETE",
                f"当前解释器缺 {exc.name}；请用 vecrot-vllm 环境的 python.exe") from exc
        # The repair helper lives in the vectorllm package.
        try:
            from vectorllm.poly_repair import make_polygon_valid  # noqa: F401
        except ImportError as exc:
            raise VectorizeNotAvailable(
                "VECTOR_ENV_INCOMPLETE",
                "无法 import vectorllm.poly_repair；蒸馏后端需要 vectorllm 包可导入"
            ) from exc

    def prepare(self) -> dict:
        self._check_prereqs()
        import torch

        self._mod = _load_student_module(self.student_module)
        dev = self.device
        ck = torch.load(self.student_ckpt, map_location=dev, weights_only=False)
        cfg = dict(ck["cfg"])
        self._cfg = cfg
        stu = self._mod.StrongStudent(d_in=1024, **cfg).to(dev)
        stu.load_state_dict(ck["sd"])
        stu.eval()
        self._stu = stu

        # Vision tower only — no language model, no projector. This is where the
        # speed comes from, and why a vision-only export is sufficient.
        tower = self._build_vision_tower(dev)
        self._tower = tower

        from vectorllm.image_processor import VectorLLMImageProcessor
        self._ip = VectorLLMImageProcessor(
            do_resize=True, do_rescale=True, do_normalize=False,
            do_convert_rgb=True, pre_resize_size=432, resized_size=128,
            patch_size=16)

        n_stu = sum(p.numel() for p in stu.parameters())
        n_tower = sum(p.numel() for p in tower.parameters())
        return {
            "backend": self.name,
            "radio_dir": self.radio_dir,
            "student_ckpt": self.student_ckpt,
            "device": dev,
            "batch": self.batch,
            "student_params": n_stu,
            "vision_tower_params": n_tower,
            "maxv": cfg.get("maxv"),
            "refine_steps": cfg.get("refine_steps"),
            "valid_polygons": self.valid_polygons,
            "val_L1": ck.get("val_L1"),
            "nv_acc": ck.get("nv_acc"),
            "verified_on_this_machine": False,
        }

    def _build_vision_tower(self, dev: str):
        """Load the RADIO tower, preferring a vision-only export when present.

        ``<radio_dir>/vision_tower.safetensors`` (produced by
        ``deployment/export_vision_tower.py``) holds only the 320M vision tower:
        640MB instead of the full 1.8GB checkpoint, because the student never
        touches the 596M language model or the projector. When it is absent we
        fall back to loading the full model and keeping ``vision_model``.
        """
        import torch

        export = os.path.join(self.radio_dir, "vision_tower.safetensors")
        if os.path.isfile(export):
            from safetensors.torch import load_file

            from vectorllm.modeling import HFRADIOModel, HFRADIOConfig
            import json

            with open(os.path.join(self.radio_dir, "vision_config.json"),
                      encoding="utf-8") as f:
                vcfg = json.load(f)
            tower = HFRADIOModel(HFRADIOConfig(**vcfg))
            sd = load_file(export)
            # The export keeps the checkpoint's ``vision_model.`` prefix, but
            # HFRADIOModel is the submodule itself and expects bare keys.
            prefix = "vision_model."
            if any(k.startswith(prefix) for k in sd):
                sd = {(k[len(prefix):] if k.startswith(prefix) else k): v
                      for k, v in sd.items()}
            missing, unexpected = tower.load_state_dict(sd, strict=False)
            if missing or unexpected:
                raise VectorizeNotAvailable(
                    "VECTOR_RADIO_EXPORT_MISMATCH",
                    f"视觉塔导出与结构不匹配：missing={len(missing)} "
                    f"unexpected={len(unexpected)}；请重新导出")
            tower = tower.to(dev).to(torch.bfloat16).eval()
            for p in tower.parameters():
                p.requires_grad_(False)
            return tower

        try:
            from vectorllm.hub import build_model
        except ImportError as exc:
            raise VectorizeNotAvailable(
                "VECTOR_RADIO_LOADER_MISSING",
                "既没有 vision_tower.safetensors，也无法 import "
                "vectorllm.hub.build_model") from exc
        model = build_model(self.radio_dir, torch.bfloat16, dev)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model.vision_model

    # --------------------------------------------------------------- inference
    def predict(self, tasks: Sequence[dict]) -> list[PolygonResult]:
        if self._stu is None or self._tower is None:
            raise VectorizeNotAvailable("VECTOR_NOT_PREPARED", "prepare() 未成功调用")
        out: list[PolygonResult] = []
        for s in range(0, len(tasks), self.batch):
            out.extend(self._predict_chunk(tasks[s:s + self.batch]))
        return out

    def _predict_chunk(self, chunk: Sequence[dict]) -> list[PolygonResult]:
        import time

        import torch
        from PIL import Image

        crops = [Image.fromarray(np.asarray(t["crop_rgb"], dtype=np.uint8)) for t in chunk]
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                pv = torch.stack([
                    self._ip(c, return_tensors="pt")["pixel_values"][0] for c in crops
                ]).to(self.device)
                feats = []
                for s in range(0, len(pv), self.batch):
                    _, f = self._tower(pv[s:s + self.batch].to(self._tower.dtype))
                    feats.append(f)
                f = torch.cat(feats, 0).float()
                nvl, stages = self._stu(f)
                xy = self._stu.decode_xy(stages).cpu().numpy()
                nvs = (nvl.argmax(-1) + NMIN).cpu().numpy()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise _OOM(str(exc)) from exc
            return [PolygonResult("error", reason=f"RuntimeError:{str(exc)[:200]}")
                    for _ in chunk]
        elapsed = (time.perf_counter() - t0) / max(len(chunk), 1)

        from vectorllm.geometry import grid_to_pixel
        from vectorllm.poly_repair import make_polygon_valid

        maxv = int(self._cfg.get("maxv", 16))
        results: list[PolygonResult] = []
        for j, task in enumerate(chunk):
            n = int(min(nvs[j], maxv))
            if n < 3:
                results.append(PolygonResult("empty", reason="nv<3", elapsed_s=elapsed))
                continue
            pts = [(float(xy[j, k, 0]), float(xy[j, k, 1])) for k in range(n)]
            poly = grid_to_pixel(pts, crops[j].size, GRID)
            if len(poly) < 3:
                results.append(PolygonResult("empty", reason="degenerate",
                                             elapsed_s=elapsed))
                continue
            if self.valid_polygons:
                poly = make_polygon_valid(poly)
            results.append(PolygonResult(
                "ok",
                polygon_crop_px=[[float(x), float(y)] for x, y in poly],
                elapsed_s=elapsed))
        return results

    def close(self) -> None:
        self._stu = None
        self._tower = None
