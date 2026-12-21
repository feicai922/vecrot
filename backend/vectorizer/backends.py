"""轮廓后端接口与内置实现（本分支仅保留 LeJEPA + null 测试后端）。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol, Sequence


class VectorizeNotAvailable(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass
class PolygonResult:
    """单个 det 的生成结果。

    status: ``ok`` | ``abstained`` | ``empty`` | ``error`` | ``skipped``
    """

    status: str
    polygon_crop_px: list[list[float]] | None = None
    polygon_source_px: list[list[float]] | None = None
    abstain_z: float | None = None
    reason: str = ""
    elapsed_s: float = 0.0
    extra: dict = field(default_factory=dict)


class VectorizerBackend(Protocol):
    name: str

    def prepare(self) -> dict:
        ...

    def predict(self, tasks: Sequence[dict]) -> list[PolygonResult]:
        """tasks 每项: {det_id, crop_rgb(H,W,3 uint8), crop_meta{...}}。"""
        ...

    def close(self) -> None:
        ...


class _OOM(RuntimeError):
    """内部信号：触发减批重试。"""


def _ensure_vecrot_lib_path() -> None:
    """确保 ``<repo>/vecrot/lib`` 在 sys.path 上，供 ``vectorllm_v2`` 导入。"""
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    lib = os.path.join(os.path.dirname(os.path.dirname(here)), "vecrot", "lib")
    if os.path.isdir(lib) and lib not in sys.path:
        sys.path.insert(0, lib)


def build_vectorizer(profile: str, options: dict | None = None) -> VectorizerBackend:
    options = options or {}
    profile = (profile or "").strip()
    _ensure_vecrot_lib_path()
    if profile in ("lejepa", "lejepa_v2"):
        from .lejepa_backend import LeJepaBackend

        return LeJepaBackend(options)
    if profile in ("null", "none"):
        return NullVectorizer()
    raise VectorizeNotAvailable("VECTOR_PROFILE_UNKNOWN",
                               f"未知 vector_profile：{profile!r}"
                               "（本分支仅保留 lejepa / lejepa_v2 / null）")


class NullVectorizer:
    """返回确定性矩形（围绕目标框外扩 40%），仅用于无 GPU 时验证坐标链与导出。"""

    name = "null"

    def prepare(self) -> dict:
        return {"backend": "null",
                "note": "polygons are synthetic rectangles; NOT model output"}

    def predict(self, tasks: Sequence[dict]) -> list[PolygonResult]:
        out = []
        for t in tasks:
            meta = t.get("crop_meta") or {}
            box = meta.get("obj_box_in_crop")
            if box is None:
                out.append(PolygonResult("skipped", reason="no_obj_box"))
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = (x2 - x1) * 0.7, (y2 - y1) * 0.7
            poly = [[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                    [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]]
            out.append(PolygonResult("ok", polygon_crop_px=poly, extra={"synthetic": True}))
        return out

    def close(self) -> None:
        pass
