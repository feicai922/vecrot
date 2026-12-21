"""多边形质检与修复（开发文档 §9.2）。

检查顺序严格按文档：有限坐标 → 顶点数 → 闭合环 → 去连续重复点 → 非空/非零面积
→ 自交检测 → 受控 make_valid → 检查修复结果。

make_valid 可能产生 GeometryCollection：只保留面部分并记录变化，绝不因此丢整栋建筑。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from shapely.geometry import MultiPolygon, Polygon
from shapely.validation import explain_validity

#: geom_status 取值：UI 与 report 共用
STATUS_OK = "ok"
STATUS_REPAIRED = "repaired"
STATUS_DEGENERATE = "degenerate"
STATUS_SELF_INTERSECT = "self_intersect_unrepaired"
STATUS_INVALID = "invalid"


@dataclass
class PolygonCheck:
    geometry: MultiPolygon | None
    status: str
    reasons: list[str] = field(default_factory=list)
    area_before: float = 0.0
    area_after: float = 0.0
    dropped_parts: int = 0
    vertex_count: int = 0


def _finite(ring: Sequence[Sequence[float]]) -> bool:
    for p in ring:
        if len(p) < 2:
            return False
        x, y = float(p[0]), float(p[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
    return True


def _dedupe_consecutive(points: list[tuple[float, float]],
                        eps: float = 1e-12) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for p in points:
        if not out or abs(p[0] - out[-1][0]) > eps or abs(p[1] - out[-1][1]) > eps:
            out.append(p)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) <= eps and abs(out[0][1] - out[-1][1]) <= eps:
        out.pop()                     # 去掉闭合重复点，由 Polygon 自己闭合
    return out


def _failure_status(poly, area0: float) -> str:
    """修复失败后的分类。

    * 净面积为 0（共线环、"领结"被鞋带抵消到 0）→ degenerate
    * 有面积但几何无效 → self_intersect_unrepaired
    """
    if area0 <= 0.0 or not math.isfinite(area0):
        return STATUS_DEGENERATE
    return STATUS_DEGENERATE if poly.is_valid else STATUS_SELF_INTERSECT


def check_polygon(points: Sequence[Sequence[float]], min_vertices: int = 3,
                  min_area: float = 1e-6) -> PolygonCheck:
    """对模型输出的多边形做完整质检。

    points 为闭合或非闭合环（均可），坐标为源像素。

    注意 ``area_before`` 用鞋带公式计算：自交环的正负部分会相互抵消，
    因此"领结"形的 area_before 可能为 0 而实际覆盖面积不为 0。
    """
    reasons: list[str] = []
    if not _finite(points):
        return PolygonCheck(None, STATUS_INVALID, ["non_finite_coordinate"])

    pts = _dedupe_consecutive([(float(p[0]), float(p[1])) for p in points])
    if len(pts) < min_vertices:
        return PolygonCheck(None, STATUS_DEGENERATE,
                            [f"too_few_vertices:{len(pts)}"], vertex_count=len(pts))

    try:
        poly = Polygon(pts)
    except Exception as exc:                       # noqa: BLE001
        return PolygonCheck(None, STATUS_INVALID, [f"polygon_construct_failed:{exc}"])

    area0 = float(poly.area)
    if not math.isfinite(area0):
        return PolygonCheck(None, STATUS_DEGENERATE, ["non_finite_area"],
                            vertex_count=len(pts))

    if poly.is_valid and area0 > 0.0 and area0 >= min_area:
        return PolygonCheck(MultiPolygon([poly]), STATUS_OK, reasons,
                            area_before=area0, area_after=area0, vertex_count=len(pts))

    # 走到这里有两种情况，都要先尝试受控修复再决定丢弃：
    #   a) 自交（可能伴随鞋带面积为 0 的「领结」——按面积直接判死会丢掉整栋楼）
    #   b) 合法几何但面积过小
    if poly.is_valid:
        reasons.append(f"area_below_min:{area0:.3g}")
    else:
        reasons.append(explain_validity(poly))

    repaired = None
    try:
        from shapely import make_valid          # shapely ≥ 2.0
        repaired = make_valid(poly)
    except Exception:                              # noqa: BLE001 - 老版本或未预期失败
        try:
            repaired = poly.buffer(0)
        except Exception:                          # noqa: BLE001
            repaired = None

    if repaired is None or repaired.is_empty:
        return PolygonCheck(None, _failure_status(poly, area0), reasons + ["make_valid_empty"],
                            area_before=max(area0, 0.0), vertex_count=len(pts))

    polygons, dropped = _extract_polygons(repaired)
    if not polygons:
        return PolygonCheck(None, _failure_status(poly, area0), reasons + ["no_polygonal_part"],
                            area_before=max(area0, 0.0), vertex_count=len(pts))

    mp = MultiPolygon(polygons)
    area1 = float(mp.area)
    if area1 <= 0.0 or area1 < min_area:
        return PolygonCheck(None, STATUS_DEGENERATE, reasons + ["repaired_zero_area"],
                            area_before=max(area0, 0.0), area_after=max(area1, 0.0),
                            dropped_parts=dropped, vertex_count=len(pts))

    # 修复结果偏离过大 → 标记复核，但仍然保留（不默默丢弃整栋建筑）
    if area0 > 0 and (area1 / area0 > 1.5 or area1 / area0 < 0.5):
        reasons.append(f"area_changed_ratio:{area1/area0:.2f}")
    if dropped:
        reasons.append(f"dropped_non_polygonal_parts:{dropped}")

    return PolygonCheck(mp, STATUS_REPAIRED, reasons, area_before=max(area0, 0.0),
                        area_after=area1, dropped_parts=dropped, vertex_count=len(pts))


def _extract_polygons(geom) -> tuple[list[Polygon], int]:
    """从任意几何里只取面部分，其它部分计数丢弃。"""
    dropped = 0
    polys: list[Polygon] = []
    if geom.geom_type == "Polygon":
        if geom.area > 0:
            polys.append(geom)
        return polys, dropped
    if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        for g in geom.geoms:
            if g.geom_type == "Polygon":
                if g.area > 0:
                    polys.append(g)
            elif g.geom_type in ("MultiPolygon", "GeometryCollection"):
                sub, d = _extract_polygons(g)
                polys.extend(sub)
                dropped += d
            elif not g.is_empty:
                dropped += 1
        return polys, dropped
    return polys, 1 if not geom.is_empty else 0


def clip_polygon_to_aoi(geom: MultiPolygon, aoi_geom) -> MultiPolygon:
    """严格裁剪模式：按同一 AOI 策略裁两个图层（§6.5）。"""
    clipped = geom.intersection(aoi_geom)
    polys, _ = _extract_polygons(clipped)
    return MultiPolygon(polys) if polys else MultiPolygon()


def aoi_geometry(aoi_geo: dict):
    """GeoJSON → shapely 几何（用于相交判断与严格裁剪）。"""
    from shapely.geometry import shape

    return shape(aoi_geo)


# ---------------------------------------------------------------- 轮廓质量诊断
#: 轮廓与检测框的覆盖率低于它就算「覆盖不住建筑」，进 report 让人复核。
#: 不是错误阈值 —— 只是标记，不改变任何输出（用户明确要求「只加诊断，不改行为」）。
LOW_COVERAGE_WARN = 0.85
#: 轮廓面积 / 检测框面积 的上限。远超这个说明轮廓外溢（可能把邻居框进来了）。
HIGH_SPILL_WARN = 1.6


def diagnose_against_box(geom, box_corners) -> dict:
    """诊断一个轮廓相对它所属检测框的覆盖情况（**纯读，不改输出**）。

    为什么需要：轮廓模型（teacher / student）在部分瓦片上会给出凹多边形或明显
    偏小的形状 —— 视觉上是「菱形」且盖不住建筑。这套诊断把它量化成几个数，
    方便按批复核，而不是只能靠肉眼看。

    全部用**源像素平面**的同一种几何（框与轮廓都由调用方转好），不涉及 CRS。

    返回的键：

    * ``coverage``  轮廓 ∩ 框 / 框 —— 框有多少被轮廓盖住（<1 = 盖不住）
    * ``precision`` 轮廓 ∩ 框 / 轮廓 —— 轮廓有多少落在框内（低 = 轮廓外溢）
    * ``area_ratio`` 轮廓面积 / 框面积
    * ``iou``       轮廓 ∩ 框 / 轮廓 ∪ 框
    * ``box_coverage`` 同 ``coverage``（别名，便于阅读）
    * ``concave_vertices`` 轮廓上的凹角个数（>0 基本就是「菱形/不规则」的来源）
    * ``flags``     命中的告警标签
    """
    from shapely.geometry import Polygon

    out = {
        "coverage": None, "precision": None, "area_ratio": None, "iou": None,
        "box_coverage": None, "concave_vertices": 0, "flags": [],
    }
    try:
        box = Polygon([(float(x), float(y)) for x, y in box_corners])
        if box.is_empty or box.area <= 0:
            out["flags"].append("degenerate_box")
            return out
        poly = geom
        if poly is None or poly.is_empty:
            out["flags"].append("empty_polygon")
            return out
        inter_area = float(poly.intersection(box).area)
        union_area = float(poly.union(box).area)
        out["coverage"] = round(inter_area / box.area, 4)
        out["precision"] = round(inter_area / poly.area, 4) if poly.area > 0 else None
        out["area_ratio"] = round(float(poly.area) / box.area, 3)
        out["iou"] = round(inter_area / union_area, 4) if union_area > 0 else 0.0
        out["box_coverage"] = out["coverage"]
        out["concave_vertices"] = count_concave_vertices(poly)
    except Exception as exc:                       # noqa: BLE001 - 诊断绝不影响作业
        out["flags"].append(f"diagnose_failed:{type(exc).__name__}")
        return out

    if out["coverage"] is not None and out["coverage"] < LOW_COVERAGE_WARN:
        out["flags"].append("low_coverage")
    if out["area_ratio"] is not None and out["area_ratio"] > HIGH_SPILL_WARN:
        out["flags"].append("spill_outside_box")
    if out["precision"] is not None and out["precision"] < LOW_COVERAGE_WARN:
        out["flags"].append("polygon_outside_box")
    if out["concave_vertices"] > 0:
        out["flags"].append("concave")
    return out


def count_concave_vertices(geom) -> int:
    """数外环上的凹角个数（叉积符号与其凸包不一致的顶点）。"""
    try:
        rings = []
        if geom.geom_type == "Polygon":
            rings = [geom.exterior]
        elif geom.geom_type == "MultiPolygon":
            rings = [p.exterior for p in geom.geoms if not p.is_empty]
        total = 0
        for ring in rings:
            pts = list(ring.coords)[:-1]        # 去掉闭合重复点
            n = len(pts)
            if n < 4:
                continue
            # 先定朝向：鞋带公式为正 = 逆时针
            area2 = 0.0
            for i in range(n):
                x1, y1 = pts[i]
                x2, y2 = pts[(i + 1) % n]
                area2 += x1 * y2 - x2 * y1
            ccw = area2 > 0
            for i in range(n):
                ax, ay = pts[i - 1]
                bx, by = pts[i]
                cx, cy = pts[(i + 1) % n]
                cross = (bx - ax) * (cy - by) - (by - ay) * (cx - bx)
                if (cross < 0) if ccw else (cross > 0):
                    total += 1
        return total
    except Exception:                              # noqa: BLE001
        return 0
