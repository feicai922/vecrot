#!/usr/bin/env python
"""检测 worker：独立进程、独立环境（vecrot-det）。

两种运行方式：

1) 单次模式（旧，保持不变）::

    python -m backend.workers.detector_worker --request req.json --out out.jsonl

   ``req`` 是 ``{"profile": "strip_s_gzda", "options": {...},
   "windows": [{"window_id": .., "image": path, ...}]}``；结果 JSONL 每窗口一行。

2) 常驻模式（``--serve``）：stdin 一行一条 JSON 命令、stdout 一行一条结果，模型只加载一次::

    {"cmd": "load", "profile": "...", "options": {...}}
    {"cmd": "detect", "req_id": 1, "windows": [...]}        # 每窗口回一行 result
    {"cmd": "cancel"}                                        # 在窗口边界退出当前请求
    {"cmd": "unload"} / {"cmd": "quit"}

结果约定（与单次模式相同）：``detections`` 用**窗口局部像素中心**
``rbox_xywha_rad``。源像素换算与地理换算由协调器统一完成。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.contracts.events import EventEmitter, worker_log      # noqa: E402


def load_window_image(path: str):
    """读窗口影像：.npy（协调器直接给内存快照）或图片文件。"""
    import numpy as np

    if path.lower().endswith(".npy"):
        return np.load(path)
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def _detect_window(backend, w: dict) -> dict:
    """检测一个窗口，返回结果记录（成功/失败都返回，不抛）。"""
    wid = int(w["window_id"])
    try:
        rgb = load_window_image(w["image"])
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"窗口影像形状异常：{rgb.shape}")
        boxes = backend.predict_windows([{
            "window_id": wid, "rgb": rgb,
            "scale": w.get("scale", (1.0, 1.0)),
        }])[0]
        return {
            "window_id": wid,
            "status": "ok",
            "detections": [{
                "rbox_xywha_rad": [b.cx, b.cy, b.w, b.h, b.angle],
                "score": b.score,
                "category": b.class_name,
            } for b in boxes],
        }
    except Exception as exc:                    # noqa: BLE001 - 单窗口失败不拖垮整个作业
        worker_log(f"window {wid} failed: {exc}")
        return {"window_id": wid, "status": "error",
                "error": f"{type(exc).__name__}: {exc}", "detections": []}


def _build_backend(profile: str, options: dict):
    from backend.detector.backends import build_detector

    backend = build_detector(profile, options or {})
    info = backend.prepare() or {}
    return backend, info


def run_once(req_path: str, out_path: str) -> int:
    with open(req_path, encoding="utf-8") as f:
        req = json.load(f)
    job_id = req.get("job_id", "unknown")
    emitter = EventEmitter(job_id)
    emitter.emit("ready", message="detector worker started", extra={
        "python": sys.executable, "pid": os.getpid()})

    try:
        backend, info = _build_backend(req.get("profile", "null"),
                                       req.get("options") or {})
        emitter.emit("ready", message="detector backend ready", extra={"backend": info})
    except Exception as exc:                       # noqa: BLE001
        worker_log(traceback.format_exc())
        emitter.emit("failed", message=f"{type(exc).__name__}: {exc}",
                     code=getattr(exc, "code", "DETECTOR_INIT_FAILED"))
        return 1

    windows = req.get("windows") or []
    total = len(windows)
    done = failed = 0
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    try:
        with open(out_path, "w", encoding="utf-8") as out:
            for w in windows:
                payload = _detect_window(backend, w)
                if payload["status"] == "ok":
                    done += 1
                else:
                    failed += 1
                out.write(json.dumps(payload, ensure_ascii=False) + "\n")
                out.flush()
                emitter.emit("progress", stage="DETECTING", done=done + failed,
                             total=total, message=f"windows {done + failed}/{total}",
                             extra={"failed": failed})
    finally:
        try:
            backend.close()
        except Exception:                      # noqa: BLE001
            pass

    scene = dict(getattr(backend, "scene_stats", {}) or {})
    if scene.get("probs"):
        probs = scene.pop("probs")
        scene["skipped_probs_min"] = min(probs)
        scene["skipped_probs_max"] = max(probs)
    emitter.emit("stage_finished", stage="DETECTING", done=done, total=total,
                 message=f"done={done} failed={failed}"
                         + (f" scene_skipped={scene.get('skipped_windows', 0)}"
                            if scene.get("has_scene_head") else ""),
                 extra={"scene": scene})
    if failed and total and failed == total:
        return 1
    return 0


def run_serve() -> int:
    from backend.workers import serve as srv

    emitter = EventEmitter("serve")
    state = {"backend": None, "profile": None, "options": None}

    def _emit_ready(info: dict) -> None:
        emitter.emit("ready", message="detector backend ready", extra={"backend": info})

    def handle(cmd: dict):
        name = cmd.get("cmd")
        if name == "load":
            if state["backend"] is not None:
                try:
                    state["backend"].close()
                except Exception:              # noqa: BLE001
                    pass
                state["backend"] = None
            try:
                backend, info = _build_backend(cmd.get("profile", "null"),
                                               cmd.get("options") or {})
            except Exception as exc:           # noqa: BLE001
                worker_log(traceback.format_exc())
                _emit_ready({"error": f"{type(exc).__name__}: {exc}",
                             "code": getattr(exc, "code", "DETECTOR_INIT_FAILED")})
                return True
            state["backend"] = backend
            state["profile"] = cmd.get("profile")
            state["options"] = cmd.get("options")
            _emit_ready(info)
            return True

        if name == "detect":
            req_id = cmd.get("req_id")
            backend = state["backend"]
            windows = cmd.get("windows") or []
            if backend is None:
                srv.control(req_id, "error", message="detector not loaded")
                return True
            done = failed = 0
            for w in windows:
                if srv.is_cancelled():
                    srv.control(req_id, "cancelled", done=done, failed=failed)
                    return True
                payload = _detect_window(backend, w)
                if payload["status"] == "ok":
                    done += 1
                else:
                    failed += 1
                srv.result(req_id, **payload,
                           done=done + failed, total=len(windows))
            srv.control(req_id, "done", done=done, failed=failed)
            return True

        if name == "unload":
            if state["backend"] is not None:
                try:
                    state["backend"].close()
                except Exception:              # noqa: BLE001
                    pass
            state["backend"] = None
            srv.control(cmd.get("req_id"), "unloaded")
            return True

        if name == "quit":
            if state["backend"] is not None:
                try:
                    state["backend"].close()
                except Exception:              # noqa: BLE001
                    pass
            srv.control(cmd.get("req_id"), "bye")
            return False

        srv.control(cmd.get("req_id"), "error", message=f"unknown cmd {name!r}")
        return True

    return srv.serve(handle)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--request")
    ap.add_argument("--out")
    ap.add_argument("--serve", action="store_true", help="常驻模式（stdin 命令）")
    args = ap.parse_args()
    if args.serve:
        return run_serve()
    if not args.request or not args.out:
        raise SystemExit("单次模式需要 --request 与 --out；常驻模式用 --serve")
    return run_once(args.request, args.out)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(20)
