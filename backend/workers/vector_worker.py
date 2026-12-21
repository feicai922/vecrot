#!/usr/bin/env python
"""轮廓生成 worker：独立进程、独立环境（vecrot-vllm）。

两种运行方式：

1) 单次模式（旧，保持不变）::

    python -m backend.workers.vector_worker --request req.json --out out.jsonl

2) 常驻模式（``--serve``）：模型只加载一次，逐批收活，边算边回::

    {"cmd": "load", "profile": "...", "options": {...}}
    {"cmd": "vectorize", "req_id": 1, "tasks": [...], "vector_batch": 4}
    {"cmd": "cancel"} / {"cmd": "unload"} / {"cmd": "quit"}

任务字段与单次模式相同：``{det_id, crop_image, crop_meta}``；
结果一条任务一行（``kind=result``，含 ``det_id/status/polygon_crop_px/...``）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from backend.contracts.events import EventEmitter, worker_log      # noqa: E402


def _read_image(path: str):
    import numpy as np
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def _load_crop(t: dict):
    import numpy as np

    path = t.get("crop_image", "")
    arr = np.load(path) if path.lower().endswith(".npy") else _read_image(path)
    return {"det_id": t["det_id"], "crop_rgb": arr,
            "crop_meta": t.get("crop_meta") or {}}


def _result_dict(r) -> dict:
    return {
        "status": r.status,
        "polygon_crop_px": r.polygon_crop_px,
        "abstain_z": r.abstain_z,
        "reason": r.reason,
        "elapsed_s": r.elapsed_s,
        "extra": r.extra,
    }


def _build_backend(profile: str, options: dict):
    from backend.vectorizer.backends import build_vectorizer

    backend = build_vectorizer(profile, options or {})
    info = backend.prepare() or {}
    return backend, info


def run_once(req_path: str, out_path: str) -> int:
    with open(req_path, encoding="utf-8") as f:
        req = json.load(f)
    job_id = req.get("job_id", "unknown")
    emitter = EventEmitter(job_id)
    emitter.emit("ready", message="vector worker started", extra={
        "python": sys.executable, "pid": os.getpid()})

    try:
        backend, info = _build_backend(req.get("profile", "null"),
                                       req.get("options") or {})
        emitter.emit("ready", message="vector backend ready", extra={"backend": info})
    except Exception as exc:                       # noqa: BLE001
        worker_log(traceback.format_exc())
        emitter.emit("failed", message=f"{type(exc).__name__}: {exc}",
                     code=getattr(exc, "code", "VECTOR_INIT_FAILED"))
        return 1

    tasks_in = req.get("tasks") or []
    total = len(tasks_in)
    done = failed = 0
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # 按批喂给后端，逐条落盘：中途被杀也能保留已完成部分
    batch = max(int((req.get("options") or {}).get("vector_batch", 4)), 1)
    try:
        with open(out_path, "w", encoding="utf-8") as out:
            for s in range(0, total, batch):
                chunk = tasks_in[s:s + batch]
                loaded = []
                for t in chunk:
                    try:
                        loaded.append(_load_crop(t))
                    except Exception as exc:    # noqa: BLE001 - 单个坏 crop 不拖垮作业
                        failed += 1
                        done += 1
                        out.write(json.dumps({
                            "det_id": t.get("det_id"), "status": "error",
                            "reason": f"crop_load_failed:{type(exc).__name__}: {exc}"},
                            ensure_ascii=False) + "\n")
                        worker_log(f"crop load failed for {t.get('det_id')}: {exc}")
                if not loaded:
                    continue
                results = backend.predict(loaded)
                if len(results) != len(loaded):
                    raise RuntimeError(
                        f"后端返回 {len(results)} 条结果但有 {len(loaded)} 个输入")
                for task, r in zip(loaded, results):
                    done += 1
                    rec = {"det_id": task["det_id"]}
                    rec.update(_result_dict(r))
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                emitter.emit("progress", stage="VECTORIZING", done=done, total=total,
                             message=f"polygons {done}/{total}", extra={"failed": failed})
    finally:
        try:
            backend.close()
        except Exception:                      # noqa: BLE001
            pass

    emitter.emit("stage_finished", stage="VECTORIZING", done=done, total=total,
                 message=f"done={done} failed={failed}")
    return 0 if failed < max(total, 1) else 1


def run_serve() -> int:
    from backend.workers import serve as srv

    emitter = EventEmitter("serve")
    state = {"backend": None}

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
                emitter.emit("ready", message="vector backend ready",
                             extra={"backend": {"error": f"{type(exc).__name__}: {exc}",
                                                "code": getattr(exc, "code", "VECTOR_INIT_FAILED")}})
                return True
            state["backend"] = backend
            emitter.emit("ready", message="vector backend ready", extra={"backend": info})
            return True

        if name == "vectorize":
            req_id = cmd.get("req_id")
            backend = state["backend"]
            tasks = cmd.get("tasks") or []
            if backend is None:
                srv.control(req_id, "error", message="vector backend not loaded")
                return True
            batch = max(int(cmd.get("vector_batch")
                            or (cmd.get("options") or {}).get("vector_batch", 4)), 1)
            done = failed = 0
            for s in range(0, len(tasks), batch):
                if srv.is_cancelled():
                    srv.control(req_id, "cancelled", done=done, failed=failed)
                    return True
                chunk = tasks[s:s + batch]
                loaded = []
                for t in chunk:
                    try:
                        loaded.append(_load_crop(t))
                    except Exception as exc:    # noqa: BLE001
                        failed += 1
                        done += 1
                        srv.result(req_id, det_id=t.get("det_id"), status="error",
                                   polygon_crop_px=None, abstain_z=None,
                                   reason=f"crop_load_failed:{type(exc).__name__}: {exc}",
                                   elapsed_s=None, extra={})
                if not loaded:
                    continue
                results = backend.predict(loaded)
                if len(results) != len(loaded):
                    raise RuntimeError(
                        f"后端返回 {len(results)} 条结果但有 {len(loaded)} 个输入")
                for task, r in zip(loaded, results):
                    done += 1
                    rec = {"det_id": task["det_id"]}
                    rec.update(_result_dict(r))
                    srv.result(req_id, **rec)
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
