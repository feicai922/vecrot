"""常驻 worker 会话：把「加载环境/模型」与「跑作业」拆开。

用途：
* 插件点「加载环境/模型」→ 起两个长驻 worker（detector / vector 各自独立 conda 环境），
  发送 ``load`` 命令并等它们把模型加载完；
* 之后每个作业直接向同一个 worker 发 ``detect`` / ``vectorize`` 请求，不再重复启动进程、
  不再重复加载权重 —— 点「开始提取」后立刻开始检测，检测完一块立刻送轮廓。

协议完全走 ``WorkerProcess`` 的 stdin/stdout JSON 行：
* 命令：``{"cmd": "load"|"detect"|"vectorize"|"cancel"|"quit", "req_id": N, ...}``
* 结果：``{"kind": "result"|"control", "req_id": N, ...}``
* 事件：worker 的 ``EventEmitter`` 行（``event=ready`` …）

本模块不做任何具体模型逻辑，只负责生命周期、请求关联与取消。
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import traceback

from ..contracts.events import EventEmitter, JsonlStreamDecoder, worker_log
from .procs import WorkerProcess, build_clean_env, python_for


class SessionError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


_MODULE = {
    "detector": "backend.workers.detector_worker",
    "vector": "backend.workers.vector_worker",
}


class _WorkerClient:
    """一个常驻 worker 进程的收发客户端。"""

    def __init__(self, role: str, manifest: dict, work_root: str):
        self.role = role
        self.manifest = manifest
        self.work_root = work_root
        self.proc: WorkerProcess | None = None
        self._decoder = JsonlStreamDecoder()
        self._pending: dict[int, "queue.Queue[dict]"] = {}
        self._ready_q: "queue.Queue[dict]" = queue.Queue()
        self._req_seq = 0
        self._lock = threading.Lock()
        self._stderr = bytearray()
        self.profile = None

    # ---------------------------------------------------------------- start
    def start(self, profile: str, options: dict) -> None:
        from .runner import env_role_for

        env_role = env_role_for(self.manifest, self.role, {"profile": profile})
        try:
            python_exe = python_for(self.manifest, env_role)
        except RuntimeError as exc:
            raise SessionError(
                "WORKER_ENV_MISSING",
                f"{exc}\n恢复方法：按 docs/安装教程-自建环境.md 建好 {env_role} 环境，"
                f"再把 python 路径填进 deployment/manifest.json 的 environments.{env_role}.python"
            ) from exc
        env_cfg = (self.manifest.get("environments") or {}).get(env_role) or {}
        env = build_clean_env(
            python_exe,
            gis_env_dir=env_cfg.get("gis_env_dir"),
            extra_path=env_cfg.get("extra_path") or [],
            extra_env=env_cfg.get("env") or {},
        )
        repo_root = self.manifest.get("_repo_root") or ""
        env["PYTHONPATH"] = repo_root
        argv = [python_exe, "-u", "-m", _MODULE[self.role], "--serve"]
        self.proc = WorkerProcess(
            argv, env, cwd=repo_root or None,
            on_stdout=self._on_stdout, on_stderr=self._on_stderr,
            stdin_pipe=True)
        worker_log(f"{self.role} serve worker started pid={self.proc.pid} env={env_role}")
        self.profile = profile

    def _on_stdout(self, data: bytes) -> None:
        for obj in self._decoder.feed(data):
            kind = obj.get("kind")
            if kind in ("result", "control"):
                req_id = obj.get("req_id")
                q = self._pending.get(req_id)
                if q is not None:
                    q.put(obj)
                continue
            if obj.get("event") == "ready":
                self._ready_q.put(obj)
            elif obj.get("event") in ("failed", "warning"):
                self._ready_q.put(obj)
                worker_log(f"{self.role} worker event: {obj.get('event')} "
                           f"{obj.get('message')}")

    def _on_stderr(self, data: bytes) -> None:
        self._stderr.extend(data)

    # ---------------------------------------------------------------- calls
    def send(self, obj: dict) -> None:
        if self.proc is None:
            raise SessionError("WORKER_NOT_STARTED", f"{self.role} worker 未启动")
        try:
            self.proc.send(obj)
        except (OSError, RuntimeError) as exc:
            raise SessionError("WORKER_PIPE_BROKEN",
                               f"{self.role} worker 管道断开：{exc}") from exc

    def wait_ready(self, timeout: float = 900.0) -> dict:
        """等 worker 的 load 结果（ready 事件）。"""
        deadline = time.time() + timeout
        while True:
            if self.proc is not None and self.proc.poll() is not None:
                raise SessionError(
                    "WORKER_EXITED",
                    f"{self.role} worker 提前退出（code={self.proc.poll()}）\n"
                    + self.stderr_tail())
            remain = deadline - time.time()
            if remain <= 0:
                raise SessionError("WORKER_LOAD_TIMEOUT",
                                   f"{self.role} worker 加载模型超时（{timeout:.0f}s）")
            try:
                ev = self._ready_q.get(timeout=min(remain, 0.5))
            except queue.Empty:
                continue
            if ev.get("event") == "failed":
                raise SessionError(
                    ev.get("code") or "WORKER_LOAD_FAILED",
                    f"{self.role} worker 加载失败：{ev.get('message')}")
            backend = (ev.get("extra") or {}).get("backend") or {}
            if backend.get("error"):
                raise SessionError(backend.get("code") or "WORKER_LOAD_FAILED",
                                   f"{self.role} worker 加载失败：{backend['error']}")
            return backend

    def begin_request(self, cmd: str, **fields) -> int:
        with self._lock:
            self._req_seq += 1
            req_id = self._req_seq
            self._pending[req_id] = queue.Queue()
        payload = {"cmd": cmd, "req_id": req_id}
        payload.update(fields)
        self.send(payload)
        return req_id

    def collect(self, req_id: int, on_result=None, timeout: float | None = None):
        """读完一个 req 的所有 result，直到 control 到达。返回 control。"""
        q = self._pending[req_id]
        deadline = None if timeout is None else time.time() + timeout
        try:
            while True:
                if self.proc is not None and self.proc.poll() is not None:
                    raise SessionError(
                        "WORKER_EXITED",
                        f"{self.role} worker 在请求 {req_id} 期间退出"
                        f"（code={self.proc.poll()}）\n" + self.stderr_tail())
                wait = 0.2 if deadline is None else min(0.2, max(deadline - time.time(), 0))
                try:
                    msg = q.get(timeout=wait)
                except queue.Empty:
                    if deadline is not None and time.time() > deadline:
                        raise SessionError("WORKER_TIMEOUT",
                                           f"{self.role} worker 请求 {req_id} 超时")
                    continue
                if msg.get("kind") == "result":
                    if on_result is not None:
                        on_result(msg)
                    continue
                if msg.get("kind") == "control":
                    return msg
        finally:
            self._pending.pop(req_id, None)

    def call(self, cmd: str, on_result=None, timeout: float | None = None, **fields):
        req_id = self.begin_request(cmd, **fields)
        return self.collect(req_id, on_result=on_result, timeout=timeout)

    def cancel(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            self.proc.send({"cmd": "cancel"})
        except (OSError, RuntimeError):
            pass

    def stderr_tail(self, n: int = 2000) -> str:
        text = bytes(self._stderr).decode("utf-8", errors="replace")
        return text[-n:]

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                self.proc.send({"cmd": "quit"})
                try:
                    self.proc.wait(timeout=3.0)
                except Exception:              # noqa: BLE001
                    pass
        except (OSError, RuntimeError):
            pass
        try:
            if self.proc.poll() is None:
                self.proc.terminate_tree(grace=3.0)
        finally:
            try:
                self.proc.wait(timeout=1.0)
            except Exception:                  # noqa: BLE001
                pass
            self.proc = None


class WorkerSession:
    """长驻的 detector + vector worker 会话（可跨多个作业复用）。"""

    def __init__(self, manifest: dict, work_root: str,
                 emitter: EventEmitter | None = None):
        self.manifest = manifest
        self.work_root = work_root
        self.emitter = emitter
        self.detector = _WorkerClient("detector", manifest, work_root)
        self.vector = _WorkerClient("vector", manifest, work_root)
        self.loaded = False
        self.signature: dict = {}
        self.detector_info: dict = {}
        self.vector_info: dict = {}
        self._vec_batch = 4
        self._load_lock = threading.Lock()

    # ---------------------------------------------------------------- load
    def prepare(self, inference) -> dict:
        """按当前 job 的 inference 配置（重新）加载两个模型。"""
        from .runner import resolve_detector_options, resolve_vector_options

        with self._load_lock:
            t0 = time.time()
            work_dir = os.path.join(self.work_root, "session")
            os.makedirs(work_dir, exist_ok=True)
            det_cfg = resolve_detector_options(inference, self.manifest, work_dir)
            vec_cfg = resolve_vector_options(inference, self.manifest, work_dir)
            sig = {
                "detector": det_cfg,
                "vector": vec_cfg,
            }
            self._emit("loading", message="启动检测 worker 并加载模型…")
            self.detector.close()
            self.vector.close()
            # 每次重载都新建客户端，避免复用旧 _ready_q/_pending/_stderr 残留状态
            self.detector = _WorkerClient("detector", self.manifest, self.work_root)
            self.vector = _WorkerClient("vector", self.manifest, self.work_root)
            self.loaded = False
            self.signature = {}
            try:
                self.detector.start(det_cfg["profile"], det_cfg["options"])
                self.detector.send({"cmd": "load", "profile": det_cfg["profile"],
                                    "options": det_cfg["options"]})
                self.detector_info = self.detector.wait_ready()
                self._emit("loading",
                           message="检测模型已就绪，加载轮廓模型…")
                self.vector.start(vec_cfg["profile"], vec_cfg["options"])
                self.vector.send({"cmd": "load", "profile": vec_cfg["profile"],
                                  "options": vec_cfg["options"]})
                self.vector_info = self.vector.wait_ready()
            except Exception:
                self.detector.close()
                self.vector.close()
                raise
            self.signature = sig
            self._vec_batch = max(int(vec_cfg["options"].get("vector_batch", 4)), 1)
            self.loaded = True
            elapsed = time.time() - t0
            info = {
                "detector_profile": det_cfg["profile"],
                "vector_profile": vec_cfg["profile"],
                "detector": self.detector_info,
                "vector": self.vector_info,
                "elapsed_s": round(elapsed, 2),
            }
            self._emit("ready", message=f"模型已加载（{elapsed:.1f}s）", extra=info)
            return info

    @staticmethod
    def _model_sig(det_cfg: dict, vec_cfg: dict) -> dict:
        """只比较影响模型加载的字段（忽略运行时 batch / 重试次数 / 派生目录）。"""
        d_opts = {k: v for k, v in (det_cfg.get("options") or {}).items()
                  if k not in ("derived_dir",)}
        v_opts = {k: v for k, v in (vec_cfg.get("options") or {}).items()
                  if k not in ("vector_batch", "max_retries")}
        return {
            "detector": {"profile": det_cfg.get("profile"), "options": d_opts},
            "vector": {"profile": vec_cfg.get("profile"), "options": v_opts},
        }

    def matches(self, inference) -> bool:
        """当前已加载的模型配置是否与 job 的 inference 一致。"""
        if not self.loaded:
            return False
        from .runner import resolve_detector_options, resolve_vector_options
        work_dir = os.path.join(self.work_root, "session")
        det_cfg = resolve_detector_options(inference, self.manifest, work_dir)
        vec_cfg = resolve_vector_options(inference, self.manifest, work_dir)
        return (self._model_sig(det_cfg, vec_cfg)
                == self._model_sig(self.signature["detector"], self.signature["vector"]))

    # ---------------------------------------------------------------- requests
    def detect_window(self, window: dict) -> dict:
        """检测一个窗口，返回 ``{"window_id":.., "status":"ok", "detections":[...]}``。"""
        if not self.loaded:
            raise SessionError("SESSION_NOT_LOADED", "模型尚未加载")
        req_id = self.detector.begin_request(
            "detect", windows=[window])
        msgs = []
        ctrl = self.detector.collect(req_id, on_result=msgs.append)
        if ctrl.get("status") == "cancelled":
            raise SessionError("CANCELLED", "detect cancelled")
        if not msgs:
            return {"window_id": window["window_id"], "status": "error",
                    "error": ctrl.get("message") or "no result from detector",
                    "detections": []}
        return msgs[0]

    def vectorize(self, tasks: list[dict], vector_batch: int | None = None) -> list[dict]:
        """一批 crop 任务 → 逐条结果（顺序与输入一致）。"""
        if not self.loaded:
            raise SessionError("SESSION_NOT_LOADED", "模型尚未加载")
        if not tasks:
            return []
        batch = max(int(vector_batch or self._vec_batch), 1)
        out: list[dict] = []
        req_id = self.vector.begin_request(
            "vectorize", tasks=tasks, vector_batch=batch)
        ctrl = self.vector.collect(req_id, on_result=out.append)
        if ctrl.get("status") == "cancelled":
            raise SessionError("CANCELLED", "vectorize cancelled")
        if ctrl.get("status") == "error":
            raise SessionError("WORKER_ERROR", ctrl.get("message") or "vector worker error")
        return out

    def cancel_current(self) -> None:
        self.detector.cancel()
        self.vector.cancel()

    def close(self) -> None:
        self.detector.close()
        self.vector.close()
        self.loaded = False

    # ---------------------------------------------------------------- events
    def _emit(self, state: str, message: str = "", extra: dict | None = None) -> None:
        if self.emitter is None:
            return
        try:
            self.emitter.emit("preload", stage="PRELOAD", message=message,
                              state=state, extra=extra or {})
        except Exception:                          # noqa: BLE001
            pass
