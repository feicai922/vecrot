"""常驻服务（``backend.cli serve``）：先手动加载模型，之后每个作业直接复用。

协议：stdin 一行一条 JSON 命令，stdout 一行一条 JSON 事件（与 ``run`` 同一套事件格式）。

命令::

    {"cmd": "load", "inference": {…job.json 的 inference 片段…}}
    {"cmd": "run", "job": "/abs/job.json"}
    {"cmd": "cancel"}
    {"cmd": "quit"}

行为：
* ``load`` 启动（或重启）detector/vector 两个常驻 worker 并等待权重加载完成，
  期间/完成后发 ``preload`` 事件（state=loading/ready/failed）；
* ``run`` 用已加载的 worker 跑协调器（``Coordinator(worker_session=…)``），
  作业事件直接写到 stdout；完成后 worker 仍常驻，等下一个 ``run``；
* ``cancel`` 请求取消当前作业（写协调器取消标志，worker 在窗口边界停）；
* ``quit`` 关闭 worker 并退出。
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import traceback

from ..contracts.events import EventEmitter, worker_log
from ..contracts.jobspec import JobSpecError, parse_inference, parse_job_spec
from .session import SessionError, WorkerSession


class Service:
    def __init__(self, manifest: dict, work_root: str):
        self.manifest = manifest
        self.work_root = work_root
        self.emitter = EventEmitter("service")
        self.session = WorkerSession(manifest, work_root, emitter=self.emitter)
        self._queue: "queue.Queue[dict]" = queue.Queue()
        self._current = None
        self._current_lock = threading.Lock()

    # ---------------------------------------------------------------- io
    def _read_stdin(self) -> None:
        from ..workers.serve import _read_pipe_chunk

        buf = bytearray()
        try:
            fd = sys.stdin.fileno()
            while True:
                chunk = _read_pipe_chunk(fd, 4096)
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        break
                    raw = bytes(buf[:nl])
                    del buf[:nl + 1]
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    name = obj.get("cmd")
                    if name == "cancel":
                        with self._current_lock:
                            coord = self._current
                        if coord is not None:
                            coord.request_cancel()
                        continue
                    if name == "quit":
                        with self._current_lock:
                            coord = self._current
                        if coord is not None:
                            coord.request_cancel()
                        self._queue.put({"cmd": "quit"})
                        continue
                    self._queue.put(obj)
        except (OSError, ValueError):
            pass
        finally:
            self._queue.put({"cmd": "quit"})

    # ---------------------------------------------------------------- main loop
    def run(self) -> int:
        threading.Thread(target=self._read_stdin, daemon=True).start()
        try:
            while True:
                cmd = self._queue.get()
                name = cmd.get("cmd")
                if name == "quit":
                    break
                if name == "load":
                    self._handle_load(cmd)
                elif name == "run":
                    self._handle_run(cmd)
                else:
                    worker_log(f"service: unknown cmd {name!r}")
        finally:
            self.session.close()
        return 0

    # ---------------------------------------------------------------- handlers
    def _handle_load(self, cmd: dict) -> None:
        raw_inf = cmd.get("inference")
        if not isinstance(raw_inf, dict):
            self.emitter.emit("preload", stage="PRELOAD", state="failed",
                              code="JOB_SPEC_INVALID",
                              message="JOB_SPEC_INVALID: load 命令缺少有效的 inference 对象",
                              extra={})
            return
        try:
            inf = parse_inference(raw_inf)
            self.session.prepare(inf)
        except SessionError as exc:
            self.emitter.emit("preload", stage="PRELOAD", state="failed",
                              code=exc.code,
                              message=f"{exc.code}: {exc.message}",
                              extra={})
        except JobSpecError as exc:
            self.emitter.emit("preload", stage="PRELOAD", state="failed",
                              code=exc.code, message=f"{exc.code}: {exc.message}",
                              extra={})
        except Exception as exc:                   # noqa: BLE001
            worker_log(traceback.format_exc())
            self.emitter.emit("preload", stage="PRELOAD", state="failed",
                              code="PRELOAD_FAILED",
                              message=f"{type(exc).__name__}: {exc}", extra={})

    def _handle_run(self, cmd: dict) -> None:
        from .runner import Coordinator

        job_path = cmd.get("job")
        try:
            with open(job_path, encoding="utf-8") as f:
                raw = json.load(f)
            spec = parse_job_spec(raw)
        except (OSError, ValueError, JobSpecError) as exc:
            code = getattr(exc, "code", "JOB_SPEC_INVALID")
            self.emitter.emit("failed", stage="VALIDATING", code=code,
                              message=f"{code}: {exc}", extra={"exit_code": 1})
            return

        if not self.session.matches(spec.inference):
            self.emitter.emit("failed", stage="PRELOAD", code="PRELOAD_MISMATCH",
                              message="已加载的模型与本次作业的模型配置不一致；"
                                      "请重新点「加载环境/模型」后再开始提取",
                              extra={"exit_code": 1})
            return

        coord = Coordinator(spec, self.manifest, self.work_root,
                            emitter=self.emitter, worker_session=self.session)
        with self._current_lock:
            self._current = coord
        self.emitter.job_id = spec.job_id
        try:
            coord.run()
        except Exception as exc:                   # noqa: BLE001
            worker_log(traceback.format_exc())
            self.emitter.emit("failed", stage=None, code="INTERNAL_ERROR",
                              message=f"{type(exc).__name__}: {exc}",
                              extra={"exit_code": 1})
        finally:
            with self._current_lock:
                self._current = None
            self.emitter.job_id = "service"
        self.emitter.emit("ready", stage="IDLE", message="模型已就绪，可继续提取",
                          extra={"preloaded": True})
