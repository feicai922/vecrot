"""常驻 worker 模式（``--serve``）的公共收发。

命令行模式下 worker 一次请求一个进程、加载一次模型就退出；常驻模式下
stdin 一行一条 JSON 命令、stdout 一行一条 JSON 结果/事件，模型只加载一次。
取消：主线程处理命令期间无法读 stdin，所以这里开一个 reader 线程，
收到 ``{"cmd": "cancel"}`` 就置 cancel Event，处理循环在窗口/批次边界退出。
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading

_SCHEMA = "1.0"
_write_lock = threading.Lock()
_cmd_queue: "queue.Queue[dict]" = queue.Queue()
_cancel = threading.Event()


def write_json(obj: dict) -> None:
    """向 stdout 写一行 JSON（协议流；日志走 stderr）。"""
    line = json.dumps(obj, ensure_ascii=False)
    with _write_lock:
        try:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
        except (OSError, ValueError):
            pass


def result(req_id, **fields) -> None:
    payload = {"schema_version": _SCHEMA, "kind": "result", "req_id": req_id}
    payload.update(fields)
    write_json(payload)


def control(req_id, status: str, **fields) -> None:
    payload = {"schema_version": _SCHEMA, "kind": "control", "req_id": req_id,
               "status": status}
    payload.update(fields)
    write_json(payload)


def _read_pipe_chunk(fd: int, size: int = 4096) -> bytes:
    """Windows 匿名管道下阻塞 ReadFile 与 import numpy/torch 的 CRT 锁可能互卡；
    先用 PeekNamedPipe 探测有字节再读，避免空等时占着阻塞读。
    """
    if os.name == "nt":
        import ctypes
        import msvcrt
        import time

        handle = msvcrt.get_osfhandle(fd)
        avail = ctypes.c_ulong(0)
        peek = ctypes.windll.kernel32.PeekNamedPipe
        while True:
            ok = peek(ctypes.c_void_p(handle), None, 0, None,
                      ctypes.byref(avail), None)
            if not ok:
                # 管道关闭或非管道句柄（109 = ERROR_BROKEN_PIPE）
                err = ctypes.get_last_error()
                if avail.value > 0:
                    return os.read(fd, min(size, int(avail.value)))
                return b""
            if avail.value > 0:
                return os.read(fd, min(size, int(avail.value)))
            time.sleep(0.01)
    return os.read(fd, size)


def _reader() -> None:
    """逐块读 stdin（Windows 用 PeekNamedPipe 避开阻塞 ReadFile 与解释器退出的锁冲突）。"""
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
                    cmd = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(cmd, dict):
                    continue
                if cmd.get("cmd") == "cancel":
                    _cancel.set()
                    continue
                _cmd_queue.put(cmd)
    except (OSError, ValueError):
        pass
    finally:
        _cmd_queue.put({"cmd": "__eof__"})


def serve(handle_command) -> int:
    """跑常驻命令循环。

    ``handle_command(cmd) -> bool``：返回 False 结束进程。
    处理命令期间 ``is_cancelled()`` 可查询取消信号。
    """
    threading.Thread(target=_reader, daemon=True).start()
    while True:
        cmd = _cmd_queue.get()
        if cmd.get("cmd") == "__eof__":
            return 0
        _cancel.clear()
        try:
            keep = handle_command(cmd)
        except Exception as exc:               # noqa: BLE001 - 单条命令失败不杀 worker
            write_json({"schema_version": _SCHEMA, "kind": "control",
                        "req_id": cmd.get("req_id"), "status": "error",
                        "message": f"{type(exc).__name__}: {exc}"})
            keep = True
        if keep is False:
            return 0


def is_cancelled() -> bool:
    return _cancel.is_set()
