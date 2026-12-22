"""Line-delimited JSON transport to the PetCut worker process (protocol 1).

Owns the subprocess lifecycle, stdout line parsing, stderr capture and request
correlation. One write request in flight at a time; reads fire per-request
callbacks. The GUI layer never touches the raw streams.
"""
from __future__ import annotations

import json
import logging
import queue
import subprocess
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Signal

log = logging.getLogger(__name__)


class Backend(QObject):
    """One worker process. Replace via `start()` after quit, crash or error."""

    ready = Signal(dict)          # {"backend","device","can_*","edit_ops","output_dir"}
    errorEvent = Signal(str)      # startup failure: {"ok":false,"event":"error"}
    exited = Signal(int)          # process exit code
    response = Signal(int, dict)  # request id, full payload (ok true/false)
    badLine = Signal(str)         # unparsable stdout line (kept for diagnostics)

    def __init__(self, python: str | None = None, parent=None):
        super().__init__(parent)
        self.python = python or sys.executable
        self.proc: subprocess.Popen | None = None
        self._pending: dict[int, callable] = {}
        self._next_id = 1
        self.info: dict | None = None
        self._lines: queue.Queue = queue.Queue()
        self._eof = False
        self._exit_emitted = False

    # -- lifecycle ---------------------------------------------------------

    def start(self, script: Path, *args: str, out_dir: Path | None = None) -> bool:
        """Launch `python script [--out DIR] args...` and wait for ready."""
        if self.proc:
            raise RuntimeError("Backend already running; quit() first")
        script = script.resolve()
        cmd = [self.python, "-X", "utf8", "-u", str(script)]
        if out_dir is not None:
            cmd += ["--out", str(out_dir)]
        cmd += [str(a) for a in args]
        self.info = None
        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(script.parent),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,  # line buffered
            )
        except OSError as exc:
            self.errorEvent.emit(f"无法启动后端进程：{exc}")
            return False
        self._read_stderr()
        self._read_stdout()
        # Cold CUDA and model initialization can take over 30 seconds.
        line = self._wait_line(timeout=120.0)
        if line is None:
            self.stop()
            detail = "后端进程提前退出（启动超时或崩溃），详见日志"
            self.errorEvent.emit(detail)
            return False
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            self.stop()
            self.errorEvent.emit("后端首行输出不是 JSON")
            return False
        if not msg.get("ok"):
            self.stop()
            self.errorEvent.emit(str(msg.get("error", "后端初始化失败")))
            return False
        if msg.get("event") != "ready":
            self.stop()
            self.errorEvent.emit(f"意外的首条消息：{msg.get('event')}")
            return False
        self.info = msg
        self.ready.emit(msg)
        return True

    def quit(self, timeout: float = 5.0):
        """Politely terminate; safe to call when already dead."""
        if not self.proc:
            return
        proc, self.proc = self.proc, None
        try:
            self.request("quit")
        except (RuntimeError, OSError):
            pass
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        for rid, cb in self._pending.items():
            try:
                cb(None)
            except Exception:
                log.exception("pending callback failed during quit")
        self._pending.clear()
        try:
            proc.stdin.close()
        except Exception:
            pass
        for stream in (proc.stdout, proc.stderr):
            try:
                stream.close()
            except Exception:
                pass

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        """Hard stop without quit handshake (startup failure paths)."""
        if not self.proc:
            return
        proc, self.proc = self.proc, None
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                stream.close()
            except Exception:
                pass

    # -- requests ----------------------------------------------------------

    def request(self, op: str, on_done=None, **fields) -> int:
        """Send one request; `on_done(payload|None)` fires when it returns.

        `payload` is the full response dict including `ok`, or None if the
        process died before answering.
        """
        if not self.is_running():
            raise RuntimeError("Backend not running")
        rid = self._next_id
        self._next_id += 1
        if on_done is not None:
            self._pending[rid] = on_done
        q = {"id": rid, "op": op}
        q.update(fields)
        try:
            self.proc.stdin.write(json.dumps(q, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as exc:
            self._pending.pop(rid, None)
            raise RuntimeError(f"发送请求失败：{exc}") from exc
        return rid

    def _read_stdout(self):
        """Background thread: worker stdout lines → queue; EOF marker at exit."""
        def pump():
            try:
                for line in self.proc.stdout:
                    self._lines.put(line)
            except Exception:
                pass
            finally:
                self._lines.put(None)

        threading.Thread(target=pump, daemon=True, name="worker-stdout").start()

    def _wait_line(self, timeout: float) -> str | None:
        try:
            return self._lines.get(timeout=timeout)
        except queue.Empty:
            return None

    def poll(self):
        """Drain queued stdout lines without blocking; called from a timer."""
        delivered = 0
        while delivered < 256:  # cap per tick to keep the UI responsive
            try:
                line = self._lines.get_nowait()
            except queue.Empty:
                break
            if line is None:  # EOF marker
                self._eof = True
                break
            delivered += 1
            self._handle_line(line)
        if self._eof and not self._exit_emitted:
            self._exit_emitted = True
            code = self.proc.poll() if self.proc else None
            self._flush_dead(code)
            self.exited.emit(code if code is not None else -1)

    # -- internals ---------------------------------------------------------

    def _handle_line(self, line: str):
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            log.warning("bad stdout line: %r", line[:200])
            self.badLine.emit(line)
            return
        rid = msg.get("id")
        cb = self._pending.pop(rid, None) if isinstance(rid, int) else None
        if cb is not None:
            try:
                cb(msg)
            except Exception:
                log.exception("response callback failed")
        else:
            self.response.emit(rid if isinstance(rid, int) else -1, msg)

    def _flush_dead(self, code):
        """Respond None to everything still pending, then drain stdout."""
        pending, self._pending = self._pending, {}
        for rid, cb in pending.items():
            try:
                cb(None)
            except Exception:
                log.exception("pending callback failed on exit")
        if self.proc:
            try:
                for line in self.proc.stdout:
                    self._handle_line(line)
            except Exception:
                pass

    def _read_stderr(self):
        """Stderr goes to a log file via a background thread; see _start_stderr."""
        import threading

        def pump():
            try:
                for line in self.proc.stderr:
                    log.debug("worker: %s", line.rstrip())
            except Exception:
                pass

        threading.Thread(target=pump, daemon=True, name="worker-stderr").start()

    def _stderr_tail(self) -> str:
        try:
            import io

            self.proc.stderr.flush()
            # Can't seek a pipe; the pump thread logs it instead.
            return ""
        except Exception:
            return ""
