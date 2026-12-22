"""스카이다이브 연결. 관리자 확인을 받은 LipDiveBridge.exe 하고만 이야기한다."""
from __future__ import annotations

import ctypes
import json
import os
import secrets
import subprocess
import threading
import time

from .store import ROOT

EXE = ROOT / "bridge" / "LipDiveBridge.exe"
APP = r"shell:AppsFolder\OpenAI.Codex_2p2nqsd0c76g0!Skydive"
MESSAGES = {
    "declined": "연결 승인이 취소됐습니다", "not_running": "스카이다이브가 꺼져 있습니다", "no_composer": "입력칸을 열지 못했습니다",
    "user_draft": "입력칸에 쓰던 글이 있습니다", "no_focus": "입력칸을 선택하지 못했습니다", "not_sent": "보내지 못했습니다",
    "not_written": "글을 넣지 못했습니다", "disconnected": "연결이 끊겼습니다", "timeout": "응답이 없습니다",
}


class Skydive:
    def __init__(self, exe=EXE, elevate=True):
        self.exe, self.elevate = str(exe), elevate
        self.pipe = None
        self.lock = threading.Lock()
        self.n = 0

    @property
    def connected(self) -> bool:
        return self.pipe is not None

    def connect(self, wait: float = 60.0) -> dict:
        """elevate 이면 Windows 확인 창이 뜬다. 승인은 사용자가 직접 한다."""
        if self.pipe:
            return {"ok": True}
        name = "lipdive-" + secrets.token_hex(12)
        args = f"--parent {os.getpid()} --pipe {name}"
        if self.elevate:
            r = ctypes.windll.shell32.ShellExecuteW(None, "runas", self.exe, args, None, 0)
            if r <= 32:
                return {"ok": False, "error": "declined"}
        else:
            subprocess.Popen([self.exe, *args.split()])
        end = time.time() + wait
        while time.time() < end:
            try:
                self.pipe = open(rf"\\.\pipe\{name}", "r+b", buffering=0)
                return {"ok": True}
            except OSError:
                time.sleep(0.1)
        return {"ok": False, "error": "timeout"}

    def _ask(self, op: str, **kw) -> dict:
        with self.lock:
            if not self.pipe:
                return {"ok": False, "error": "disconnected"}
            self.n += 1
            try:
                self.pipe.write((json.dumps({"id": self.n, "op": op, **kw}, ensure_ascii=False) + "\n").encode("utf-8"))
                buf = b""
                while not buf.endswith(b"\n"):
                    c = self.pipe.read(65536)
                    if not c:
                        raise OSError
                    buf += c
                return json.loads(buf)
            except (OSError, ValueError):
                self.close()
                return {"ok": False, "error": "disconnected"}

    def status(self):
        return self._ask("status")

    def draft(self, text):
        return self._ask("draft", text=text)

    def send(self, text):
        r = self._ask("send", text=text)
        if r.get("error") == "not_running":
            self.launch()
            r = self._ask("send", text=text)
        return r

    def stop(self):
        return self._ask("stop")

    def clear(self):
        return self._ask("clear")

    def tree(self):
        return self._ask("tree")

    def launch(self, wait=15.0):
        os.startfile(APP)
        end = time.time() + wait
        while time.time() < end:
            if self.status().get("running"):
                time.sleep(1.0)
                return True
            time.sleep(0.3)
        return False

    def close(self):
        p, self.pipe = self.pipe, None
        if p:
            try:
                p.close()
            except OSError:
                pass


def explain(r: dict) -> str:
    return "" if r.get("ok") else MESSAGES.get(r.get("error", ""), "처리하지 못했습니다")
