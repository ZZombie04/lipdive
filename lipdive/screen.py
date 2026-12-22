"""앞에 있는 창의 단추·메뉴 이름. 지금 누를 수 있는 것의 이름을 알면 비슷한 입모양 가운데서 고르기 쉽다."""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from pathlib import Path

from . import hangul as H
from .store import ROOT

EXE = ROOT / "bridge" / "LipDiveScreen.exe"


def tidy(raw: str) -> str:
    """'새 문서(N) Ctrl+N' → '새 문서'. 소리 내어 부를 수 없는 이름은 버린다."""
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]|(Ctrl|Alt|Shift|Win)\s*\+.*$", " ", raw)
    if re.search(r"[A-Za-z0-9]", s):
        return ""
    s = H.clean(s)
    n = len(s.replace(" ", ""))
    return s if 1 <= n <= 12 and s.count(" ") <= 3 else ""


class Screen:
    def __init__(self, exe: Path = EXE, window: int = 0):
        self.exe, self.proc, self.names, self.at = Path(exe), None, [], 0.0
        self.turn = threading.Semaphore(0)
        self.on, self.window = True, window
        threading.Thread(target=self._run, daemon=True).start()

    def look(self):
        """말을 시작할 때 부른다. 말이 끝날 즈음에는 이름이 와 있다."""
        if not self.turn._value:
            self.turn.release()

    def recent(self, age: float = 15.0) -> list[str]:
        return self.names if time.time() - self.at < age else []

    def _run(self):
        while self.on:
            self.turn.acquire()
            if not self.on:
                break
            try:
                if self.proc is None or self.proc.poll() is not None:
                    self.proc = subprocess.Popen([str(self.exe), str(os.getpid()), *([str(self.window)] if self.window else [])], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.proc.stdin.write("\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
                self.names, self.at = list(dict.fromkeys(n for n in map(tidy, line.rstrip("\n").split("\t")) if n)), time.time()
            except OSError:
                self.names = []

    def close(self):
        self.on = False
        self.turn.release()
        if self.proc and self.proc.poll() is None:
            self.proc.stdin.close()
