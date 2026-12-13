"""In-memory log buffer for the cell monitor, delivered over the existing SSE connection."""
import re
import sys
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

LEVELS = ("info", "warn", "error")
SOURCES = ("cell", "state", "gripper", "cam1", "cam2", "action", "stop", "server", "client")

# values of any ?key= / &token= style parameter (LAN access key, cell token in a URL)
_PARAM_RE = re.compile(r'([?&;\s]|^)(key|token)=[^&\s"\']+')


class LogBook:
    def __init__(self, maxlen=1000, log_dir=None, file_prefix="cell_monitor"):
        self._q = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._next = 1
        self._secrets = []
        self._dir = Path(log_dir) if log_dir else None
        self._prefix = file_prefix
        self._file_ok = self._dir is not None

    def add_secret(self, s):
        if s and len(str(s)) >= 4:
            self._secrets.append(str(s))

    def _scrub(self, msg):
        msg = _PARAM_RE.sub(lambda m: m.group(1) + m.group(2) + "=***", str(msg))
        for s in self._secrets:
            msg = msg.replace(s, "***")
        return msg[:1000]

    def add(self, level, source, msg):
        if level not in LEVELS:
            raise ValueError(f"unknown log level {level!r}")
        if source not in SOURCES:
            raise ValueError(f"unknown log source {source!r}")
        with self._lock:
            e = {"id": self._next, "t": datetime.now().isoformat(timespec="milliseconds"),
                 "level": level, "source": source, "msg": self._scrub(msg)}
            self._next += 1
            self._q.append(e)
            self._write_file(e)
        return e

    def _write_file(self, e):
        if not self._file_ok:
            return
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            day = e["t"][:10].replace("-", "")
            with open(self._dir / f"{self._prefix}_{day}.log", "a") as f:
                f.write(f"{e['t']} {e['level'].upper():<5} {e['source']:<7} {e['msg']}\n")
        except OSError as ex:
            self._file_ok = False
            print(f"cell monitor: log file disabled: {ex}", file=sys.stderr)

    def since(self, last_id):
        with self._lock:
            return [e for e in self._q if e["id"] > last_id]

    def all(self):
        with self._lock:
            return list(self._q)
