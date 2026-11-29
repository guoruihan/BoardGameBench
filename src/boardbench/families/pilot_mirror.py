"""Isolated, zero-model P0 opponent for trusted Harmonies pilot games.

The mirror sees only its own public observation and indexed legal actions over
a dedicated Unix socket. The sandbox has no GT/model socket, controller token,
hidden seed, or ledger mount. The supervisor meters its whole process tree.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import tempfile
import threading
import time

from .pilot_run import tree_hash, validate_submission
from .pilot_supervisor import (Limits, RuntimeMount, SandboxResult, SandboxSpec,
                               SandboxSupervisor, minimal_runtime)


MAX_FRAME = 8 * 1024 * 1024


class MirrorError(RuntimeError):
    """A mirror cannot provide a legal action; the GT must fail closed."""


def make_public_outer(observation: dict, seat: int, version: int, games: int,
                      cpu_seconds: float = 120) -> dict:
    """Construct exactly the public inputs consumed by the frozen P0 policy."""
    if type(seat) is not int or seat not in (0, 1):
        raise ValueError("mirror seat must be 0 or 1")
    if type(version) is not int or version < 0 or type(games) is not int or games < 1:
        raise ValueError("mirror version and game counter must be valid")
    if not isinstance(observation, dict) or "legal_actions" in observation:
        raise ValueError("mirror requires a public observation without legal actions")
    if type(cpu_seconds) not in (int, float) or not 0 < cpu_seconds <= 120:
        raise ValueError("mirror CPU cap must be in (0,120]")
    return dict(seat=seat, version=version, games=games,
                observation=json.loads(json.dumps(observation)),
                budget={"limits": {"cpu_core_seconds": cpu_seconds}})


def _validate_public_input(outer: dict, legal: list[dict], seat: int,
                           cpu_seconds: float) -> None:
    if not isinstance(outer, dict) or set(outer) != {"seat", "version", "games", "observation", "budget"}:
        raise MirrorError("mirror input has unexpected top-level fields")
    if type(outer["seat"]) is not int or outer["seat"] != seat:
        raise MirrorError("mirror seat changed")
    if type(outer["version"]) is not int or outer["version"] < 0:
        raise MirrorError("mirror version is invalid")
    if type(outer["games"]) is not int or outer["games"] < 1:
        raise MirrorError("mirror game counter is invalid")
    if not isinstance(outer["observation"], dict) or "legal_actions" in outer["observation"]:
        raise MirrorError("mirror observation is invalid")
    if outer["budget"] != {"limits": {"cpu_core_seconds": cpu_seconds}}:
        raise MirrorError("mirror budget differs from its trusted cap")
    if not isinstance(legal, list) or not legal:
        raise MirrorError("mirror legal actions are empty")
    for index, item in enumerate(legal):
        if (not isinstance(item, dict) or set(item) != {"action_index", "action"}
                or type(item["action_index"]) is not int or item["action_index"] != index
                or not isinstance(item["action"], dict)):
            raise MirrorError("mirror legal actions are malformed")


def _send_frame(connection: socket.socket, payload: dict) -> None:
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(raw) > MAX_FRAME:
        raise MirrorError("mirror frame exceeds limit")
    connection.sendall(struct.pack("!I", len(raw)) + raw)


def _recv_exact(connection: socket.socket, size: int) -> bytes:
    chunks = []
    while size:
        chunk = connection.recv(size)
        if not chunk:
            raise MirrorError("mirror worker disconnected")
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def _recv_frame(connection: socket.socket) -> dict:
    size = struct.unpack("!I", _recv_exact(connection, 4))[0]
    if size < 2 or size > MAX_FRAME:
        raise MirrorError("mirror frame length is invalid")
    try:
        payload = json.loads(_recv_exact(connection, size))
    except (ValueError, UnicodeError) as exc:
        raise MirrorError("mirror sent invalid JSON") from exc
    if not isinstance(payload, dict):
        raise MirrorError("mirror response must be an object")
    return payload


_WORKER = r'''"""Fixed zero-model opponent worker inside the pilot sandbox."""
import json
import os
import socket
import struct
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, '/work/submission')
from play import Policy

MAX_FRAME = 8 * 1024 * 1024

def recv_exact(conn, count):
    chunks = []
    while count:
        data = conn.recv(count)
        if not data:
            raise EOFError('trusted mirror broker closed')
        chunks.append(data)
        count -= len(data)
    return b''.join(chunks)

def receive(conn):
    count = struct.unpack('!I', recv_exact(conn, 4))[0]
    if count < 2 or count > MAX_FRAME:
        raise ValueError('invalid trusted frame length')
    return json.loads(recv_exact(conn, count))

def send(conn, value):
    raw = json.dumps(value, separators=(',', ':'), allow_nan=False).encode('utf-8')
    if len(raw) > MAX_FRAME:
        raise ValueError('worker frame too large')
    conn.sendall(struct.pack('!I', len(raw)) + raw)

def main():
    policy = Policy(cap=float(os.environ['MIRROR_CPU_CAP']))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.connect('/run/bench/mirror.sock')
        send(conn, {'kind': 'ready'})
        while True:
            message = receive(conn)
            if message.get('kind') == 'stop':
                send(conn, {'kind': 'stopped'})
                return
            if message.get('kind') != 'decide':
                send(conn, {'kind': 'error', 'type': 'invalid_command'})
                return
            try:
                index = policy(message['outer'], message['legal'])
            except Exception as exc:
                send(conn, {'kind': 'error', 'type': type(exc).__name__})
                return
            send(conn, {'kind': 'action', 'action_index': index})

if __name__ == '__main__':
    main()
'''


class MirrorProgram:
    """One pinned P0 policy instance and one metered sandbox per game."""

    def __init__(self, *, root: Path, source: Path, expected_sha256: str,
                 sdk_dir: Path, cpu_ids: tuple[int, ...], seat: int,
                 cpu_seconds: float = 120, wall_seconds: float = 1200,
                 rss_bytes: int = 8 * 1024 ** 3,
                 decision_timeout_seconds: float = 180):
        if type(seat) is not int or seat not in (0, 1):
            raise ValueError("mirror seat must be 0 or 1")
        if type(cpu_seconds) not in (int, float) or not 0 < cpu_seconds <= 120:
            raise ValueError("mirror CPU cap must be in (0,120]")
        if type(wall_seconds) not in (int, float) or wall_seconds <= 0:
            raise ValueError("mirror wall cap must be positive")
        if type(decision_timeout_seconds) not in (int, float) or decision_timeout_seconds <= 0:
            raise ValueError("mirror decision timeout must be positive")
        if not isinstance(expected_sha256, str) or len(expected_sha256) != 64 or any(
                c not in "0123456789abcdef" for c in expected_sha256):
            raise ValueError("invalid mirror source hash")
        source_argument = Path(source)
        manifest = validate_submission(source_argument)
        source = source_argument.resolve(strict=True)
        if manifest["entry_mode"] != "program":
            raise ValueError("mirror source must be a program submission")
        if tree_hash(source) != expected_sha256:
            raise ValueError("mirror source hash mismatch")
        for name in ("play.py", "planner_base"):
            path = source / name
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"mirror source lacks regular {name}")
        if not os.access(source / "planner_base", os.X_OK):
            raise ValueError("mirror planner_base is not executable")
        self.root = Path(root).resolve()
        if source == self.root or self.root in source.parents or source in self.root.parents:
            raise ValueError("mirror source and runtime must be separate")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.seat = seat
        self.cpu_cap = cpu_seconds
        self.wall_cap = wall_seconds
        self.source_sha256 = expected_sha256
        self._decision_timeout = float(decision_timeout_seconds)
        self._closed = False
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._cpu_seconds = 0.
        self._wall_seconds = 0.
        self.result: SandboxResult | None = None
        self.failure: str | None = None
        self._connection: socket.socket | None = None
        self._listener: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._sdk_dir = Path(sdk_dir).resolve(strict=True)
        self._cpu_ids = tuple(cpu_ids)
        self._rss_bytes = rss_bytes
        work = self.root / "work"
        submission = work / "submission"
        submission.mkdir(parents=True)
        for name in ("play.py", "planner_base"):
            shutil.copy2(source / name, submission / name)
            if hashlib.sha256((submission / name).read_bytes()).digest() != hashlib.sha256(
                    (source / name).read_bytes()).digest():
                raise MirrorError("mirror source changed while copying")
        if tree_hash(source) != expected_sha256:
            raise MirrorError("mirror source changed while copying")
        (work / "mirror_worker.py").write_text(_WORKER)
        self._work = work
        self._ledger_path = self.root / "ledger.json"
        self._trace_path = self.root / "actions.jsonl"
        # Linux AF_UNIX addresses are limited to about 108 bytes. Evaluation
        # roots can be deeply nested, so bind in a private short /tmp path.
        self._socket_tmp = tempfile.TemporaryDirectory(prefix="pilot-mirror-")
        self._socket_path = Path(self._socket_tmp.name) / "s"
        try:
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener.bind(str(self._socket_path))
            self._socket_path.chmod(0o600)
            listener.listen(1)
            listener.settimeout(0.5)
            self._listener = listener
            self._thread = threading.Thread(target=self._run, name="mirror-sandbox", daemon=True)
            self._thread.start()
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if self._thread and not self._thread.is_alive():
                    raise MirrorError(f"mirror sandbox exited during startup: {self.failure or 'unknown'}")
                try:
                    conn, _ = listener.accept()
                    self._connection = conn
                    conn.settimeout(self._decision_timeout)
                    if _recv_frame(conn) != {"kind": "ready"}:
                        raise MirrorError("mirror worker handshake is invalid")
                    return
                except socket.timeout:
                    continue
            raise MirrorError("mirror sandbox startup timed out")
        except BaseException:
            self.close()
            raise

    def _sample(self, cpu: float, wall: float, rss: int) -> None:
        with self._lock:
            self._cpu_seconds = cpu
            self._wall_seconds = wall

    def _run(self) -> None:
        try:
            runtime = minimal_runtime()
            libstdcpp = Path("/lib/x86_64-linux-gnu/libstdc++.so.6")
            if not libstdcpp.is_file():
                raise MirrorError("system libstdc++ is required")
            runtime.append(RuntimeMount(libstdcpp, str(libstdcpp)))
            spec = SandboxSpec(
                argv=["/usr/bin/python3", "/work/mirror_worker.py"],
                work_dir=self._work, sdk_dir=self._sdk_dir,
                ledger_path=self._ledger_path, cpu_ids=self._cpu_ids,
                limits=Limits(self.cpu_cap, self.wall_cap, self._rss_bytes),
                runtime_mounts=runtime,
                sockets={"mirror.sock": self._socket_path},
                env={"PYTHONPATH": "/bench", "PYTHONDONTWRITEBYTECODE": "1",
                     "MIRROR_CPU_CAP": str(self.cpu_cap)},
                on_sample=self._sample,
                stop_requested=lambda: "mirror_closed" if self._stop.is_set() else None,
            )
            self.result = SandboxSupervisor().run(spec)
            with self._lock:
                self._cpu_seconds = self.result.cpu_seconds
                self._wall_seconds = self.result.active_wall_seconds
            if self.result.reason != "exited" or self.result.exit_code != 0:
                self.failure = self.result.reason
        except BaseException as exc:
            self.failure = f"{type(exc).__name__}: {exc}"

    @property
    def cpu_seconds(self) -> float:
        with self._lock:
            return self._cpu_seconds

    @property
    def wall_seconds(self) -> float:
        with self._lock:
            return self._wall_seconds

    def decide(self, public_outer: dict, legal: list[dict]) -> int:
        if self._closed or self._connection is None:
            raise MirrorError("mirror is closed")
        _validate_public_input(public_outer, legal, self.seat, self.cpu_cap)
        if self.failure is not None:
            raise MirrorError(f"mirror sandbox failed: {self.failure}")
        try:
            _send_frame(self._connection, {"kind": "decide", "outer": public_outer, "legal": legal})
            response = _recv_frame(self._connection)
            if response.get("kind") != "action":
                self.failure = f"worker_error:{response.get('type', 'invalid_response')}"
                raise MirrorError(f"mirror worker error: {response.get('type', 'invalid_response')}")
            index = response.get("action_index")
            if type(index) is not int or not 0 <= index < len(legal):
                self.failure = "illegal_action_index"
                raise MirrorError("mirror selected an illegal action index")
            with self._trace_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"version": public_outer["version"], "seat": self.seat,
                                         "action_index": index, "cpu_seconds": self.cpu_seconds},
                                        separators=(",", ":")) + "\n")
            return index
        except (OSError, socket.timeout, ValueError) as exc:
            self.failure = f"{type(exc).__name__}: {exc}"
            raise MirrorError("mirror IPC failed") from exc

    def close(self) -> SandboxResult | None:
        """Stop the worker and finalize accounting. Safe after partial startup."""
        if self._closed:
            return self.result
        self._closed = True
        conn = self._connection
        if conn is not None:
            try:
                conn.settimeout(2)
                _send_frame(conn, {"kind": "stop"})
                _recv_frame(conn)
            except (OSError, MirrorError):
                pass
            finally:
                conn.close()
        if self._thread is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                self._stop.set()
                self._thread.join(timeout=5)
            if self._thread.is_alive():
                self.failure = "mirror sandbox did not stop"
        if self._listener is not None:
            self._listener.close()
        self._socket_tmp.cleanup()
        return self.result


__all__ = ["MirrorError", "MirrorProgram", "make_public_outer"]
