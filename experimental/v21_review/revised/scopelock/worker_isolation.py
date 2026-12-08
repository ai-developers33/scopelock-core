"""Run finite Python observations in Linux mount/PID namespaces without sockets.

This is process containment. Assertions and candidate share a Python interpreter
and are appropriate only for cooperative benchmark code. They supply finite tests.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import errno
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile


def _seccomp_file(path: Path) -> None:
    name = ctypes.util.find_library("seccomp")
    if not name:
        raise RuntimeError("libseccomp is required")
    lib = ctypes.CDLL(name)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x7FFF0000)
    if not ctx:
        raise RuntimeError("Unable to initialize seccomp")
    try:
        for call in ("socket", "socketpair", "connect", "bind", "listen", "accept",
                     "accept4", "ptrace", "process_vm_writev", "mount", "umount2", "bpf",
                     "keyctl", "reboot", "unshare", "setns", "clone", "clone3", "fork",
                     "vfork", "io_uring_setup"):
            nr = lib.seccomp_syscall_resolve_name(call.encode("ascii"))
            if nr >= 0 and lib.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, nr, 0):
                raise RuntimeError("Unable to install rule for " + call)
        with path.open("wb") as handle:
            if lib.seccomp_export_bpf(ctx, handle.fileno()) != 0:
                raise RuntimeError("Unable to export seccomp filter")
    finally:
        lib.seccomp_release(ctx)


def run_worker(script: str, payload: bytes, timeout: float) -> tuple[int, str]:
    bwrap = shutil.which("bwrap")
    if sys.platform != "linux" or bwrap is None:
        raise RuntimeError("isolated worker unavailable: Linux bubblewrap and libseccomp required")
    # System Python is sufficient for this stdlib-only worker. Never mount a user
    # environment, editable repository, data cache, or cloud drive into the child.
    python = Path("/usr/bin/python3").resolve()
    if not python.is_relative_to("/usr") or not python.is_file():
        raise RuntimeError("isolated system Python unavailable")
    with tempfile.TemporaryDirectory(prefix="scopelock-worker-") as td:
        root = Path(td)
        worker = root / "worker.py"
        worker.write_text(script, encoding="utf-8")
        (root / "payload").write_bytes(payload)
        bpf = root / "worker.bpf"
        _seccomp_file(bpf)
        cmd = [bwrap, "--unshare-all", "--share-net", "--die-with-parent", "--new-session",
               "--cap-drop", "ALL", "--clearenv", "--dir", "/proc", "--dev", "/dev",
               "--tmpfs", "/tmp", "--dir", "/work", "--chdir", "/work",
               "--ro-bind", str(worker), "/worker.py"]
        for path in ("/usr", "/lib", "/lib64", "/etc/ld.so.cache"):
            if Path(path).exists():
                cmd += ["--ro-bind", path, path]
        for key, value in {"HOME": "/tmp", "TMPDIR": "/tmp", "PATH": "/usr/bin",
                           "LC_ALL": "C.UTF-8"}.items():
            cmd += ["--setenv", key, value]
        with (root / "payload").open("rb") as inp, bpf.open("rb") as rules, (root / "log").open("w+b") as log:
            cmd += ["--seccomp", str(rules.fileno()), str(python), "-I", "-B", "-S", "/worker.py"]
            proc = subprocess.Popen(cmd, stdin=inp, stdout=log, stderr=log, pass_fds=(rules.fileno(),),
                                    start_new_session=True, env={"PATH": "/usr/bin:/bin"})
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                raise TimeoutError("isolated observation deadline expired")
            log.seek(0)
            return code, log.read(1048576).decode("utf-8", errors="replace")
