"""Resource-limited Linux execution using bubblewrap and a socket-denying seccomp filter.

Fails closed when the isolation tools are unavailable. This is an execution harness,
not a claim that arbitrary hostile programs are safe under every kernel/container.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import errno
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path


def _seccomp_file(path: Path) -> None:
    name = ctypes.util.find_library("seccomp")
    if not name:
        raise RuntimeError("libseccomp is required for isolated test execution")
    lib = ctypes.CDLL(name)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("Unable to create seccomp filter")
    try:
        for syscall in ("socket", "connect", "bind", "listen", "accept", "accept4",
                        "ptrace", "mount", "umount2", "bpf", "keyctl", "reboot"):
            nr = lib.seccomp_syscall_resolve_name(syscall.encode())
            if nr >= 0 and lib.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, nr, 0) != 0:
                raise RuntimeError("Cannot deny syscall " + syscall)
        with path.open("wb") as f:
            if lib.seccomp_export_bpf(ctx, f.fileno()) != 0:
                raise RuntimeError("Cannot export seccomp filter")
    finally:
        lib.seccomp_release(ctx)


@lru_cache(maxsize=8)
def oracle_runtime(python_executable: str | None = None) -> dict:
    """Identify a trusted interpreter without resolving away its virtualenv path."""
    executable = str(Path(python_executable or sys.executable).absolute())
    probe = (
        "import sys,json,platform,importlib.metadata as m; "
        "print(json.dumps({'executable':sys.executable,'prefix':sys.prefix,"
        "'base_prefix':sys.base_prefix,'python':platform.python_version(),"
        "'platform':platform.platform(),'packages':dict(sorted("
        "(d.metadata['Name'],d.version) for d in m.distributions() if d.metadata['Name']))}))"
    )
    try:
        runtime = json.loads(subprocess.check_output([executable, "-I", "-c", probe], text=True, timeout=15))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError("Cannot identify the selected oracle interpreter") from exc
    runtime["executable"] = executable
    return runtime


def evaluate_isolated(payload: dict, timeout: float = 30, memory_gib: int = 4,
                      python_executable: str | None = None) -> dict:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return {"status": "infrastructure_error", "error": "bubblewrap is required; no unsafe fallback", "joint_success": False}
    started = time.perf_counter()
    runtime = oracle_runtime(python_executable)
    executable = runtime["executable"]
    package = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="scopelock-oracle-") as td:
        folder = Path(td)
        (folder / "input.json").write_text(json.dumps(payload))
        try:
            _seccomp_file(folder / "seccomp.bpf")
        except (OSError, RuntimeError) as exc:
            return {"status": "infrastructure_error", "error": str(exc), "joint_success": False}
        args = [bwrap, "--unshare-all", "--share-net", "--die-with-parent", "--new-session",
                "--clearenv", "--dir", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                "--tmpfs", "/work", "--chdir", "/work"]
        # Network namespace creation can be prohibited by managed hosts. Seccomp
        # denies socket creation/connect even though the network namespace is shared.
        mounts = {Path("/usr"), Path("/lib"), Path("/lib64"),
                  Path(runtime["prefix"]), Path(runtime["base_prefix"])}
        for p in sorted(mounts):
            if p.exists():
                args += ["--ro-bind", str(p), str(p)]
        # Colab's venv interpreter can resolve through /etc/alternatives.
        # Bind only the selected interpreter's external link targets, not /etc.
        link = Path(executable)
        visited = set()
        while link.is_symlink() and link not in visited:
            visited.add(link)
            target = Path(os.readlink(link))
            link = target if target.is_absolute() else link.parent / target
            if not any(link.is_relative_to(root) for root in mounts):
                args += ["--ro-bind", str(link.resolve()), str(link)]
        args += ["--ro-bind", str(package), "/code/scopelock",
                 "--ro-bind", str(folder / "input.json"), "/input.json"]
        if Path("/etc/ld.so.cache").exists():
            args += ["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
        for k, v in {"HOME": "/work", "TMPDIR": "/tmp", "PATH": str(Path(executable).parent) + ":/usr/bin",
                     "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                     "MKL_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "", "MPLCONFIGDIR": "/tmp/mpl"}.items():
            args += ["--setenv", k, v]
        with (folder / "seccomp.bpf").open("rb") as filt, (folder / "log").open("w+b") as log:
            args += ["--seccomp", str(filt.fileno()), executable, "-B",
                     "/code/scopelock/experiments/worker.py", "/input.json", str(timeout), str(memory_gib)]
            proc = subprocess.Popen(args, stdout=log, stderr=log, pass_fds=(filt.fileno(),),
                                    start_new_session=True, env={"PATH": "/usr/bin:/bin"})
            try:
                proc.wait(timeout=timeout + 5)
                status = "finished"
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                status = "timeout"
            log.seek(0)
            raw = log.read(2 ** 20).decode("utf-8", errors="replace")
        result = None
        for line in reversed(raw.splitlines()):
            if line.startswith("SCOPELOCK_ORACLE_RESULT="):
                try:
                    result = json.loads(line.split("=", 1)[1])
                except json.JSONDecodeError:
                    pass
                break
        if result is None:
            result = {"status": "timeout" if status == "timeout" or proc.returncode in (-signal.SIGXCPU, 128 + signal.SIGXCPU)
                      else "worker_error", "joint_success": False, "error": raw[-4000:]}
        result["oracle_wall_seconds"] = time.perf_counter() - started
        result["worker_returncode"] = proc.returncode
        result["isolation"] = "bubblewrap_ro_mounts_seccomp_no_sockets"
        return result
