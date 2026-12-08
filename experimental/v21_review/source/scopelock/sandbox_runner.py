"""Isolated Subprocess Sandbox for Executing Untrusted LLM-Generated Python Code (Audit Item 11).

Eliminates all in-process `exec()` of candidate code and isolates child execution from:
  1. Mounted Google Drive (`/content/drive`, `/gdrive`) and user home/config directories.
  2. Sensitive environment variables (`HF_TOKEN`, `GOOGLE_*`, API keys, Colab secrets).
  3. Network access (`socket`, `http`, `urllib`), child process spawning (`subprocess`, `os.system`, `fork`),
     and `ctypes` native FFI escapes via an in-child `sys.addaudithook` kernel installed prior to loading
     untrusted code, combined with `python3 -I -B` isolated mode and POSIX `resource` limits.
"""

from __future__ import annotations
import json
import os
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Sequence, Tuple


_CHILD_HARNESS_TEMPLATE = r'''
import builtins
import json
import os
import resource
import sys

SANDBOX_DIR = os.path.realpath(sys.argv[1])
PAYLOAD_PATH = os.path.realpath(sys.argv[2])

# 1. Apply OS resource limits (CPU seconds, file size, open descriptors)
try:
    resource.setrlimit(resource.RLIMIT_CPU, (4, 5))
except Exception:
    pass
try:
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
except Exception:
    pass

with open(PAYLOAD_PATH, "r", encoding="utf-8") as _pf:
    _PAYLOAD = json.load(_pf)

# Remove payload file before untrusted code runs so candidate code cannot inspect test inputs from disk
try:
    os.unlink(PAYLOAD_PATH)
except OSError:
    pass

_ALLOWED_READ_PREFIXES = tuple(
    os.path.realpath(p)
    for p in (
        SANDBOX_DIR,
        sys.prefix,
        sys.exec_prefix,
        getattr(sys, "base_prefix", sys.prefix),
        "/usr/lib",
        "/usr/local/lib",
        "/lib",
    )
    if p and os.path.exists(p)
)

_FORBIDDEN_PATH_SUBSTRINGS = (
    "/content/drive",
    "/gdrive",
    "/MyDrive",
    "/.config",
    "/.cache",
    "/.ssh",
    "/.aws",
    "/etc/passwd",
    "/etc/shadow",
    "/proc/self/environ",
)

_BLOCKED_AUDIT_PREFIXES = (
    "socket.",
    "urllib.",
    "http.client.",
    "ftplib.",
    "smtplib.",
    "telnetlib.",
    "webbrowser.",
    "subprocess.",
    "os.system",
    "os.popen",
    "os.fork",
    "os.posix_spawn",
    "os.exec",
    "os.kill",
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.rename",
    "os.chmod",
    "os.chown",
    "os.symlink",
    "os.link",
    "shutil.",
    "ctypes.dlopen",
    "ctypes.CDLL",
)


def _is_path_allowed(raw_path, mode_str: str) -> bool:
    if isinstance(raw_path, int):
        return False
    try:
        p_str = os.fspath(raw_path)
        if isinstance(p_str, bytes):
            p_str = p_str.decode("utf-8", errors="ignore")
    except Exception:
        return False
    real_p = os.path.realpath(os.path.abspath(p_str))
    for bad in _FORBIDDEN_PATH_SUBSTRINGS:
        if bad.lower() in real_p.lower() or bad.lower() in p_str.lower():
            return False
    is_write = any(ch in mode_str for ch in ("w", "a", "x", "+"))
    if is_write:
        return real_p == SANDBOX_DIR or real_p.startswith(SANDBOX_DIR + os.sep)
    return any(real_p == pref or real_p.startswith(pref + os.sep) for pref in _ALLOWED_READ_PREFIXES)


_AUDIT_ACTIVE = False


def _sandbox_audit_hook(event: str, args: tuple) -> None:
    if not _AUDIT_ACTIVE:
        return
    for pref in _BLOCKED_AUDIT_PREFIXES:
        if event == pref or event.startswith(pref):
            raise PermissionError(f"ScopeLockSandboxViolation: blocked event '{event}'")
    if event == "open":
        path_arg = args[0] if len(args) > 0 else ""
        mode_arg = str(args[1]) if len(args) > 1 and args[1] is not None else "r"
        flags_arg = int(args[2]) if len(args) > 2 and isinstance(args[2], int) else 0
        _write_flags = (
            getattr(os, "O_WRONLY", 1)
            | getattr(os, "O_RDWR", 2)
            | getattr(os, "O_CREAT", 64)
            | getattr(os, "O_TRUNC", 512)
            | getattr(os, "O_APPEND", 1024)
        )
        if flags_arg & _write_flags:
            mode_arg = mode_arg + "w"
        if not _is_path_allowed(path_arg, mode_arg):
            raise PermissionError(f"ScopeLockSandboxViolation: blocked file access '{path_arg}' (mode={mode_arg})")
    elif event in ("os.listdir", "os.scandir", "os.chdir", "os.mkdir", "os.makedirs"):
        path_arg = args[0] if len(args) > 0 and args[0] is not None else "."
        if not _is_path_allowed(path_arg, "w" if "mkdir" in event else "r"):
            raise PermissionError(f"ScopeLockSandboxViolation: blocked directory op '{event}' on '{path_arg}'")


sys.addaudithook(_sandbox_audit_hook)

def _emit_and_exit(result_obj: dict) -> None:
    global _AUDIT_ACTIVE
    _AUDIT_ACTIVE = False
    sys.stdout.write("\n__SCOPELOCK_SANDBOX_JSON__:" + json.dumps(result_obj) + "\n")
    sys.stdout.flush()
    sys.exit(0)


mode = _PAYLOAD["mode"]
_AUDIT_ACTIVE = True

if mode == "unit_test":
    ns = {"__name__": "__scopelock_sandbox__"}
    _ut_res = None
    try:
        exec(compile(_PAYLOAD["candidate_code"], "<candidate>", "exec"), ns)
        exec(compile(_PAYLOAD["test_code"], "<heldout_test>", "exec"), ns)
        _ut_res = {"ok": True, "message": "PASS"}
    except BaseException as exc:
        _ut_res = {"ok": False, "message": f"{type(exc).__name__}: {exc}"[:240]}
    _emit_and_exit(_ut_res)

elif mode == "differential_batch":
    ns_o = {"__name__": "__orig__"}
    ns_e = {"__name__": "__edit__"}
    _load_err = None
    try:
        exec(compile(_PAYLOAD["orig_code"], "<orig>", "exec"), ns_o)
    except BaseException as exc:
        _load_err = {"load_ok": False, "side": "orig", "error": f"{type(exc).__name__}: {exc}"[:240]}
    if _load_err is not None:
        _emit_and_exit(_load_err)
    try:
        exec(compile(_PAYLOAD["edit_code"], "<edit>", "exec"), ns_e)
    except BaseException as exc:
        _load_err = {"load_ok": False, "side": "edit", "error": f"{type(exc).__name__}: {exc}"[:240]}
    if _load_err is not None:
        _emit_and_exit(_load_err)

    unit_reports = {}
    for item in _PAYLOAD["items"]:
        uid = item["unit_id"]
        ukind = item["unit_kind"]
        if ukind != "function":
            sym = item["symbol"]
            vo = ns_o.get(sym, "<MISSING>")
            ve = ns_e.get(sym, "<MISSING>")
            eq = (type(vo) is type(ve)) and (vo == ve)
            unit_reports[uid] = {
                "status": "TESTED" if eq else "VIOLATED",
                "tested_count": 1 if eq else 0,
                "cex": None if eq else {"unit": uid, "orig": repr(vo)[:120], "edit": repr(ve)[:120]},
            }
            continue

        fn_o = ns_o.get(uid)
        fn_e = ns_e.get(uid)
        if not callable(fn_o) or not callable(fn_e):
            unit_reports[uid] = {
                "status": "VIOLATED",
                "tested_count": 0,
                "cex": {"unit": uid, "detail": "Protected callable missing or non-callable after edit"},
            }
            continue

        exact_eq = bool(item["exact_eq"])
        tested_ok = 0
        cex = None
        for call_spec in item["calls"]:
            p_args = tuple(call_spec["args"])
            kw_args = dict(call_spec["kwargs"])
            orig_exc = None
            res_o = None
            try:
                res_o = fn_o(*p_args, **kw_args)
            except BaseException as exc_o:
                if isinstance(exc_o, PermissionError) and "ScopeLockSandboxViolation" in str(exc_o):
                    cex = {"unit": uid, "sandbox_violation": str(exc_o)}
                    break
                orig_exc = type(exc_o).__name__

            edit_exc = None
            res_e = None
            try:
                res_e = fn_e(*p_args, **kw_args)
            except BaseException as exc_e:
                if isinstance(exc_e, PermissionError) and "ScopeLockSandboxViolation" in str(exc_e):
                    cex = {"unit": uid, "sandbox_violation": str(exc_e)}
                    break
                edit_exc = type(exc_e).__name__

            if exact_eq:
                if orig_exc is not None or edit_exc is not None:
                    if orig_exc != edit_exc:
                        cex = {
                            "unit": uid,
                            "args": list(p_args),
                            "kwargs": kw_args,
                            "orig_outcome": orig_exc or repr(res_o)[:80],
                            "edit_outcome": edit_exc or repr(res_e)[:80],
                        }
                        break
                    tested_ok += 1
                    continue
                if (type(res_o) is not type(res_e)) or (res_o != res_e):
                    cex = {
                        "unit": uid,
                        "args": list(p_args),
                        "kwargs": kw_args,
                        "orig_output": repr(res_o)[:80],
                        "edit_output": repr(res_e)[:80],
                    }
                    break
                tested_ok += 1
            else:
                if orig_exc is None and edit_exc is not None:
                    cex = {
                        "unit": uid,
                        "args": list(p_args),
                        "kwargs": kw_args,
                        "orig_output": repr(res_o)[:80],
                        "edit_exception": edit_exc,
                    }
                    break
                if orig_exc is None and edit_exc is None and (type(res_o) is not type(res_e)):
                    cex = {
                        "unit": uid,
                        "args": list(p_args),
                        "kwargs": kw_args,
                        "type_drift": f"{type(res_o).__name__} -> {type(res_e).__name__}",
                    }
                    break
                if orig_exc is None:
                    tested_ok += 1

        if cex is not None:
            unit_reports[uid] = {"status": "VIOLATED", "tested_count": tested_ok, "cex": cex}
        elif tested_ok > 0:
            unit_reports[uid] = {"status": "TESTED", "tested_count": tested_ok, "cex": None}
        else:
            unit_reports[uid] = {"status": "UNKNOWN", "tested_count": 0, "cex": None}

    _emit_and_exit({"load_ok": True, "reports": unit_reports})
'''


def _scrubbed_env(sandbox_dir: str) -> Dict[str, str]:
    """Build credential-free minimal environment with zero inherited tokens or Drive paths."""
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": sandbox_dir,
        "TMPDIR": sandbox_dir,
        "TEMP": sandbox_dir,
        "TMP": sandbox_dir,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
    }


def _invoke_sandbox_payload(payload: Dict[str, Any], timeout_sec: float = 4.5) -> Tuple[bool, Dict[str, Any], str]:
    base_tmp = "/tmp" if os.path.isdir("/tmp") else None
    with tempfile.TemporaryDirectory(prefix="sl_iso_", dir=base_tmp) as sdir:
        os.chmod(sdir, 0o700)
        harness_path = os.path.join(sdir, "_harness.py")
        payload_path = os.path.join(sdir, "_payload.json")
        with open(harness_path, "w", encoding="utf-8") as hf:
            hf.write(_CHILD_HARNESS_TEMPLATE)
        with open(payload_path, "w", encoding="utf-8") as pf:
            json.dump(payload, pf)

        # `-I` runs Python in isolated mode (ignores PYTHONPATH, PYTHONHOME, user site-packages)
        cmd = [sys.executable, "-I", "-B", harness_path, sdir, payload_path]
        try:
            proc = subprocess.run(
                cmd,
                cwd=sdir,
                env=_scrubbed_env(sdir),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return False, {}, f"TimeoutExpired(>{timeout_sec}s)"
        except Exception as exc:
            return False, {}, f"{type(exc).__name__}: {exc}"

        marker = "__SCOPELOCK_SANDBOX_JSON__:"
        for line in reversed((proc.stdout or "").splitlines()):
            if line.startswith(marker):
                try:
                    data = json.loads(line[len(marker):])
                    return True, data, ""
                except Exception:
                    break
        err_tail = ((proc.stderr or proc.stdout or "Sandbox Crash").strip().splitlines() or ["Sandbox Crash"])[-1]
        return False, {}, err_tail[:240]


def run_sandboxed_python_unit_test(
    candidate_code: str,
    test_harness_code: str,
    timeout_sec: float = 4.5,
) -> Tuple[bool, str]:
    """Execute candidate Python code + test assertions inside the credential-scrubbed Drive-isolated sandbox."""
    ok_ipc, data, err = _invoke_sandbox_payload(
        {
            "mode": "unit_test",
            "candidate_code": candidate_code,
            "test_code": test_harness_code,
        },
        timeout_sec=timeout_sec,
    )
    if not ok_ipc:
        return False, err
    return bool(data.get("ok", False)), str(data.get("message", "Failed"))


def run_sandboxed_differential_batch(
    orig_code: str,
    edit_code: str,
    items: Sequence[Dict[str, Any]],
    timeout_sec: float = 5.0,
) -> Tuple[bool, Dict[str, Any], str]:
    """Execute differential input-output & exception-equivalence probes in the isolated child sandbox."""
    ok_ipc, data, err = _invoke_sandbox_payload(
        {
            "mode": "differential_batch",
            "orig_code": orig_code,
            "edit_code": edit_code,
            "items": list(items),
        },
        timeout_sec=timeout_sec,
    )
    if not ok_ipc:
        return False, {}, err
    if not data.get("load_ok", False):
        return False, {}, f"Module load error ({data.get('side')}): {data.get('error')}"
    return True, dict(data.get("reports", {})), ""
