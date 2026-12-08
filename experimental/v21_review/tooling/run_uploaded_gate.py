"""Replay the uploaded cell 7 with curated fixtures, read-only inputs and no sockets."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

INNER = """import os, pathlib, runpy, sys
sys.path.insert(0, '/source')
os.chdir('/source')
runpy.run_path('/gate.py', init_globals={'BASE_PKG_DIR': pathlib.Path('/source'), 'RESULTS_DIR': pathlib.Path('/output')})
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--cell", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--isolation-module", type=Path, required=True)
    args = p.parse_args()
    executable = Path(sys.executable).absolute()
    spec = importlib.util.spec_from_file_location("scopelock_fixture_isolation", args.isolation_module)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="scopelock-gate-") as td:
        tmp = Path(td)
        seccomp = tmp / "net.bpf"
        module._seccomp_file(seccomp)
        out = tmp / "outputs"
        out.mkdir()
        flags = [shutil.which("bwrap") or "bwrap", "--unshare-all", "--share-net",
                 "--die-with-parent", "--new-session", "--clearenv", "--dir", "/proc",
                 "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/source",
                 "--ro-bind", str(args.source.resolve()), "/source",
                 "--ro-bind", str(args.cell.resolve()), "/gate.py", "--bind", str(out), "/output"]
        mounts = {Path("/usr"), Path("/lib"), Path("/lib64"), Path("/etc/ld.so.cache"),
                  Path(sys.prefix), Path(sys.base_prefix)}
        for path in sorted(mounts):
            if path.exists():
                flags += ["--ro-bind", str(path), str(path)]
        env = {"HOME": "/tmp", "TMPDIR": "/tmp", "PATH": str(executable.parent) + ":/usr/bin",
               "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "LANG": "C.UTF-8"}
        for key, value in env.items():
            flags += ["--setenv", key, value]
        with seccomp.open("rb") as f, (args.output / "cell7.log").open("wb") as log:
            cmd = flags + ["--seccomp", str(f.fileno()), str(executable), "-B", "-c", INNER]
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, pass_fds=[f.fileno()],
                                    start_new_session=True, env={"PATH": "/usr/bin:/bin"})
            try:
                rc = proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                rc = 124
        report_name = "pre_gpu_audit_and_limitations_report.json"
        report = out / report_name
        if report.is_file() and not report.is_symlink():
            with report.open() as fp:
                json.load(fp)
            shutil.copyfile(report, args.output / report_name)
        return rc


if __name__ == "__main__":
    sys.exit(main())
