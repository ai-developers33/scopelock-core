"""Build a portable development notebook from reviewed sources and fixed public inputs."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
from textwrap import dedent
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def md(body):
    return {"cell_type":"markdown","metadata":{},"source":dedent(body).strip().splitlines(keepends=True)}


def code(body):
    return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],
            "source":dedent(body).strip().splitlines(keepends=True)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    selected = sorted((ROOT/"revised/scopelock").glob("*.py")) + sorted((ROOT/"fixed_tests").glob("test_*.py"))
    selected += [ROOT/"tooling/fetch_review_data.py",ROOT/"requirements-cpu.txt",ROOT/"requirements-decoding.txt"]
    handle=io.BytesIO()
    with ZipFile(handle,"w") as z:
        for path in selected:
            info=ZipInfo(path.relative_to(ROOT).as_posix(),date_time=(2026,1,1,0,0,0))
            z.writestr(info,path.read_bytes(),compress_type=ZIP_DEFLATED)
    packet=handle.getvalue()
    digest=hashlib.sha256(packet).hexdigest()
    blob=base64.b64encode(packet).decode()
    cells=[md("""
    # ScopeLock V2.1 development diagnostic
    This notebook prepares six public Python editing tasks and compares two decoding arms. Both arms receive the same full-source editing prompt, token budget and JSON output format. The treatment applies a token mask to the JSON source envelope. This experiment measures that intervention only.

    The original V2.1 notebook passed its 20 supplied CPU tests. Independent checks exposed false proofs and problems with dataset and model revisions. This workbook uses the review branch and keeps the final evaluation closed. Run the preparation cells on CPU. Enable the optional generation cell in a fresh Colab GPU session to collect development observations. The published-data oracles run later on a separate Linux host. No Drive access is requested.
    """), code("""
    import base64, hashlib, io, json, os, pathlib, subprocess, sys, tempfile, venv, zipfile
    HERE = pathlib.Path.cwd()
    WORK = pathlib.Path(tempfile.mkdtemp(prefix="scopelock-review-"))
    bundle = base64.b64decode(PACKET, validate=True)
    if hashlib.sha256(bundle).hexdigest() != BUNDLE_SHA:
        raise ValueError("Embedded source checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        for item in archive.infolist():
            rel = pathlib.PurePosixPath(item.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError("Invalid embedded path")
            dst = WORK.joinpath(*rel.parts)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(archive.read(item))
    VENV = WORK / "runtime"
    venv.EnvBuilder(with_pip=True).create(VENV)
    PY = str(VENV / "bin/python")
    subprocess.run([PY, "-m", "pip", "install", "-q", "-r", str(WORK / "requirements-cpu.txt")], check=True)
    ENV = dict(os.environ, PYTHONPATH=str(WORK/"revised"), PYTHONNOUSERSITE="1")
    OUT = HERE / ("ScopeLock_development_" + BUNDLE_SHA[:12])
    def run(*args):
        subprocess.run([PY, *map(str,args)], cwd=WORK, env=ENV, check=True)
    print("Source bundle", BUNDLE_SHA)
    """),code("""
    run("-m","scopelock.development_run","prepare","--out",OUT)
    run("-m","scopelock.development_run","status","--out",OUT)
    """),md("""
    ## Optional GPU generation
    Start with a fresh GPU runtime and retain the completed export. This diagnostic assigns six development tasks to three fixed model revisions and two arms, for 36 deliveries. An interrupted delivery stays in the denominator. A fresh runtime loses local checkpoints unless you save the output directory. The notebook does not download reference solutions into the generation manifest or execute generated Python.
    """),code("""
    RUN_DEVELOPMENT_GENERATION = False
    if RUN_DEVELOPMENT_GENERATION:
        run("-m","pip","install","-q","-r",WORK/"requirements-decoding.txt")
        run("-m","scopelock.development_run","generate","--out",OUT)
    else:
        print("Prepared only. No model generation requested in this session.")
    """),md("""
    ## Export and independent scoring
    The ZIP contains the manifest, measured attempts and environment record when present. Exporting a preparation-only session yields zero generation records. For an assigned 36-job run, the independent scoring command in the repository checks the same pinned inputs and requires every assigned job. Scoring requires Linux, bubblewrap and libseccomp. An incomplete run remains available for diagnosis.
    """),code("""
    import shutil
    run("-m","scopelock.development_run","status","--out",OUT)
    archive_path = shutil.make_archive(str(OUT), "zip", root_dir=OUT)
    print(archive_path)
    try:
        from google.colab import files
        files.download(archive_path)
    except ImportError:
        pass
    """)]
    body="".join(cells[1]["source"]).replace("base64.b64decode(PACKET,",f"base64.b64decode({blob!r},")
    body=body.replace("BUNDLE_SHA",repr(digest))
    cells[1]["source"]=body.splitlines(keepends=True)
    for i,c in enumerate(cells):
        c["id"]=f"scopelock-review-{i}"
    nb={"cells":cells,"metadata":{"accelerator":"GPU","colab":{"name":args.output.name,"gpuType":"T4"},
        "kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
