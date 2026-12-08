"""Extract only literal module writes from the reviewed upload without executing cells."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

EXPECTED = "310bec3e3dfd72463d3ad764a12eb26f9f22830a1156e14a93393ae96f9f0711"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("notebook", type=Path)
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    raw = args.notebook.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Notebook differs from the reviewed version")
    nb = json.loads(raw)
    source_root = args.root / "source"
    cell_root = args.root / "cells"
    cell_root.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for i, cell in enumerate(nb["cells"]):
        s = "".join(cell["source"])
        ext = "py" if cell["cell_type"] == "code" else "md"
        (cell_root / f"{i:02}.{ext}").write_text(s, encoding="utf-8")
        if not 2 <= i <= 6:
            continue
        target = None
        for st in ast.parse(s).body:
            if isinstance(st, ast.Assign) and any(isinstance(n,ast.Name) and n.id == "_target" for n in st.targets):
                v = st.value
                if not (isinstance(v,ast.BinOp) and isinstance(v.op,ast.Div) and isinstance(v.left,ast.Name)
                        and v.left.id=="BASE_PKG_DIR" and isinstance(v.right,ast.Constant) and isinstance(v.right.value,str)):
                    raise ValueError("Unexpected target expression")
                target = Path(v.right.value)
                if target.is_absolute() or len(target.parts)!=2 or target.parts[0] not in {"tests","scopelock"} or target.suffix!=".py":
                    raise ValueError("Invalid source path")
            elif isinstance(st,ast.Expr) and isinstance(st.value,ast.Call):
                call=st.value
                if isinstance(call.func,ast.Attribute) and call.func.attr=="write_text":
                    if not (isinstance(call.func.value,ast.Name) and call.func.value.id=="_target"
                            and target and len(call.args)==1 and isinstance(call.args[0],ast.Constant)
                            and isinstance(call.args[0].value,str) and target not in outputs):
                        raise ValueError("Unexpected module writer")
                    content = call.args[0].value.encode()
                    outputs[target]=content
                    target=None
    if len(outputs)!=17:
        raise ValueError("Unexpected extracted file count")
    for file,content in outputs.items():
        path=source_root/file
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(content)


if __name__ == "__main__":
    main()
