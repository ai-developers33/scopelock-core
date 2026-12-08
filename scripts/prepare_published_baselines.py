#!/usr/bin/env python3
"""Pin and transparently adapt the official RepoGraph Agentless scaffold.

Upstream source stays outside this repository. No generation is performed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "published_baselines.json"
REVISION = "6c3977d87845993bf2c0359b4ac752278d7f3c45"
URL = "https://github.com/ozyyshr/RepoGraph.git"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_config(path: Path = CONFIG) -> dict:
    return json.loads(path.read_text())


def run(args, cwd=None, timeout=300):
    return subprocess.run(args, cwd=cwd, check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout).stdout.strip()


def source_identity(root: Path) -> dict:
    """Hash tracked source, including our explicit patch, independently of HEAD."""
    names = run(["git", "ls-files", "-z"], root).split("\x00")
    files = {}
    for name in names:
        if name:
            path = root / name
            data = b"symlink:" + str(path.readlink()).encode() if path.is_symlink() else path.read_bytes()
            files[name] = sha256(data)
    return {"files": files, "sha256": sha256(json.dumps(files, sort_keys=True).encode())}


def replace_exact(text: str, before: str, after: str, count: int = 1) -> str:
    if text.count(before) != count:
        raise ValueError(f"Upstream changed: expected {count} copies of {before[:70]!r}")
    return text.replace(before, after)


def replace_function(text: str, name: str, following: str, replacement: str) -> str:
    start = text.index(f"def {name}(")
    end = text.index(f"def {following}(", start)
    return text[:start] + replacement.rstrip() + "\n\n\n" + text[end:]


def adapted_sources(root: Path) -> dict[str, str]:
    """Small checked edits; the graph algorithm and prompts are not rewritten."""
    changes = {}
    path = "agentless/fl/localize.py"
    text = (root / path).read_text()
    changes[path] = replace_exact(text, "        if count <= 54:\n            count += 1\n            continue\n\n", "")

    path = "agentless/fl/FL.py"
    text = (root / path).read_text()
    text = "import os\n" + text
    text = replace_exact(text, 'model="gpt-4o-2024-05-13",',
                         'model=os.environ["SCOPELOCK_BASELINE_MODEL"],', 4)
    text = text.replace("128000", '(int(os.environ["SCOPELOCK_CONTEXT_TOKENS"]) - 1024)')
    changes[path] = text

    path = "agentless/repair/repair.py"
    text = (root / path).read_text()
    text = replace_exact(text,
        '"--model", type=str, default="gpt-4o-2024-05-13", choices=["gpt-4o-2024-05-13"]',
        '"--model", type=str, default=os.environ["SCOPELOCK_BASELINE_MODEL"]')
    changes[path] = text.replace("128000", '(int(os.environ["SCOPELOCK_CONTEXT_TOKENS"]) - 1024)')

    path = "agentless/util/api_requests.py"
    text = (root / path).read_text()
    text = replace_exact(text, "client = openai.OpenAI()", "# Local bounded transport is injected by the adapter worker; no remote client.")
    text = replace_function(text, "num_tokens_from_messages", "create_chatgpt_config", '''def num_tokens_from_messages(message, model=None):
    from scopelock_published_adapter import count_prompt_tokens
    return count_prompt_tokens(message)
''')
    text = replace_function(text, "request_chatgpt_engine", "create_anthropic_config", '''def request_chatgpt_engine(config):
    from scopelock_published_adapter import request_chatgpt_engine as local_request
    return local_request(config)
''')
    changes[path] = text

    path = "agentless/get_repo_structure/get_repo_structure.py"
    text = (root / path).read_text()
    text = replace_exact(text, "# from code_graph import RepoMap", "from construct_graph import CodeGraph")
    text = replace_exact(text, "repo_map = RepoMap(", "repo_map = CodeGraph(")
    text = replace_exact(text, "repo_map.get_repo_map([], fnames)", "repo_map.get_code_graph(fnames)")
    # The released CodeGraph returns dictionaries, not the older Tag namedtuple.
    for field in ("fname", "rel_fname", "line", "name", "kind", "category", "info"):
        text = text.replace(f"tag.{field}", f'tag["{field}"]')
    changes[path] = text

    path = "repograph/construct_graph.py"
    text = (root / path).read_text()
    text = replace_exact(text, "tags = self.get_tag_files(other_files, mentioned_fnames)",
        "tags = [tag._asdict() if hasattr(tag, '_asdict') else tag\n"
        "                for tag in self.get_tag_files(other_files, mentioned_fnames)]")
    changes[path] = text
    return changes


def verify_prepared(work_dir: Path) -> tuple[Path, dict]:
    root = work_dir / "repograph"
    provenance_path = work_dir / "source_provenance.json"
    provenance = json.loads(provenance_path.read_text())
    if run(["git", "rev-parse", "HEAD"], root) != REVISION:
        raise ValueError("RepoGraph HEAD differs from the audited revision")
    if source_identity(root)["sha256"] != provenance["adapted_source"]["sha256"]:
        raise ValueError("Prepared upstream source changed after provenance was recorded")
    if provenance["adapter_sha256"] != sha256(Path(__file__).read_bytes()):
        raise ValueError("Preparation script changed; prepare a fresh baseline work directory")
    if provenance["config_sha256"] != sha256(CONFIG.read_bytes()):
        raise ValueError("Baseline configuration changed; prepare a fresh work directory")
    return root, provenance


def prepare(work_dir: Path, install: bool = False) -> dict:
    work_dir = work_dir.resolve()
    if work_dir == ROOT or ROOT in work_dir.parents:
        raise ValueError("Upstream checkout and environments must be outside the ScopeLock repository")
    work_dir.mkdir(parents=True, exist_ok=True)
    root = work_dir / "repograph"
    provenance_path = work_dir / "source_provenance.json"
    if provenance_path.exists():
        _, provenance = verify_prepared(work_dir)
    else:
        if not root.exists():
            run(["git", "clone", "--filter=blob:none", "--no-checkout", URL, str(root)])
        if run(["git", "status", "--porcelain"], root):
            raise ValueError("Refusing to overwrite an existing modified upstream checkout")
        run(["git", "checkout", "--detach", REVISION], root)
        original = source_identity(root)
        config = read_config()
        for name, expected in config["audited_files"].items():
            if original["files"].get(name) != expected:
                raise ValueError(f"Unexpected upstream contents: {name}")
        for name, text in adapted_sources(root).items():
            (root / name).write_text(text)
        diff = run(["git", "diff", "--no-ext-diff"], root)
        (work_dir / "adaptation.patch").write_text(diff + "\n")
        provenance = {
            "upstream_url": URL, "upstream_commit": REVISION,
            "upstream_license": "Apache-2.0 (root); preserve reused-source notices",
            "original_source": original, "adapted_source": source_identity(root),
            "adapter_sha256": sha256(Path(__file__).read_bytes()),
            "patch_sha256": sha256((work_dir / "adaptation.patch").read_bytes()),
            "config_sha256": sha256(CONFIG.read_bytes()),
            "status": "SOURCE_PREPARED_NOT_EXPERIMENTALLY_REPRODUCED",
            "adaptations": config["adaptations"],
        }
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    if install:
        venv = work_dir / "venv"
        if not (venv / "bin" / "python").exists():
            run([sys.executable, "-m", "venv", str(venv)])
        python = venv / "bin" / "python"
        run([str(python), "-m", "pip", "install", *read_config()["dependencies"]], timeout=900)
        freeze = run([str(python), "-m", "pip", "freeze", "--all"])
        (work_dir / "environment.lock").write_text(freeze + "\n")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--install", action="store_true", help="Install pinned direct dependencies in an isolated venv")
    args = parser.parse_args()
    provenance = prepare(args.work_dir, args.install)
    print(json.dumps({"upstream": provenance["upstream_commit"],
                      "adapted_sha256": provenance["adapted_source"]["sha256"],
                      "provenance": str(args.work_dir.resolve() / "source_provenance.json")}))


if __name__ == "__main__":
    main()
