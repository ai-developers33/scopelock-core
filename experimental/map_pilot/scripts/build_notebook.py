"""Build the reviewed, self-contained Colab pilot from the frozen source tree."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scopelock_map.pilot import load_inputs
from scopelock_map.protocol import source_identity


def cell(kind, source):
    value = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code": value.update(execution_count=None, outputs=[])
    return value


def build(output):
    protocol, tasks = load_inputs(ROOT)
    identity = source_identity(ROOT)
    paths = [*identity["files"], "protocols/pilot_template.json", "protocols/pilot_frozen.json",
             "protocols/public_data_manifest.json", "review/independent_review.json", "data/generation_tasks.jsonl",
             "LICENSE", "THIRD_PARTY_NOTICES.md"]
    # No reference answers/test harnesses enter the GPU notebook payload.
    payload = {name: (ROOT/name).read_text(encoding="utf-8") for name in sorted(paths)}
    hashes = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in payload.items()}
    digest = identity["source_sha256"]
    setup = (
        "from pathlib import Path\nimport hashlib, json, os, subprocess, sys\n"
        f"WORK = Path('/content/scopelock_reviewed_pilot_{digest[:12]}')\n"
        f"FILES = {repr(payload)}\nHASHES = {repr(hashes)}\n"
        "for name, text in FILES.items():\n"
        "    path = WORK / name\n"
        "    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:\n"
        "        raise RuntimeError('Existing work directory differs; use a fresh runtime')\n"
        "    path.parent.mkdir(parents=True, exist_ok=True)\n"
        "    path.write_text(text, encoding='utf-8', newline='')\n"
        "    assert hashlib.sha256(path.read_bytes()).hexdigest() == HASHES[name]\n"
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(WORK/'requirements.lock')], check=True)\n"
        "os.environ['PYTHONPATH'] = str(WORK)\n"
        "print('Installed pinned direct dependencies. Full resolved versions will be saved with the run.')\n"
    )
    preflight = (
        "# Download tokenizer/config only; no model weights or code execution from the Hub.\n"
        "from huggingface_hub import snapshot_download\n"
        f"snapshot_download({protocol['model']['id']!r}, revision={protocol['model']['tokenizer_revision']!r},\n"
        "    allow_patterns=['config.json', 'tokenizer*', 'vocab.json', 'merges.txt', 'special_tokens_map.json', 'added_tokens.json', 'chat_template.jinja'])\n"
        "env = dict(os.environ, PYTHONPATH=str(WORK), PYTHONDONTWRITEBYTECODE='1',\n"
        "           SCOPELOCK_TOKENIZER_TESTS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')\n"
        "check = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(WORK/'tests'), '-v'],\n"
        "    cwd=WORK, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)\n"
        "(WORK/'preflight_tests.log').write_text(check.stdout, encoding='utf-8')\n"
        "print(check.stdout)\n"
        "if check.returncode or 'skipped=' in check.stdout:\n"
        "    raise RuntimeError('All required checks must execute and pass before inference')\n"
        "subprocess.run([sys.executable, '-m', 'scopelock_map.pilot', '--root', str(WORK), '--validate-only'],\n"
        "    cwd=WORK, env=dict(os.environ, PYTHONPATH=str(WORK)), check=True)\n"
        "PREFLIGHT_PASSED = True\n"
    )
    inference = (
        "# Only the reviewed 24-cell development pilot is supported.\n"
        "# This runs GPU generation and static analysis, never generated Python.\n"
        "if globals().get('PREFLIGHT_PASSED') is not True:\n"
        "    raise RuntimeError('Run and pass the preflight cell first')\n"
        "RESULTS = WORK/'generation_results'\n"
        "subprocess.run([sys.executable, '-m', 'scopelock_map.pilot', '--root', str(WORK), '--output', str(RESULTS)],\n"
        "    cwd=WORK, env=dict(os.environ, PYTHONPATH=str(WORK)), check=True)\n"
        "for summary in RESULTS.glob('*/generation_summary.json'):\n"
        "    print(summary.read_text())\n"
    )
    export = (
        "# Export evidence even when a previous inference cell stopped early.\n"
        "import zipfile\n"
        "archive = Path('/content/ScopeLock_MAP_Reviewed_Pilot_Evidence.zip')\n"
        "with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:\n"
        "    for folder in ['generation_results', 'protocols', 'review']:\n"
        "        for path in sorted((WORK/folder).rglob('*')):\n"
        "            if path.is_file(): z.write(path, path.relative_to(WORK).as_posix())\n"
        "    if (WORK/'preflight_tests.log').exists(): z.write(WORK/'preflight_tests.log', 'preflight_tests.log')\n"
        "print('Archive SHA256:', hashlib.sha256(archive.read_bytes()).hexdigest())\n"
        "print('Functional benchmark results remain NOT_RUN_REQUIRES_SANDBOX; no Pass@1 is reported.')\n"
        "from google.colab import files\nfiles.download(str(archive))\n"
    )
    cells = [
        cell("markdown", "# ScopeLock: Reviewed Likelihood-Localization Pilot\n\n"
             "This is a development generation pilot, not a publication-ready campaign or a proof of globally optimal edits. "
             "It repairs the uploaded MAP notebook's implementation and claim boundaries. The likelihood selector is a heuristic. "
             "XGrammar enforces JSON syntax and fixed patch keys during decoding; Python syntax and structural boundaries are checked afterward. "
             "Static analysis does not prove semantic preservation.\n\n"
             "Select **Runtime → Change runtime type → T4 GPU**, then **Run all**. The preflight blocks inference if code, protocol, "
             "dataset bytes, required tests or analyzer controls disagree. No Drive mount, API key, model training, or candidate-code execution is used.\n\n"
             f"**Frozen plan:** {len(tasks)} distinct public development inputs × one Qwen2.5-Coder-3B-Instruct revision × four methods = 24 planned workflow cells. "
             "Abstentions and failures remain in the denominator. Every generated artifact and available raw token trace is saved. "
             "Full comparative evaluation remains disabled.\n\n"
             "**Current evidence:** this notebook contains no completed GPU results. Functional correctness/Pass@1 remain unmeasured until a separately reviewed, isolated benchmark evaluator is run.\n"),
        cell("code", setup),
        cell("markdown", "## Required CPU/tokenizer preflight\n\nThese are mechanism tests with authored fixtures and synthetic logits, not benchmark success results. "
             "The real pinned tokenizer and XGrammar masks are exercised without downloading model weights.\n"),
        cell("code", preflight),
        cell("markdown", "## GPU pilot\n\nAll arms receive the same 1,024-token, one-generation budget and 8,192-token context cap. "
             "The generation deadline is checked between model steps; it is not an external hard wall-time watchdog. "
             "Static analysis and likelihood prefilling have separately reported costs; model-loading time is not benchmarked. A run uses one owned model instance.\n"),
        cell("code", inference),
        cell("markdown", "## Export and interpretation\n\nDownload the archive before ending the runtime. No personal Drive files are mounted. "
             "Inspect terminal statuses and raw artifacts before treating any count as evidence. Static acceptance is not task correctness. "
             "Do not tune on these six groups and then reuse them as final evaluation data. The public preparation manifest reserves all matching instruction views for development.\n"),
        cell("code", export),
    ]
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "colab": {"name": "ScopeLock_MAP_Reviewed_Pilot_Colab_T4.ipynb", "provenance": []},
        "accelerator": "GPU", "scopelock": {"source_sha256": digest, "protocol_sha256": protocol["protocol_sha256"],
                                                  "status": "PREPARED_NOT_GPU_EXECUTED", "main_campaign_enabled": False}},
        "cells": cells}
    for number, item in enumerate(cells): item["id"] = f"scopelock-reviewed-{number:02d}"
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
