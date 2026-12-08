"""Freeze only after an independent review of the same source and template."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scopelock_map.protocol import file_sha256, freeze_protocol, source_identity, write_json
from scopelock_map.real_benchmarks import load_generation_tasks


def main():
    template = json.loads((ROOT/"protocols/pilot_template.json").read_text())
    manifest = json.loads((ROOT/"protocols/public_data_manifest.json").read_text())
    tasks = load_generation_tasks(ROOT/"data/generation_tasks.jsonl", manifest)
    review_path = ROOT/"review/independent_review.json"
    review = json.loads(review_path.read_text())
    frozen = freeze_protocol(template, tasks, review, source_identity(ROOT), file_sha256(review_path))
    write_json(ROOT/"protocols/pilot_frozen.json", frozen)
    print(frozen["run_id"])


if __name__ == "__main__": main()
