"""Check frozen input/output budgets with pinned tokenizers, before model inference."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scopelock.experiments.common import ModelTask, read_jsonl, sha256_file, write_json
from scopelock.experiments.editing import _prompt
from scopelock.pdg import extract_pdg


def audit(data: Path, config_path: Path, out: Path):
    from transformers import AutoTokenizer
    config = json.loads(config_path.read_text())
    tasks = read_jsonl(data / 'tasks.jsonl')
    reports = []
    for model in config['models']:
        tokenizer = AutoTokenizer.from_pretrained(model['id'], revision=model['tokenizer_revision'], trust_remote_code=False)
        count = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
        def rendered_count(text):
            rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False, add_generation_prompt=True)
            return count(rendered)
        rows = []
        for row in tasks:
            task = ModelTask.from_record(row)
            source_tokens = count(task.original_source)
            cap = min(max(config['min_full_tokens'], int(source_tokens * 1.5) + 128), config['max_total_new_tokens'])
            prompt = _prompt(task, 'Return ONLY the complete edited artifact, without explanations or Markdown fences.')
            full = rendered_count(prompt) + cap
            units = []
            for uid, unit in extract_pdg(task.original_source, task.domain).units.items():
                unit_tokens = count(unit.source_text)
                hole_cap = min(config['max_hole_tokens'], max(128, int(unit_tokens * 1.5) + 64))
                form = ('Return ONLY the complete updated unit ' + uid
                        + '. Do not emit other declarations, explanations or Markdown fences.\nUnit to replace:\n' + unit.source_text)
                units.append({'unit': uid, 'original_tokens': unit_tokens, 'requested_output_cap': hole_cap,
                              'input_plus_cap': rendered_count(_prompt(task, form)) + hole_cap})
            maximum = max([full] + [u['input_plus_cap'] for u in units])
            rows.append({'task_id': task.task_id, 'full_input_plus_cap': full, 'largest_hole_input_plus_cap': max(u['input_plus_cap'] for u in units),
                         'maximum_within_context': maximum <= config['max_context_tokens'],
                         'units_longer_than_cap': [u for u in units if u['original_tokens'] > u['requested_output_cap']]})
        reports.append({'model': model, 'tasks': len(rows), 'context_budget': config['max_context_tokens'],
                        'over_context_count': sum(not r['maximum_within_context'] for r in rows),
                        'units_longer_than_cap_count': sum(len(r['units_longer_than_cap']) for r in rows), 'rows': rows})
    result = {'evidence_kind': 'tokenizer_preflight_only', 'model_weights_loaded': False,
              'model_outputs_used': False, 'config_sha256': sha256_file(config_path),
              'tasks_sha256': sha256_file(data / 'tasks.jsonl'), 'models': reports,
              'limitation': 'Reference input lengths do not guarantee that edited output fits; caps and budget failures are logged during inference.'}
    write_json(out, result)
    print(json.dumps({m['model']['name']: {k: m[k] for k in ['tasks', 'over_context_count', 'units_longer_than_cap_count']} for m in reports}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/canitedit_primary'))
    parser.add_argument('--config', type=Path, default=Path('configs/canitedit_primary.json'))
    parser.add_argument('--out', type=Path, default=Path('results/validation/primary_token_budget.json'))
    args = parser.parse_args(); audit(args.data, args.config, args.out)
