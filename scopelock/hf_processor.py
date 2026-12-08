"""Hugging Face hole generation: legacy sanitization and an explicit V2 mask path.

The legacy helper remains for historical reproduction. V2 uses XGrammar logits
masks and strict assembly; neither path implements cross-hole KV cache reuse.
"""

from __future__ import annotations
from typing import Dict, List, Tuple
from .automaton import EditableHole, PushdownBoundaryAutomaton, PushdownSplicePlan, assemble_spliced_artifact


class ScopeLockBoundaryStopper:
    """Boundary inspection helper; not connected to generate's stopping criteria."""

    def __init__(self, domain: str, hole: EditableHole):
        self.automaton = PushdownBoundaryAutomaton(domain)
        self.hole = hole

    def should_stop(self, generated_hole_text: str) -> Tuple[bool, str]:
        anchor = self.hole.following_anchor_prefix.lstrip("\r\n ")
        if len(anchor) >= 8:
            anchor_head = anchor.splitlines()[0].strip()
            first_nl = generated_hole_text.find("\n")
            if len(anchor_head) >= 8 and first_nl != -1 and anchor_head in generated_hole_text[first_nl + 1 :]:
                bounded, _ = self.automaton.sanitize_and_bound_hole(generated_hole_text, self.hole)
                return True, bounded

        if self.automaton.domain in ("sql", "iac") and self.hole.unit_ids[0] != "final_select":
            opener = "(" if self.automaton.domain == "sql" else "{"
            if opener in generated_hole_text:
                bounded, ok = self.automaton.sanitize_and_bound_hole(generated_hole_text, self.hole)
                if ok and len(bounded.strip()) >= 12 and len(bounded) < len(generated_hole_text) + 2:
                    if generated_hole_text.rstrip().endswith(")" if opener == "(" else "}"):
                        return True, bounded
        return False, generated_hole_text


def run_hf_scopelock_edit(
    model: object,
    tokenizer: object,
    plan: PushdownSplicePlan,
    edit_instruction: str,
    max_new_tokens_per_hole: int = 192,
) -> Tuple[str, int]:
    """Generate units, then splice copied frozen spans. This is not a semantic guarantee."""
    import torch  # Imported lazily on GPU runtime (Colab Tesla T4 / CUDA / MPS)

    hole_outputs: Dict[int, str] = {}
    total_decoded_tokens = 0
    prefix_accumulator = ""

    for idx, hole in enumerate(plan.holes):
        prefix_accumulator += plan.frozen_spans[idx].verbatim_text
        next_frozen_preview = plan.frozen_spans[idx + 1].verbatim_text[:160]
        prompt = (
            f"### Engineering Edit Specification\n{edit_instruction}\n\n"
            f"### Locked Artifact Prefix (Immutable)\n{prefix_accumulator[-900:]}\n\n"
            f"### Target Unit to Rewrite ({', '.join(hole.unit_ids)})\n"
            f"Original unit:\n{hole.original_text}\n"
            f"Following locked boundary:\n{next_frozen_preview}\n\n"
            f"Emit ONLY the updated code for {', '.join(hole.unit_ids)}:\n"
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens_per_hole,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        total_decoded_tokens += int(gen_ids.shape[0])
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        # Strip markdown fences if model wrapped output
        lines = [ln for ln in raw_text.splitlines() if not ln.strip().startswith("```")]
        clean_text = "\n".join(lines).strip("\n") + "\n"
        stopper = ScopeLockBoundaryStopper(plan.domain, hole)
        _, bounded = stopper.should_stop(clean_text)
        hole_outputs[idx] = bounded
        prefix_accumulator += bounded

    final_artifact, _ = assemble_spliced_artifact(plan, hole_outputs, enforce_automaton=True)
    return final_artifact, total_decoded_tokens


def run_hf_scopelock_edit_v2(
    model: object,
    tokenizer: object,
    plan: PushdownSplicePlan,
    edit_instruction: str,
    max_new_tokens_per_hole: int = 256,
    constraints_by_unit: dict | None = None,
    grammar_only: bool = False,
    decoder=None,
) -> Tuple[str, list[dict]]:
    """Generate each authorized hole with an actual per-token vocabulary mask.

    This is batch-one greedy inference, not beam search. An unsupported grammar,
    incomplete capped output, or malformed unit raises instead of falling back.
    The independent artifact verifier must still check semantic contracts.
    """
    import torch
    from .automaton import assemble_strict_spliced_artifact, validate_splice_plan
    from .constrained_decoder import ConstrainedDecoder, grammar_for_hole

    validate_splice_plan(plan)
    if max_new_tokens_per_hole < 1:
        raise ValueError("A positive generation budget is required")
    constraints_by_unit = constraints_by_unit or {}
    authorized = {uid for hole in plan.holes for uid in hole.unit_ids}
    if set(constraints_by_unit) - authorized:
        raise ValueError("Decoding constraints refer to an unauthorized hole")
    decoder = decoder or ConstrainedDecoder(tokenizer, model.config.vocab_size)
    generations, records, prefix = {}, [], ""
    for index, hole in enumerate(plan.holes):
        prefix += plan.frozen_spans[index].verbatim_text
        constraints = constraints_by_unit.get(hole.unit_ids[0], {})
        spec = grammar_for_hole(hole.original_text, plan.domain, hole.unit_ids, constraints, grammar_only)
        prompt = ("Apply the engineering edit to exactly the named unit. Return source only, without fences. "
                  "For Python use four-space indentation and ordinary single-line expressions.\n"
                  f"Instruction: {edit_instruction}\n"
                  f"Immutable preceding source:\n{prefix}\n"
                  f"Original unit {hole.unit_ids[0]}:\n{hole.original_text}\n"
                  f"Explicit decoding obligations: {constraints}\n"
                  f"Following immutable source:\n{plan.frozen_spans[index + 1].verbatim_text}\n")
        rendered = (tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                     tokenize=False, add_generation_prompt=True) if tokenizer.chat_template else prompt)
        inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
        n_input = int(inputs["input_ids"].shape[1])
        processor = decoder.processor(spec, n_input)
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens_per_hole,
                                     do_sample=False, num_beams=1, num_return_sequences=1,
                                     eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id,
                                     forced_eos_token_id=None, min_new_tokens=0,
                                     logits_processor=[processor])
        ids = outputs[0, n_input:].tolist()
        evidence = processor.validate_completion(ids)
        generations[index] = evidence["text"]
        records.append({"unit_ids": list(hole.unit_ids), "prompt": prompt, "rendered_prompt": rendered,
                        "input_tokens": n_input, "output_token_ids": ids, "output_tokens": len(ids),
                        "raw_output": evidence["text"], "decoding": evidence})
        prefix += evidence["text"]
    return assemble_strict_spliced_artifact(plan, generations), records
