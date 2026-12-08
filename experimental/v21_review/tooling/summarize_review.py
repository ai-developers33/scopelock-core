"""Index test logs, public development observations and code identities."""
import hashlib
import importlib.metadata as md
import json
import platform
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/revised"
notes={
4:"Legacy case expects a candidate-specific signature mismatch to widen the region and yield task certification. The revised loop retries or abstains under external authority.",
5:"Legacy tokenizer mock supplies no validated model-output vocabulary. The revised callback declines this context.",
6:"Legacy positive certificate lacks independent authorization and a task oracle.",
7:"Legacy scale fixture asserts success for every size without an executable task oracle. Revised timings are mechanism measurements.",
8:"Legacy connected-caller example expects whole-task certification under a caller annotation and no independent task policy.",
9:"Legacy SQL example drops an explicitly mandatory seed. Revised optimization preserves all mandatory seeds or reports infeasibility.",
10:"Legacy tokenizer mock and approximate header parser lack the actual model vocabulary required for a sound mask.",
11:"Open caller inputs exceed the narrowed runtime sort model. Some concrete negative fixtures now produce UNKNOWN.",
12:"Some helper changes behind open caller inputs now produce UNKNOWN. Witness coverage is reduced.",
13:"An open caller annotation alone no longer establishes the actual runtime type and argument domain assumed by a preservation proof.",
14:"The legacy suite requires an executable counterexample for an unsupported dynamic effect. Revised fragment checks can abstain.",
15:"The positive legacy certificate lacks an independently supplied trusted policy, oracle or verified producer observation.",
16:"Legacy expects the absence of a deliverable to pass the task certificate verifier. Revised verification reports failure to certify a delivered edit.",
17:"The old SQL alternative drops a mandatory seed. It cannot satisfy the stated optimization under strict seed inclusion.",
18:"The dummy-engine benchmark does not provide the common external policy required for fair cross-method scoring.",
20:"A function annotation on a caller input no longer licenses a universal integer proof without a restricted runtime domain.",
}

def h(b): return hashlib.sha256(b).hexdigest()


def suite(path):
    text=path.read_text()
    match=re.search(r"Ran (\d+) tests? in ([0-9.]+)s",text)
    if not match: raise ValueError(f"Test suite did not finish: {path}")
    return {"count":int(match[1]),"seconds":float(match[2]),"all_passed":bool(re.search(r"^OK$",text,re.M)),
            "log":str(path.relative_to(ROOT)),"sha256":h(path.read_bytes())}


def main():
    compat=OUT/"original-suite-compatibility.log"
    failures={int(n):kind for kind,n in re.findall(r"^(ERROR|FAIL): test_(\d+)_",compat.read_text(),re.M)}
    data={"run":suite(compat),"passed":20-len(failures),"assertion_failures":sum(v=="FAIL" for v in failures.values()),
          "errors":sum(v=="ERROR" for v in failures.values()),
          "tests":[{"number":n,"result":failures.get(n,"PASS"),"interpretation":notes.get(n,"Original assertion passed.")} for n in range(1,21)]}
    (OUT/"compatibility.json").write_text(json.dumps(data,indent=2)+"\n")
    src=ROOT/"revised/scopelock"
    files={p.name:h(p.read_bytes()) for p in sorted(src.glob("*.py"))}
    source_hash=h(json.dumps(files,sort_keys=True,separators=(",",":")).encode())
    calibration=json.loads((OUT/"public_dev_calibration.json").read_text())
    manifest=json.loads((OUT/"enrollment.json").read_text())
    import torch
    summary={"schema":"scopelock.v2.1.review.v1","uploaded_sha256":json.loads((ROOT/"results/extraction.json").read_text())["notebook_sha256"],
             "code_sha256":source_hash,"source_modules":files,"original_supplied_suite":suite(ROOT/"results/original/cell7.log"),
             "revised_regression_suite":suite(OUT/"revised-regressions.log"),"original_suite_on_revised":data["run"]|{"passed":data["passed"]},
             "public_oracle_calibration":{"dev_tasks":calibration["tasks"],"reference_passed":calibration["reference_passed"],"unchanged_passed":calibration["unchanged_passed"]},
             "development_diagnostic":{"unique_development_tasks":6,"assigned_jobs":36,"pretrained_gpu_attempts":0},
             "runtime":{"python":platform.python_version(),"packages":{name:md.version(name) for name in ("z3-solver","scipy","numpy","torch","transformers","xgrammar","pyarrow","huggingface-hub")},
                        "cuda_available":torch.cuda.is_available(),"cuda_device_count":torch.cuda.device_count()},
             "interpretation":"Mechanism and development-oracle checks only. No task-model outcomes from a pretrained GPU run in this revision."}
    # The enrollment includes nominal held-out tasks. It is a static candidate pool.
    counts = {row["split"]:row["tasks"] for row in manifest["counts"] if row["kind"]=="public"}
    summary["public_candidate_pool"]={"prepared":sum(counts.values()),"dev":counts["dev"],"heldout_candidates":counts["eval"],"static_inventory_file":"results/revised/enrollment.json"}
    (OUT/"review_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(source_hash)


if __name__=="__main__":
    main()
