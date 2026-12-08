"""Negative controls for input attribution and the development attempt ledger."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from scopelock.development_protocol import (DATASET_FILES, canonical, expected_jobs, make_manifest,
                                            sha, validate_manifest)
from scopelock.development_run import ledger, save_attempt, write_json

ROOT = Path(__file__).resolve().parents[1]


class DevelopmentReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = ROOT / "results/provenance_http"
        cls.manifest = make_manifest({n:base/("datasets_"+n.replace("/","__")+"_parquet.body") for n in DATASET_FILES})

    def test_mutable_manifest_cannot_replace_an_instruction(self):
        modified = copy.deepcopy(self.manifest)
        modified["tasks"][0]["instruction"] = "A different instruction"
        modified["digest"] = sha(canonical({k:v for k,v in modified.items() if k != "digest"}))
        with self.assertRaisesRegex(ValueError,"pinned input"):
            validate_manifest(modified)

    def test_prepared_grid_has_no_oracle_fields(self):
        validate_manifest(self.manifest)
        self.assertEqual(len(expected_jobs(self.manifest)), 36)
        self.assertEqual({r["split"] for r in self.manifest["tasks"]}, {"dev"})
        for r in self.manifest["tasks"]:
            self.assertEqual(set(r), {"source","instruction","dataset","id","group","split"})

    def test_interrupted_attempt_is_retained_and_cannot_change_split(self):
        with tempfile.TemporaryDirectory() as d:
            directory=Path(d)
            key,(model,t,arm)=next(iter(expected_jobs(self.manifest).items()))
            revision=self.manifest["models"][model]
            runtime={"fixture":"unit test"}
            write_json(directory/"runtime.json",runtime)
            row={"job_key":key,"model_id":model,"revision":revision,"arm":arm,"dataset":t["dataset"],
                 "task_id":t["id"],"group":t["group"],"split":"dev","manifest_digest":self.manifest["digest"],
                 "runtime_sha256":sha(canonical(runtime)),"evidence":{"status":"interrupted","source":None}}
            save_attempt(directory,row)
            self.assertEqual(ledger(directory,self.manifest)[key]["evidence"]["status"],"interrupted")
            row["split"]="eval"
            save_attempt(directory,row)
            with self.assertRaisesRegex(ValueError,"split or group"):
                ledger(directory,self.manifest)


if __name__ == "__main__":
    unittest.main()
