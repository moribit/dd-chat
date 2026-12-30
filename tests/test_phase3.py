import hashlib
import json
from pathlib import Path
import unittest
import torch
from training.architectures.recurrent import LanguageModel
from training.phase3.model import create,encode,decode
from training.phase3.train import batch
from training.phase2.data import ROOT


class ConditionalTests(unittest.TestCase):
    def test_frozen_suites(self):
        frozen=json.loads((ROOT/"research/phase3/frozen.json").read_text())
        for key,path in [("old_suite_sha256","research/phase2/evaluation-set.json"),("supplementary_suite_sha256","research/phase3/in-domain-set.json")]:
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),frozen[key])

    def test_warm_start_context_zero_matches_original(self):
        torch.manual_seed(42);torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
        old=LanguageModel(8).eval()
        prototype=create(dict(architecture="context_gru",hidden=8),dict(state=old.state_dict())).eval()
        rows=[dict(history=[],prompt="CAN YOU HELP?",reply="I CAN TRY."),dict(history=[],prompt="WHY?",reply="I DO NOT KNOW.")]
        prefix,lengths,x,y,mask=batch(rows,[0])
        with torch.no_grad():
            original_context=encode(old,prefix,lengths)
            new_context=encode(prototype,prefix,lengths)
            a,_=decode(old,x,original_context)
            b,_=decode(prototype,x,new_context)
        self.assertTrue(torch.allclose(original_context,new_context,atol=1e-6))
        self.assertTrue(torch.allclose(a,b,atol=1e-6,rtol=1e-5))

    def test_negative_candidates_change_context_only(self):
        rows=[dict(history=[],prompt="WHY?",reply="I DO NOT KNOW."),dict(history=[],prompt="IS IT READY?",reply="NOT YET.")]
        prefix,lengths,x,y,mask=batch(rows,[0,1])
        self.assertTrue(torch.equal(x[:2],x[2:]))
        self.assertTrue(torch.equal(y[:2],y[2:]))
        self.assertTrue(torch.equal(mask[:2],mask[2:]))
        self.assertFalse(torch.equal(prefix[0],prefix[2]))
        self.assertGreater(float(mask.sum()),0)

    def test_unconditional_retrieval_does_not_win_ties(self):
        from training.phase3.audit import audit
        model=LanguageModel(4).eval()
        for parameter in model.parameters():parameter.data.zero_()
        rows=[dict(history=[],prompt="WHY?",reply="I DO NOT KNOW."),dict(history=[],prompt="IS IT READY?",reply="NOT YET.")]
        result=audit(model,rows)
        self.assertAlmostEqual(result["tie_adjusted_candidate_accuracy"],.5)
        self.assertEqual(result["tied_examples"],2)

    def test_grounding_families_and_balanced_tests(self):
        source=[json.loads(line) for line in (ROOT/"datasets/phase3/grounded-cc0.jsonl").read_text().splitlines()]
        splits=json.loads((ROOT/"datasets/phase3/grounded-splits.json").read_text())
        groups={s:{r["group"] for r in source if r["id"] in ids} for s,ids in splits.items()}
        self.assertFalse(groups["train"]&groups["test"])
        self.assertFalse(groups["validation"]&groups["test"])
        self.assertEqual(len(source),96)
        cases=json.loads((ROOT/"research/phase3/grounded-counterfactual-set.json").read_text())["items"]
        self.assertEqual({r["pair"] for r in cases},groups["test"])
        self.assertEqual(sum(r["expected_first_word"]=="YES" for r in cases),3)
        self.assertEqual(sum(r["expected_first_word"]=="NO" for r in cases),3)


if __name__=="__main__":unittest.main()
