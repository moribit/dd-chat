import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from training.tokenizer import VOCAB, PAD
from training.architectures.recurrent import LanguageModel
from training.phase2.data import ROOT, canonical, concepts, grams, load, key
from training.phase2.train import tensors, batch


class Phase2Tests(unittest.TestCase):
    def test_frozen_suite_and_baseline_files(self):
        manifest = json.loads((ROOT/"research/phase2/baseline.json").read_text())
        suite = ROOT/"research/phase2/evaluation-set.json"
        self.assertEqual(hashlib.sha256(suite.read_bytes()).hexdigest(), manifest["evaluation_set_sha256"])
        for path, expected in manifest["models"].items():
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(), expected)

    def test_normalization_and_operational_categories(self):
        self.assertEqual(canonical("I ’ m fine , how are you ?"), "I'M FINE, HOW ARE YOU?")
        self.assertIn("greeting", concepts("HELLO"))
        self.assertIn("weather", concepts("RAINY DAYS"))
        self.assertEqual(concepts("MY TRAIN IS LATE."), [])
        self.assertEqual(grams("ONE TWO THREE FOUR"), {("ONE","TWO","THREE"),("TWO","THREE","FOUR")})

    def test_assistant_mask_single_view_and_tail_alignment(self):
        rows = [{"turns":[{"role":"user","text":"A"},{"role":"assistant","text":"B"},
                          {"role":"user","text":"C"},{"role":"assistant","text":"D"}]}]
        cfg = dict(multi_turn=True, user_loss_weight=0, sequence_length=256)
        full, _ = tensors(rows, cfg)
        self.assertEqual(float(full[0][2].sum()), 4.0) # B, TURN_END, D, TURN_END
        matched, _ = tensors(rows, dict(cfg, last_response_only=True))
        self.assertEqual(float(matched[0][2].sum()), 2.0)
        single, _ = tensors(rows, dict(cfg, multi_turn=False))
        self.assertEqual(float(single[0][2].sum()), 2.0)
        tail, truncated = tensors(rows, dict(cfg, sequence_length=5))
        self.assertEqual(truncated, 1)
        self.assertTrue(torch.equal(tail[0][0], full[0][0][-5:]))
        self.assertTrue(torch.equal(tail[0][2], full[0][2][-5:]))
        x, y, w = batch([full[0], single[0]], [0,1], "cpu")
        self.assertTrue(torch.all(w[1,len(single[0][0]):] == 0))

    def test_embedding_fold_float_and_export_compatibility(self):
        from training.export import export
        torch.manual_seed(42)
        torch.set_num_threads(1)
        torch.backends.mkldnn.enabled = False
        embedded = LanguageModel(4, embedding=8, dropout=.2).eval()
        folded = LanguageModel(4).eval()
        state = {k:v.clone() for k,v in embedded.state_dict().items() if k != "embedding.weight"}
        state["rnn.weight_ih_l0"] = state["rnn.weight_ih_l0"] @ embedded.embedding.weight.T
        folded.load_state_dict(state)
        tokens = torch.tensor([[1,4,7,20,6,5,12]])
        with torch.no_grad():
            a,_ = embedded(tokens)
            b,_ = folded(tokens)
        self.assertTrue(torch.allclose(a,b,rtol=1e-5,atol=1e-6))
        with tempfile.TemporaryDirectory() as temp:
            checkpoint, output = Path(temp)/"best.pt", Path(temp)/"model.zinn"
            torch.save(dict(config=dict(architecture="gru",hidden=4), state=embedded.state_dict()),checkpoint)
            export(checkpoint,output)
            spec=importlib.util.spec_from_file_location("ref", ROOT/"deps/zinn/tools/recurrent_reference.py")
            ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
            context=ref.Context(output)
            self.assertEqual(context.v,VOCAB)
            self.assertEqual(len(context.step(1)),VOCAB)

    @unittest.skipUnless((ROOT/"datasets/phase2/train.jsonl").exists(), "regenerable research corpus not downloaded")
    def test_corpus_category_and_exact_split_isolation(self):
        seen = set()
        for split in ("train","validation","test"):
            rows=load(split)
            for row in rows:
                self.assertFalse(concepts(" ".join(t["text"] for t in row["turns"])))
                self.assertNotIn(key(row),seen)
                seen.add(key(row))
                self.assertTrue(all(0 < len(t["text"]) <= 128 for t in row["turns"]))
        first=load("train",1000)
        self.assertEqual([r["id"] for r in first], json.loads((ROOT/"datasets/phase2/subset-1000-ids.json").read_text()))


if __name__ == "__main__":
    unittest.main()
