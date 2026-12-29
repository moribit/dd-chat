import importlib.util, json, struct, unittest
from pathlib import Path
import numpy as np
from training.dataset import load,ROOT
from training.tokenizer import *
class DataTests(unittest.TestCase):
    def test_group_and_normalized_sequence_isolation(self):
        splits=load();groups=[{r["group"] for r in rows} for rows in splits.values()]
        for i,a in enumerate(groups):
            for j,b in enumerate(groups):
                if i!=j:self.assertFalse(a&b)
        sequences=[{tuple(conversation(r["turns"])) for r in rows} for rows in splits.values()]
        for i,a in enumerate(sequences):
            for j,b in enumerate(sequences):
                if i!=j:self.assertFalse(a&b)
    def test_tokenizer(self):
        self.assertEqual(decode(encode("  Hello\t world!  ")),"HELLO WORLD!")
        self.assertEqual(encode("猫é"),[UNK,UNK]);self.assertEqual(encode(" \r\n"),[])
        with self.assertRaises(ValueError):encode("A"*129)
        self.assertEqual(VOCAB,49)
    def test_scalar_and_numpy_oracle(self):
        spec=importlib.util.spec_from_file_location("ref",ROOT/"deps/zinn/tools/recurrent_reference.py")
        ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
        for path in [ROOT/"src/test_model.zinn"]+[ROOT/"models"/f"gru{h}.zinn" for h in (32,64,128)]:
            a,b=ref.Context(path),ref.NumpyContext(path)
            for i in range(8):
                self.assertEqual(a.step(i*17%a.v),b.step(i*17%b.v))
                self.assertEqual(list(a.state),list(b.state))
class ModelTests(unittest.TestCase):
    def test_pytorch_gru_reset_after_equations(self):
        import torch
        from training.architectures.recurrent import LanguageModel
        torch.manual_seed(42);torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
        m=LanguageModel(4).double();state=torch.randn(1,1,4,dtype=torch.double);token=torch.tensor([[9]])
        # Use nn.GRU directly because LanguageModel.forward intentionally makes FP32 one-hot.
        x=torch.nn.functional.one_hot(token,VOCAB).double()
        _,new=m.rnn(x,state)
        gi=(x[0,0]@m.rnn.weight_ih_l0.T+m.rnn.bias_ih_l0).chunk(3)
        gh=(state[0,0]@m.rnn.weight_hh_l0.T+m.rnn.bias_hh_l0).chunk(3)
        r=torch.sigmoid(gi[0]+gh[0]);z=torch.sigmoid(gi[1]+gh[1]);n=torch.tanh(gi[2]+r*gh[2])
        self.assertTrue(torch.allclose(new[0,0],(1-z)*n+z*state[0,0],atol=1e-12,rtol=1e-12))
    def test_quantization_rounding(self):
        from training.quantize import round_away,quantize
        import torch
        np.testing.assert_array_equal(round_away(np.array([-1.5,-.5,.5,1.5])),[-2,-1,1,2])
        q,s,b=quantize(torch.zeros(2,4),torch.zeros(2))
        self.assertTrue(np.all(q==0));self.assertTrue(np.all(s>0));self.assertTrue(np.all(b==0))
if __name__=="__main__":unittest.main()
