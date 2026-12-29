"""Evaluate legacy FP32 models on the same Phase 2 teacher-forced test corpus."""
import json
import math
import torch
from training.phase2.data import ROOT, load
from training.phase2.evaluate import checkpoint
from training.phase2.train import tensors, evaluate

def main():
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    config = dict(multi_turn=True, sequence_length=256, user_loss_weight=0)
    samples, truncated = tensors(load("test")[:256], config)
    for h in (32,64,128):
        model,_ = checkpoint(ROOT/"runs"/f"gru{h}"/"best.pt")
        ce = evaluate(model,samples,"cpu")
        path=ROOT/"research/phase2/results"/f"baseline-gru{h}"/"common-test.json"
        report=dict(response_ce=ce,response_ppl=math.exp(ce),test_records=256,sequences_truncated=truncated,
                    note="Original models trained on pilot; original quality probes may overlap pilot training. New corpus is distinct.")
        path.write_text(json.dumps(report,indent=2)+"\n")
        print(h,report,flush=True)
if __name__=="__main__":main()
