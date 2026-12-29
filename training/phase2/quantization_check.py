"""Existing INT8 PTQ compatibility metrics after FP32 research; no new quantizer."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch
from training.phase2.data import ROOT, load, sha
from training.phase2.evaluate import checkpoint
from training.phase2.train import tensors


def logsoftmax(x):
    x=x-np.max(x,axis=-1,keepdims=True)
    return x-np.log(np.exp(x).sum(axis=-1,keepdims=True))


def main():
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled=False
    spec=importlib.util.spec_from_file_location("zinn_reference",ROOT/"deps/zinn/tools/recurrent_reference.py")
    reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
    rows=load("test")[:32]
    samples,_=tensors(rows,dict(multi_turn=True,sequence_length=512,user_loss_weight=0))
    results=[]
    for h in (64,128,256):
        name=f"p2-gru{h}-n7901-s42"
        model,_=checkpoint(ROOT/"runs/phase2"/name/"best.pt")
        binary=ROOT/"models/phase2"/f"gru{h}-s42.zinn"
        fp,quant,targets=[],[],[]
        for x,y,mask in samples:
            with torch.no_grad():
                logits,_=model(x.unsqueeze(0))
            context=reference.NumpyContext(binary)
            q=np.array([context.step(token) for token in x.tolist()],dtype=np.float64)/4096
            active=mask.numpy()>0
            fp.extend(logits[0].numpy()[active]);quant.extend(q[active]);targets.extend(y.numpy()[active])
        fp,quant,targets=np.array(fp),np.array(quant),np.array(targets)
        lf,lq=logsoftmax(fp),logsoftmax(quant)
        i=np.arange(len(targets))
        report=dict(run=name,records=32,response_tokens=len(targets),fp32_ppl=float(np.exp(-lf[i,targets].mean())),
                    int8_ppl=float(np.exp(-lq[i,targets].mean())),top1_agreement=float((fp.argmax(-1)==quant.argmax(-1)).mean()),
                    mean_kl_fp32_to_int8=float((np.exp(lf)*(lf-lq)).sum(-1).mean()),file_bytes=binary.stat().st_size,sha256=sha(binary),
                    note="32-record numerical check, not a conversational quality claim; existing INT8 PTQ only")
        results.append(report)
        print(report,flush=True)
    (ROOT/"research/phase2/quantization.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":main()
