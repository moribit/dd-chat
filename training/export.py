"""Export the Zinn-owned ZNR1 inference profile, not legacy FP32 checkpoints."""
import argparse, json, struct
from pathlib import Path
import torch
from training.quantize import quantize
from training.tokenizer import VOCAB

def export(checkpoint,path):
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        obj=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if obj["config"]["architecture"]!="gru": raise ValueError("ZNR1 only supports GRU")
    state=obj["state"]; hidden=obj["config"]["hidden"]; payload=bytearray()
    for wk,bk in [("rnn.weight_ih_l0","rnn.bias_ih_l0"),("rnn.weight_hh_l0","rnn.bias_hh_l0"),("head.weight","head.bias")]:
        weight = state[wk]
        if wk == "rnn.weight_ih_l0" and "embedding.weight" in state:
            # W_ih @ Embedding[token] == (W_ih @ Embedding.T)[:, token].
            # Thus inference needs no new Zinn operation or format extension.
            weight = weight @ state["embedding.weight"].T
        q,s,b=quantize(weight,state[bk])
        for row,scale,bias in zip(q,s,b): payload.extend(struct.pack("<Ii",int(scale),int(bias))+row.tobytes())
    header=struct.pack("<4sHBBHHI16x",b"ZNR1",1,1,8,VOCAB,hidden,len(payload))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(header+payload)
    return obj
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkpoint");p.add_argument("output");a=p.parse_args()
    export(a.checkpoint,a.output);print(a.output,Path(a.output).stat().st_size,"bytes")
