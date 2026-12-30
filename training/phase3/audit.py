"""Token-weighted likelihood and tie-safe retrieval audit, separate from selection logs."""
import json
import math
import torch
from training.phase2.data import ROOT
from training.phase3.data import load
from training.phase3.evaluate import checkpoint
from training.phase3.model import encode,decode
from training.phase3.train import batch


def audit(model,rows):
    total=count=0;accuracy=examples=ties=0
    with torch.no_grad():
        for start in range(0,len(rows),32):
            part=rows[start:start+32];n=len(part)
            offsets=[0]+[i for i in (1,7) if i<n]
            prefix,lengths,x,y,mask=batch(part,offsets)
            logits,_=decode(model,x,encode(model,prefix,lengths))
            ce=torch.nn.functional.cross_entropy(logits.transpose(1,2),y,reduction="none")
            sums=(ce*mask).sum(1);counts=mask.sum(1)
            total+=float(sums[:n].sum());count+=int(counts[:n].sum())
            score=-(sums/counts).reshape(len(offsets),n).T
            best=score.max(1,keepdim=True).values
            maxima=(score-best).abs()<1e-7
            credit=maxima[:,0].float()/maxima.sum(1)
            accuracy+=float(credit.sum());examples+=n;ties+=int((maxima.sum(1)>1).sum())
    return dict(response_tokens=count,response_ce=total/count,response_ppl=math.exp(total/count),
                tie_adjusted_candidate_accuracy=accuracy/examples,tied_examples=ties,records=examples)


def main():
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    summaries=[]
    for folder in sorted((ROOT/"research/phase3/results").iterdir()):
        if not (folder/"generations.jsonl").exists():continue
        name=folder.name
        path=ROOT/"runs/phase2"/f"p2-gru128-n7901-s{name.removeprefix('baseline-s')}"/"best.pt" if name.startswith("baseline-s") else ROOT/"runs/phase3"/name/"best.pt"
        model,obj=checkpoint(path)
        result=audit(model,load("test"));result["run"]=name
        result["note"]="Final per-token PPL; training selection logs used batch-weighted CE. Exact retrieval ties receive fractional credit, not argmax-position credit."
        if obj["config"].get("freeze_decoder",False):
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):old=torch.load(ROOT/obj["config"]["pretrained"],weights_only=True)
            state=obj["state"];source=old["state"]
            ok=torch.equal(state["decoder.weight_ih_l0"][:,:49],source["rnn.weight_ih_l0"])
            for suffix in ("weight_hh_l0","bias_ih_l0","bias_hh_l0"):
                ok=ok and torch.equal(state["decoder."+suffix],source["rnn."+suffix])
            for suffix in ("weight","bias"):ok=ok and torch.equal(state["head."+suffix],source["head."+suffix])
            assert ok
            result["frozen_decoder_original_blocks_bit_identical"]=True
        (folder/"likelihood-audit.json").write_text(json.dumps(result,indent=2)+"\n")
        summaries.append(result)
        print(name,result["response_ppl"],result["tie_adjusted_candidate_accuracy"],flush=True)
    (ROOT/"research/phase3/likelihood-audit.json").write_text(json.dumps(summaries,indent=2)+"\n")


if __name__=="__main__":main()
