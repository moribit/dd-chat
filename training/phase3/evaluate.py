"""Full FP32 generations for unchanged OOD and frozen in-domain diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from training.phase2.data import ROOT,sha
from training.phase3.model import create,encode,decode
from training.tokenizer import BOS,USER,ASSISTANT,TURN_END,EOS,encode as tokens,decode as text


def checkpoint(path):
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        obj=torch.load(path,map_location="cpu",weights_only=True)
    model=create(obj["config"]);model.load_state_dict(obj["state"]);model.eval()
    return model,obj


def generate(model,item,seed=None):
    prefix=[BOS]
    for role,value in item["history"]:
        prefix += [USER if role=="user" else ASSISTANT]+tokens(value)+[TURN_END]
    prefix += [USER]+tokens(item["prompt"])+[TURN_END]
    rng=torch.Generator().manual_seed(42 if seed is None else seed)
    output=[];stop="length"
    with torch.no_grad():
        p=torch.tensor([prefix]);context=encode(model,p,torch.tensor([len(prefix)]))
        state=None;token=ASSISTANT
        for _ in range(64):
            logits,state=decode(model,torch.tensor([[token]]),context,state)
            scores=logits[0,-1].clone();scores[[0,1,3,4,5]]=-float("inf")
            if seed is None:token=int(scores.argmax())
            else:
                values,indices=torch.topk(scores/.8,8)
                token=int(indices[int(torch.multinomial(torch.softmax(values,0),1,generator=rng))])
            if token in (EOS,TURN_END):stop="model";break
            output.append(token)
    return text(output),stop


def evaluate(path,label=None):
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    model,obj=checkpoint(path);name=label or obj["config"]["name"]
    old=ROOT/"research/phase2/evaluation-set.json";new=ROOT/"research/phase3/in-domain-set.json"
    suites=[("legacy_ood",json.loads(old.read_text())["items"]),("in_domain",json.loads(new.read_text())["items"])]
    outputs=[]
    for suite,items in suites:
        for item in items:
            for seed in [None,1,42,123]:
                reply,stop=generate(model,item,seed)
                outputs.append(dict(run=name,suite=suite,case_id=item["id"],history=item["history"],prompt=item["prompt"],
                                    source_reference=item.get("source_reference"),criterion=item["criterion"],
                                    training_seed=obj["config"]["seed"],generation_seed=seed,decoding="greedy" if seed is None else "temperature",
                                    reply=reply,stop=stop,relevance=None,fluency=None,evaluator=None))
    folder=ROOT/"research/phase3/results"/name;folder.mkdir(parents=True,exist_ok=True)
    (folder/"generations.jsonl").write_text("".join(json.dumps(r)+"\n" for r in outputs))
    metrics=dict(run=name,checkpoint_sha256=sha(Path(path)),old_suite_sha256=sha(old),in_domain_suite_sha256=sha(new),
                 count=len(outputs),suites={s:dict(count=sum(r["suite"]==s for r in outputs),
                   model_stop_rate=sum(r["suite"]==s and r["stop"]=="model" for r in outputs)/sum(r["suite"]==s for r in outputs),
                   unique_greedy_replies=len({r["reply"] for r in outputs if r["suite"]==s and r["decoding"]=="greedy"})) for s,_ in suites},
                 semantic_scores=None,human_review=False)
    (folder/"generation-metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(name,metrics["suites"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkpoint");p.add_argument("--label");a=p.parse_args();evaluate(a.checkpoint,a.label)
