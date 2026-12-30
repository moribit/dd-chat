"""Auxiliary grounding evaluation; first-word accuracy is not full correctness."""
import argparse
import json
import re
import torch
from training.phase2.data import ROOT
from training.phase3.evaluate import checkpoint,generate


def evaluate(path,label=None):
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    model,obj=checkpoint(path);name=label or obj["config"]["name"]
    original=[json.loads(l) for l in (ROOT/"datasets/phase3/grounded-cc0.jsonl").read_text().splitlines()]
    ids=set(json.loads((ROOT/"datasets/phase3/grounded-splits.json").read_text())["test"])
    cases=[dict(r,suite="grounded_source",expected_first_word=r["reply"].split()[0].strip(".,!?")) for r in original if r["id"] in ids]
    pairs=json.loads((ROOT/"research/phase3/grounded-counterfactual-set.json").read_text())["items"]
    cases += [dict(r,suite="grounded_pairs") for r in pairs]
    rows=[]
    for item in cases:
        for seed in [None,1,42,123]:
            reply,stop=generate(model,item,seed)
            first=re.split(r"[ .,!?'\n]",reply)[0]
            rows.append(dict(run=name,case_id=item["id"],suite=item["suite"],history=item["history"],prompt=item["prompt"],
                             reference=item.get("reply"),expected_first_word=item["expected_first_word"],pair=item.get("pair"),
                             generation_seed=seed,reply=reply,stop=stop,first_word_correct=first==item["expected_first_word"],
                             full_semantic_score=None))
    folder=ROOT/"research/phase3/results"/name;folder.mkdir(parents=True,exist_ok=True)
    (folder/"grounded-generations.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    metrics={}
    for seed in [None,1,42,123]:
        part=[r for r in rows if r["suite"]=="grounded_pairs" and r["generation_seed"]==seed]
        both=sum(all(r["first_word_correct"] for r in part if r["pair"]==p) for p in ("shoes","paper","chair"))
        metrics[str(seed)]=dict(first_word_accuracy=sum(r["first_word_correct"] for r in part)/len(part),both_case_pair_accuracy=both/3)
    (folder/"grounded-metrics.json").write_text(json.dumps(dict(count=len(rows),decodings=metrics,
         caveat="Proxy only: contradictory suffixes or irrelevant full sentences can still fail. Constant YES/NO gets50% first-word and0% paired accuracy."),indent=2)+"\n")
    print(name,metrics["None"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkpoint");p.add_argument("--label");a=p.parse_args();evaluate(a.checkpoint,a.label)
