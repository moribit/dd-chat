"""Native INT8 output audit; tokenized cases contain no target answer strings."""
import json
from pathlib import Path
import subprocess
from training.phase2.data import ROOT,sha
from training.tokenizer import BOS,USER,ASSISTANT,TURN_END,encode


def main():
    old=json.loads((ROOT/"research/phase2/evaluation-set.json").read_text())["items"]
    new=json.loads((ROOT/"research/phase3/in-domain-set.json").read_text())["items"]
    items=[("legacy_ood",r) for r in old]+[("in_domain",r) for r in new]
    authored=[json.loads(l) for l in (ROOT/"datasets/phase3/grounded-cc0.jsonl").read_text().splitlines()]
    held=set(json.loads((ROOT/"datasets/phase3/grounded-splits.json").read_text())["test"])
    items += [("grounded_source",r) for r in authored if r["id"] in held]
    items += [("grounded_pairs",r) for r in json.loads((ROOT/"research/phase3/grounded-counterfactual-set.json").read_text())["items"]]
    cases=[]
    for suite,item in items:
        prefix=[BOS]
        for role,text in item["history"]:
            prefix += [USER if role=="user" else ASSISTANT]+encode(text)+[TURN_END]
        prefix += [USER]+encode(item["prompt"])+[TURN_END,ASSISTANT]
        cases.append(dict(id=suite+":"+item["id"],prefix=prefix))
    path=ROOT/"research/phase3/native-inputs.json";path.write_text(json.dumps(dict(cases=cases),indent=2)+"\n")
    metrics=[]
    for seed in (42,123):
        name=f"p3-ce-s{seed}";model=ROOT/"models/phase3"/f"ce-gru128-s{seed}.zinn"
        raw=subprocess.check_output([ROOT/"zig-out/bin/dd-evaluate",model,path],text=True)
        result=[json.loads(l) for l in raw.splitlines()]
        folder=ROOT/"research/phase3/results"/name
        fp=[r for r in map(json.loads,(folder/"generations.jsonl").read_text().splitlines()) if r["decoding"]=="greedy"]
        fp += [r for r in map(json.loads,(folder/"grounded-generations.jsonl").read_text().splitlines()) if r["generation_seed"] is None]
        lookup={r["suite"]+":"+r["case_id"]:r for r in fp}
        for r in result:
            r["fp32_reply"]=lookup[r["id"]]["reply"]
            r["exact_fp32_match"]=r["reply"]==r["fp32_reply"]
        (folder/"native-generations.jsonl").write_text("".join(json.dumps(r)+"\n" for r in result))
        metrics.append(dict(run=name,cases=len(result),exact_generation_match_fraction=sum(r["exact_fp32_match"] for r in result)/len(result),model_bytes=model.stat().st_size,model_sha256=sha(model)))
    (ROOT/"research/phase3/native-check.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(metrics)


if __name__=="__main__":main()
