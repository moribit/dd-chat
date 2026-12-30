import json
from training.phase2.data import ROOT
from training.phase3.evaluate import evaluate
from training.phase3.grounding_eval import evaluate as grounding

if __name__=="__main__":
    for seed in (42,123):
        path=ROOT/"runs/phase2"/f"p2-gru128-n7901-s{seed}"/"best.pt"
        evaluate(path,f"baseline-s{seed}");grounding(path,f"baseline-s{seed}")
    for path in sorted((ROOT/"research/phase3/configs").glob("*.json")):
        cfg=json.loads(path.read_text());checkpoint=ROOT/"runs/phase3"/cfg["name"]/"best.pt"
        evaluate(checkpoint);grounding(checkpoint)
