"""Explicit experiment runner; resume skips complete matching configs only."""
import argparse
import json
from pathlib import Path
from training.phase2.data import ROOT
from training.phase3.train import train
from training.phase3.evaluate import evaluate
from training.phase3.grounding_eval import evaluate as grounding

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("configs",nargs="+");p.add_argument("--resume",action="store_true");a=p.parse_args()
    for path in a.configs:
        config=json.loads(Path(path).read_text());name=config["name"]
        checkpoint=ROOT/"runs/phase3"/name/"best.pt"
        report=ROOT/"research/phase3/results"/name/"training.json"
        if a.resume and checkpoint.exists() and report.exists():
            if json.loads(report.read_text())["config"]!=config:raise ValueError("run config changed; choose a new name")
        else:train(config)
        evaluate(checkpoint);grounding(checkpoint)
