"""Run explicit config lists sequentially; each completion is restartable."""
import argparse
import json
from pathlib import Path
from training.phase2.data import ROOT, sha
from training.phase2.train import train
from training.phase2.evaluate import evaluate

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("configs", nargs="+")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    for path in a.configs:
        cfg = json.loads(Path(path).read_text())
        checkpoint = ROOT/"runs/phase2"/cfg["name"]/"best.pt"
        report = ROOT/"research/phase2/results"/cfg["name"]/"training.json"
        if a.resume and report.exists() and checkpoint.exists():
            saved = json.loads(report.read_text())
            if saved["config"] != cfg:
                raise ValueError("completed experiment config changed; choose a new run name")
            if any(saved["dataset_sha256"][s] != sha(ROOT/"datasets/phase2"/(s+".jsonl")) for s in ("train","validation","test")):
                raise ValueError("completed experiment data changed; choose a new run name")
        else:
            train(cfg)
        evaluate(checkpoint)
