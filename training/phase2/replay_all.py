"""Re-evaluate every archived run and verify all generated text is reproducible."""
import hashlib
import json
from training.phase2.data import ROOT
from training.phase2.evaluate import evaluate


def content_hash(path):
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    canonical=[{k:r[k] for k in ("run","case_id","decoding","generation_seed","reply","stop")} for r in rows]
    return hashlib.sha256(json.dumps(canonical,sort_keys=True).encode()).hexdigest()


def main():
    base=ROOT/"research/phase2"
    records=[]
    for folder in sorted((base/"results").iterdir()):
        path=folder/"generations.jsonl"
        if not path.exists():
            continue
        before=content_hash(path)
        original=path.read_bytes()
        metrics_path=folder/"generation-metrics.json"
        original_metrics=metrics_path.read_bytes()
        checkpoint=ROOT/("runs/"+folder.name.removeprefix("baseline-")+"/best.pt") if folder.name.startswith("baseline-") else ROOT/"runs/phase2"/folder.name/"best.pt"
        evaluate(checkpoint,folder.name)
        after=content_hash(path)
        if before!=after:
            path.with_name("replay-mismatch.jsonl").write_bytes(path.read_bytes())
            path.write_bytes(original)
            metrics_path.write_bytes(original_metrics)
            raise ValueError("generation changed: "+folder.name)
        records.append(dict(run=folder.name,generation_content_sha256=after,identical_replay=True))
    (base/"generation-replay.json").write_text(json.dumps(records,indent=2)+"\n")
    print("All",len(records),"runs: every prompt/seed reply and stop reason replayed identically")


if __name__=="__main__":main()
