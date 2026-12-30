"""Verify seeded generations reproduce every saved response/stop."""
import hashlib
import json
from training.phase2.data import ROOT
from training.phase3.evaluate import evaluate
from training.phase3.grounding_eval import evaluate as grounding


def fingerprint(data):
    rows=[json.loads(line) for line in data.decode().splitlines()]
    return hashlib.sha256(json.dumps([{k:r[k] for k in ("suite","case_id","generation_seed","reply","stop")} for r in rows],sort_keys=True).encode()).hexdigest()


if __name__=="__main__":
    results=[]
    for folder in sorted((ROOT/"research/phase3/results").iterdir()):
        if not (folder/"generations.jsonl").exists():continue
        names=["generations.jsonl","grounded-generations.jsonl"]
        before={name:(folder/name).read_bytes() for name in names}
        name=folder.name
        path=ROOT/"runs/phase2"/f"p2-gru128-n7901-s{name.removeprefix('baseline-s')}"/"best.pt" if name.startswith("baseline-s") else ROOT/"runs/phase3"/name/"best.pt"
        evaluate(path,name);grounding(path,name)
        for file,data in before.items():
            now=(folder/file).read_bytes()
            if fingerprint(data)!=fingerprint(now):
                (folder/(file+".mismatch")).write_bytes(now)
                (folder/file).write_bytes(data)
                raise ValueError("generation changed: "+name)
            results.append(dict(run=name,file=file,content_sha256=fingerprint(now),identical_replay=True))
    (ROOT/"research/phase3/replay.json").write_text(json.dumps(results,indent=2)+"\n")
    print("All",len(results),"generation files replayed identically")
