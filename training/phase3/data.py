"""Short question-response curriculum from immutable Phase 2 source splits."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from training.phase2.data import ROOT, load as source, grams, concepts, sha

OUT=ROOT/"datasets/phase3"

def words(text):
    return re.findall(r"[A-Z]+(?:'[A-Z]+)?",text)


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    pools={}
    for split in ("train","validation","test"):
        pairs=[]
        for record in source(split):
            for i in range(0,len(record["turns"]),2):
                question,reply=record["turns"][i:i+2]
                q,a=question["text"],reply["text"]
                if len(q)>96 or not 5<=len(a)<=64 or not q.endswith("?"):
                    continue
                pairs.append(dict(id=record["id"]+f"-pair{i}",group=record["group"],
                                  source_window=record["id"],source_start=record["source_start"]+i,
                                  history=[[t["role"],t["text"]] for t in record["turns"][:i]],
                                  prompt=q,reply=a,license="CC-BY-NC-SA-4.0"))
        pools[split]=pairs
    frequency=Counter(w for r in pools["train"] for w in words(r["reply"]))
    vocabulary={w for w,_ in frequency.most_common(1200)}
    (OUT/"response-vocabulary.json").write_text(json.dumps(sorted(vocabulary),indent=2)+"\n")
    seen_prompts=set()
    earlier=[]
    index=defaultdict(set)
    statistics={}
    for split in ("train","validation","test"):
        rows=[];removed=Counter()
        for row in pools[split]:
            if any(w not in vocabulary for w in words(row["reply"])):
                removed["response_vocabulary"]+=1;continue
            if row["prompt"] in seen_prompts:
                removed["duplicate_prompt"]+=1;continue
            g=grams(row["prompt"])
            if split!="train":
                candidates=set(j for gram in g for j in index[gram])
                if any(len(g&earlier[j])/len(g|earlier[j])>=.8 for j in candidates):
                    removed["near_prompt_across_split"]+=1;continue
            seen_prompts.add(row["prompt"])
            rows.append(row)
        rows.sort(key=lambda r:hashlib.sha256(("p3-42:"+r["id"]).encode()).digest())
        for row in rows:
            g=grams(row["prompt"]);i=len(earlier);earlier.append(g)
            for gram in g:index[gram].add(i)
        (OUT/(split+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
        statistics[split]=dict(candidate_pairs=len(pools[split]),records=len(rows),
                               source_dialogues=len({r["group"] for r in rows}),
                               word_types=len({w for r in rows for w in words(r["reply"])}),
                               removed=dict(removed),sha256=sha(OUT/(split+".jsonl")))
        print(split,statistics[split],flush=True)
    statistics["purpose"]="narrow-vocabulary real human question-response curriculum, no generated/template conversations"
    statistics["vocabulary"]="top1200 response words fitted only on training candidates"
    statistics["license"]="CC-BY-NC-SA-4.0; see datasets/phase2 for pinned DailyDialog source"
    statistics["old_category_holdout"]="all source windows already pass the frozen Phase 2 reserved-category screen"
    (OUT/"statistics.json").write_text(json.dumps(statistics,indent=2)+"\n")
    # Deterministic, source-dialogue-disjoint and all available context from the first window.
    candidates=[r for r in load("test") if r["source_start"] in (0,2) and re.match(r"^(WHAT|WHY|WHERE|WHEN|HOW|DO|DID|ARE|IS|CAN|COULD|WOULD|HAVE)\b",r["prompt"])]
    chosen=[];groups=set()
    for row in candidates:
        if row["group"] in groups:continue
        chosen.append(row);groups.add(row["group"])
        if len(chosen)==16:break
    if len(chosen)<16:raise ValueError("not enough independent diagnostic cases")
    suite=dict(version=1,type="in-domain held-out source conversations; supplementary to unchanged category-OOD suite",
               source="DailyDialog; source answers are diagnostic references, never model input",
               items=[dict(id="domain-"+r["id"],history=r["history"],prompt=r["prompt"],source_reference=r["reply"],
                           criterion="Respond appropriately to the supplied question/context; other valid replies or honest limitations are acceptable. Do not invent real personal experience.",
                           group=r["group"]) for r in chosen])
    path=ROOT/"research/phase3/in-domain-set.json"
    if path.exists() and json.loads(path.read_text())!=suite:raise ValueError("refusing to change frozen evaluation suite")
    path.write_text(json.dumps(suite,indent=2)+"\n")


def load(split):
    return [json.loads(l) for l in (OUT/(split+".jsonl")).read_text().splitlines()]


if __name__=="__main__":prepare()
