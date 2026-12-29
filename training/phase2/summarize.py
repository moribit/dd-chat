"""Summarize raw experiments and explicitly scoped model-based review ratings."""
import hashlib
import csv
import io
import json
from pathlib import Path
from training.phase2.data import ROOT


def summarize():
    base=ROOT/"research/phase2"
    rows=[]
    for directory in sorted((base/"results").iterdir()):
        metrics=directory/"generation-metrics.json"
        if not metrics.exists():
            continue
        generation=json.loads(metrics.read_text())
        train=json.loads((directory/"training.json").read_text()) if (directory/"training.json").exists() else {}
        cfg=train.get("config",{})
        review=base/"reviews"/(directory.name+".json")
        scores=json.loads(review.read_text())["ratings"] if review.exists() else []
        if scores:
            outputs=[json.loads(l) for l in (directory/"generations.jsonl").read_text().splitlines()]
            keys={(r["run"],r["case_id"],r["decoding"],r["generation_seed"]) for r in outputs}
            scored={(r["run"],r["case_id"],r["decoding"],r["generation_seed"]) for r in scores}
            if len(scored)!=len(scores) or not scored.issubset(keys):
                raise ValueError("duplicate or unmatched review")
            indexed={(r["case_id"],r["decoding"],r["generation_seed"]):r["reply"] for r in outputs}
            if any(hashlib.sha256(indexed[(s["case_id"],s["decoding"],s["generation_seed"])].encode()).hexdigest()!=s["reply_sha256"] for s in scores):
                raise ValueError("review is not bound to the current generated text")
            if any(s[k] not in (0,1,2) for s in scores for k in ("relevance","fluency")):
                raise ValueError("invalid rating")
        common=directory/"common-test.json"
        baseline=json.loads(common.read_text()) if common.exists() else {}
        rows.append(dict(run=directory.name,architecture=cfg.get("architecture","gru"),hidden=cfg.get("hidden"),embedding=cfg.get("embedding",0),
                         records=cfg.get("size"),source_dialogues=train.get("source_dialogues"),training_seed=cfg.get("seed"),
                         parameters=train.get("parameters"),fp32_parameter_bytes=train.get("fp32_parameter_bytes"),
                         zinn_int8_file_bytes_theoretical=train.get("zinn_int8_file_bytes"),macs_per_token=train.get("inference_macs_per_token"),
                         train_seconds=train.get("seconds"),best_epoch=train.get("best_epoch"),executed_epochs=train.get("executed_epochs"),
                         validation_response_ce=train.get("validation_response_ce"),test_ppl=train.get("test_response_ppl",baseline.get("response_ppl")),
                         normal_stop_rate=generation["model_stop_rate"],seen_word_fraction=generation["seen_word_fraction"],
                         repeated_trigram_fraction=generation["repeated_trigram_fraction"],exact_reply_fraction=generation["exact_training_reply_fraction"],
                         generation_count=generation["count"],review_count=len(scores),
                         relevance_mean=sum(s["relevance"] for s in scores)/len(scores) if scores else None,
                         fluency_mean=sum(s["fluency"] for s in scores)/len(scores) if scores else None,
                         unrelated_fraction=sum(s["relevance"]==0 for s in scores)/len(scores) if scores else None,
                         review_type="assistant/model-based non-blinded" if scores else "unscored",
                         human_review=False))
    indexed={r["run"]:r for r in rows}
    suite=json.loads((base/"evaluation-set.json").read_text())
    categories={i["id"]:i["category"] for i in suite["items"]}
    primary=[]
    for h in (64,128,256):
        runs=[f"p2-gru{h}-n7901-s{s}" for s in (42,123)]
        scores=[]
        for run in runs:
            review=base/"reviews"/(run+".json")
            if review.exists():
                scores.extend(json.loads(review.read_text())["ratings"])
        if not scores:
            continue
        group=dict(hidden=h,runs=runs,count=len(scores),
                   relevance_mean=sum(r["relevance"] for r in scores)/len(scores),
                   fluency_mean=sum(r["fluency"] for r in scores)/len(scores),
                   unrelated_fraction=sum(r["relevance"]==0 for r in scores)/len(scores),
                   complete_review=len(scores)==128,
                   per_training_seed=[dict(seed=indexed[run]["training_seed"],relevance=indexed[run]["relevance_mean"],fluency=indexed[run]["fluency_mean"],unrelated=indexed[run]["unrelated_fraction"]) for run in runs if run in indexed])
        group["success"]=group["complete_review"] and all(r["relevance"] is not None and r["relevance"]>=1.5 and r["fluency"]>=1.5 and r["unrelated"]<=.1 for r in group["per_training_seed"])
        by_category={}
        for category in sorted(set(categories.values())):
            subset=[r for r in scores if categories[r["case_id"]]==category]
            by_category[category]=dict(count=len(subset),relevance_mean=sum(r["relevance"] for r in subset)/len(subset),
                                       fluency_mean=sum(r["fluency"] for r in subset)/len(subset),
                                       unrelated_fraction=sum(r["relevance"]==0 for r in subset)/len(subset))
        group["categories"]=by_category
        primary.append(group)
    total=sum(r["generation_count"] for r in rows)
    reviewed=sum(r["review_count"] for r in rows)
    (base/"quality-summary.json").write_text(json.dumps(dict(review_type="assistant/model-based, non-blinded; not human",
        generation_count=total,reviewed_count=reviewed,human_reviewed_count=0,results=primary,
        success=len(primary)==3 and all(r["success"] for r in primary),unscored_generations=total-reviewed,
        separate_formal_grammar_score=None),indent=2)+"\n")
    path=base/"comparison.json"
    path.write_text(json.dumps(rows,indent=2)+"\n")
    if rows:
        stream=io.StringIO()
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(rows)
        (base/"comparison.csv").write_text(stream.getvalue())
    return rows


if __name__=="__main__":
    for row in summarize():
        print(row["run"],row["test_ppl"],"stop",row["normal_stop_rate"],"reviewed",row["review_count"])
