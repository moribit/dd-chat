"""Conditioning and category summaries; never substitutes semantic ratings."""
import argparse
from collections import Counter
import json
from pathlib import Path
import torch
from training.phase2.data import ROOT, load
from training.phase2.evaluate import checkpoint
from training.tokenizer import BOS, USER, ASSISTANT, TURN_END, encode


def diagnose(path):
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled=False
    model,obj=checkpoint(path)
    suite=json.loads((ROOT/"research/phase2/evaluation-set.json").read_text())
    probs=[]
    with torch.no_grad():
        for item in suite["items"]:
            ids=[BOS]
            for role,text in item["history"]:
                ids += [USER if role=="user" else ASSISTANT]+encode(text)+[TURN_END]
            ids += [USER]+encode(item["prompt"])+[TURN_END,ASSISTANT]
            logits,_=model(torch.tensor([ids]))
            scores=logits[0,-1].clone()
            scores[[0,1,3,4,5]]=-float("inf")
            probs.append(torch.softmax(scores,0))
    tv=[float(.5*(a-b).abs().sum()) for i,a in enumerate(probs) for b in probs[i+1:]]
    from training.phase2.train import tensors, evaluate
    config = dict(multi_turn=False, sequence_length=512, user_loss_weight=0)
    pool=load("train")
    if obj["config"].get("short_responses",False):
        pool=[r for r in pool if all(len(t["text"])<=64 for t in r["turns"] if t["role"]=="assistant")]
    selected=pool[:obj["config"]["size"]][:256]
    test_rows=load("test")[:256]
    train_samples,_=tensors(selected,config)
    test_samples,_=tensors(test_rows,config)
    shuffled=[]
    for i,row in enumerate(test_rows):
        pair=row["turns"][-2:]
        swapped=test_rows[(i+1)%len(test_rows)]["turns"][-2]["text"]
        shuffled.append(dict(turns=[dict(role="user",text=swapped),pair[1]]))
    shuffled_samples,_=tensors(shuffled,config)
    train_ce=evaluate(model,train_samples,"cpu")
    test_ce=evaluate(model,test_samples,"cpu")
    shuffled_ce=evaluate(model,shuffled_samples,"cpu")
    out=ROOT/"research/phase2/results"/obj["config"]["name"]
    generations=[json.loads(l) for l in (out/"generations.jsonl").read_text().splitlines()]
    greedy=[r["reply"] for r in generations if r["decoding"]=="greedy"]
    counts=Counter(greedy)
    report=dict(train_single_response_ce=train_ce, test_single_response_ce=test_ce,
                shuffled_user_response_ce=shuffled_ce, shuffled_user_ce_increase=shuffled_ce-test_ce,
                diagnostic_records=256,
                prompt_count=len(probs),first_token_distribution_pairwise_total_variation_mean=sum(tv)/len(tv),
                first_token_distribution_pairwise_total_variation_max=max(tv),
                unique_greedy_replies=len(counts),largest_identical_greedy_reply_count=max(counts.values()),
                greedy_reply_counts=dict(counts),
                note="Low variation/repeated replies diagnose weak conditioning; these metrics do not score relevance.")
    (out/"conditioning.json").write_text(json.dumps(report,indent=2)+"\n")
    print(obj["config"]["name"],report["unique_greedy_replies"],report["largest_identical_greedy_reply_count"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkpoint");a=p.parse_args();diagnose(a.checkpoint)
