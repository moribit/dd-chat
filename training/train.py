"""Reproducible baseline training, early stopping on held-out families."""
import argparse, copy, hashlib, json, random, time
from pathlib import Path
import numpy as np
import torch
from training.architectures.recurrent import LanguageModel
from training.dataset import load, ROOT
from training.tokenizer import conversation, PAD, ASSISTANT, TURN_END, EOS

def batch(rows, device):
    seq = [conversation(r["turns"]) for r in rows]
    x = torch.full((len(seq), max(map(len,seq))), PAD, dtype=torch.long, device=device)
    mask = torch.zeros_like(x, dtype=torch.float)
    for i,s in enumerate(seq):
        x[i,:len(s)] = torch.tensor(s,device=device)
        assistant = False
        for j,t in enumerate(s):
            if t == ASSISTANT: assistant = True; continue
            mask[i,j] = 1.0 if assistant else .15
            if t == TURN_END: assistant = False
    return x[:,:-1], x[:,1:], mask[:,1:]

def loss(model, rows, device):
    x,y,w = batch(rows,device)
    logits,_ = model(x)
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]), y.reshape(-1), reduction="none").reshape(y.shape)
    return (ce*w).sum()/w.sum()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/gru64.json")
    p.add_argument("--device",choices=["cpu","mps","auto"],default="cpu")
    p.add_argument("--epochs",type=int)
    a=p.parse_args(); cfg=json.loads(Path(a.config).read_text())
    if a.epochs is not None: cfg["epochs"]=a.epochs
    seed=cfg["seed"]; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    device="mps" if a.device=="auto" and torch.backends.mps.is_available() else "cpu" if a.device=="auto" else a.device
    splits=load(); model=LanguageModel(cfg["hidden"],cfg["architecture"]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=.01)
    out=ROOT/"runs"/cfg["name"]; out.mkdir(parents=True,exist_ok=True)
    best=float("inf"); best_epoch=0; curve=[]; start=time.perf_counter(); best_state=None
    rng=random.Random(seed)
    for epoch in range(cfg["epochs"]):
        model.train(); rows=splits["train"].copy();rng.shuffle(rows); losses=[]
        for offset in range(0,len(rows),cfg["batch_size"]):
            opt.zero_grad(); l=loss(model,rows[offset:offset+cfg["batch_size"]],device)
            l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step();losses.append(l.item())
        model.eval()
        with torch.no_grad(): val=loss(model,splits["validation"],device).item()
        curve.append(dict(epoch=epoch+1,train=sum(losses)/len(losses),validation=val))
        if val < best - .0001:
            best=val;best_epoch=epoch+1;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if (epoch+1)%25==0: print(cfg["name"],epoch+1,curve[-1],flush=True)
        if epoch+1-best_epoch >= cfg["patience"]: break
    model.load_state_dict(best_state);model.to(device); model.eval()
    with torch.no_grad(): test=loss(model,splits["test"],device).item()
    report=dict(config=cfg,device=device,torch=str(torch.__version__),numpy=np.__version__,seed=seed,
        parameters=sum(t.numel() for t in model.parameters()),best_epoch=best_epoch,validation_weighted_ce=best,
        test_weighted_ce=test,seconds=time.perf_counter()-start,
        dataset_sha256=hashlib.sha256((ROOT/"datasets/samples/pilot.jsonl").read_bytes()).hexdigest(),
        splits={s:[r["id"] for r in rows] for s,rows in splits.items()})
    torch.save(dict(config=cfg,state=best_state,report=report),out/"best.pt")
    (out/"curve.json").write_text(json.dumps(curve,indent=2)+"\n")
    (out/"training.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="splits"},indent=2),flush=True)
if __name__=="__main__": main()
