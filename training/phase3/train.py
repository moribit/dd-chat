"""Conditional CE/InfoNCE fine tuning; fixed responses under shuffled contexts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from training.phase2.data import ROOT,sha
from training.phase3.data import load
from training.phase3.model import create,encode,decode
from training.tokenizer import BOS,USER,ASSISTANT,TURN_END,PAD,VOCAB,encode as tokens


def prepare(row):
    prefix=[BOS]
    for role,text in row["history"]:
        prefix += [USER if role=="user" else ASSISTANT]+tokens(text)+[TURN_END]
    prefix += [USER]+tokens(row["prompt"])+[TURN_END]
    reply=tokens(row["reply"])
    return prefix,[ASSISTANT]+reply,reply+[TURN_END]


def batch(rows,offsets):
    prepared=[prepare(row) for row in rows]
    n=len(rows)
    items=[]
    for offset in offsets:
        for i in range(n):
            p=prepared[(i+offset)%n][0]
            items.append((p,prepared[i][1],prepared[i][2]))
    plen=max(len(p) for p,x,y in items);rlen=max(len(y) for p,x,y in items)
    prefix=torch.full((len(items),plen),PAD,dtype=torch.long)
    x=torch.full((len(items),rlen),PAD,dtype=torch.long);y=x.clone();mask=torch.zeros_like(x,dtype=torch.float)
    lengths=[]
    for i,(p,a,b) in enumerate(items):
        prefix[i,:len(p)]=torch.tensor(p);x[i,:len(a)]=torch.tensor(a);y[i,:len(b)]=torch.tensor(b)
        mask[i,:len(b)]=1;lengths.append(len(p))
    return prefix,torch.tensor(lengths),x,y,mask


def objective(model,rows,offsets,temperature,first_weight=0):
    prefix,lengths,x,y,mask=batch(rows,offsets)
    context=encode(model,prefix,lengths)
    logits,_=decode(model,x,context)
    ce=torch.nn.functional.cross_entropy(logits.transpose(1,2),y,reduction="none")
    sums=(ce*mask).sum(1);counts=mask.sum(1)
    n=len(rows)
    base=sums[:n].sum()/counts[:n].sum()
    score=-(sums/counts).reshape(len(offsets),n).T/temperature
    info=torch.nn.functional.cross_entropy(score,torch.zeros(n,dtype=torch.long))
    first_ce=ce[:n,0].mean()
    first_accuracy=(logits[:n,0].argmax(1)==y[:n,0]).float().mean()
    if first_weight:
        chosen=torch.tensor([r["id"].startswith("grounded-") for r in rows])
        if chosen.any():base=base+first_weight*ce[:n,0][chosen].mean()
    accuracy=(score.argmax(1)==0).float().mean()
    return base,info,accuracy,first_ce,first_accuracy


def evaluate(model,rows,config):
    model.eval();stats=[]
    with torch.no_grad():
        for start in range(0,len(rows),config["batch_size"]):
            part=rows[start:start+config["batch_size"]]
            offsets=[0]+[i for i in (1,7) if i<len(part)]
            if len(part)<2:continue
            base,info,accuracy,first_ce,first_accuracy=objective(model,part,offsets,config["contrast_temperature"])
            stats.append((len(part),base.item(),info.item(),accuracy.item(),first_ce.item(),first_accuracy.item()))
    n=sum(s[0] for s in stats)
    return dict(response_ce=sum(s[0]*s[1] for s in stats)/n,candidate_ce=sum(s[0]*s[2] for s in stats)/n,
                candidate_accuracy=sum(s[0]*s[3] for s in stats)/n,first_token_ce=sum(s[0]*s[4] for s in stats)/n,first_token_accuracy=sum(s[0]*s[5] for s in stats)/n)


def train(config):
    seed=config["seed"];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.mkldnn.enabled=False
    frozen=json.loads((ROOT/"research/phase3/frozen.json").read_text())
    for split in ("train","validation","test"):
        if sha(ROOT/"datasets/phase3"/(split+".jsonl"))!=frozen["data_sha256"][split]["sha256"]:
            raise ValueError("curriculum changed; version the experiment before training")
    source=ROOT/config["pretrained"]
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        old=torch.load(source,map_location="cpu",weights_only=True)
    model=create(config,old)
    if config.get("freeze_decoder",False):
        if config["architecture"]!="context_gru":raise ValueError("freeze requires context model")
        for parameter in model.decoder.parameters():parameter.requires_grad_(False)
        for parameter in model.head.parameters():parameter.requires_grad_(False)
        model.decoder.weight_ih_l0.requires_grad_(True)
        def context_columns_only(gradient):
            result=gradient.clone();result[:,:VOCAB]=0;return result
        model.decoder.weight_ih_l0.register_hook(context_columns_only)
    train_rows=load("train");validation=load("validation");test=load("test")
    grounded_validation=None;grounded_test=None
    if config.get("grounded_mix",0):
        authored=[json.loads(line) for line in (ROOT/"datasets/phase3/grounded-cc0.jsonl").read_text().splitlines()]
        split_ids=json.loads((ROOT/"datasets/phase3/grounded-splits.json").read_text())
        grounded={s:[r for r in authored if r["id"] in ids] for s,ids in split_ids.items()}
        train_rows = ( [] if config.get("grounded_only",False) else train_rows ) + grounded["train"]*config["grounded_mix"]
        grounded_validation=grounded["validation"];grounded_test=grounded["test"]
        if config.get("first_selection",False):
            grounded_validation=json.loads((ROOT/"research/phase3/grounded-validation-set.json").read_text())["items"]
    rng=random.Random(seed)
    if config.get("freeze_decoder",False):
        # Prevent AdamW from decaying the frozen one-hot block of a partial parameter.
        optimizer=torch.optim.AdamW([dict(params=list(model.encoder.parameters()),weight_decay=.01),
                                     dict(params=[model.decoder.weight_ih_l0],weight_decay=0)],lr=config["lr"])
    else:
        optimizer=torch.optim.AdamW(model.parameters(),lr=config["lr"],weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,patience=3,factor=.5,min_lr=1e-5)
    out=ROOT/"runs/phase3"/config["name"];out.mkdir(parents=True,exist_ok=True)
    curve=[];best=float("inf");best_epoch=0;best_state=None;start=time.perf_counter()
    initial=evaluate(model,validation,config)
    for epoch in range(1,config["epochs"]+1):
        model.train();rows=train_rows.copy();rng.shuffle(rows);losses=[]
        for offset in range(0,len(rows),config["batch_size"]):
            part=rows[offset:offset+config["batch_size"]]
            if len(part)<2:continue
            offsets=[0,1,7] if config["alpha"]>0 else [0]
            optimizer.zero_grad(set_to_none=True)
            ce,info,_,_,_=objective(model,part,offsets,config["contrast_temperature"],config.get("grounded_first_weight",0))
            loss=ce+config["alpha"]*info
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
            losses.append(loss.item())
        val=evaluate(model,validation,config)
        grounded_val=evaluate(model,grounded_validation,config) if grounded_validation else None
        language_ce=val["response_ce"] if grounded_val is None else .5*(val["response_ce"]+grounded_val["response_ce"])
        score=grounded_val["first_token_ce"]+.1*val["response_ce"] if config.get("first_selection",False) else language_ce+config.get("selection_weight",.2)*val["candidate_ce"]
        curve.append(dict(epoch=epoch,loss=sum(losses)/len(losses),validation=val,grounded_validation=grounded_val,selection=score,lr=optimizer.param_groups[0]["lr"],seconds=time.perf_counter()-start))
        if score<best-.001:
            best=score;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save(dict(config=config,state=best_state),out/"best.pt")
        scheduler.step(score)
        if epoch==1 or epoch%5==0:print(config["name"],curve[-1],flush=True)
        if epoch-best_epoch>=config["patience"]:break
    elapsed=time.perf_counter()-start
    model.load_state_dict(best_state)
    result=evaluate(model,test,config)
    report=dict(config=config,parameters=sum(p.numel() for p in model.parameters()),fp32_parameter_bytes=sum(p.numel()*4 for p in model.parameters()),
                effective_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)-(3*config["hidden"]*VOCAB if config.get("freeze_decoder",False) else 0),
                pretrained_sha256=sha(source),initial_validation=initial,best_epoch=best_epoch,executed_epochs=len(curve),
                validation=curve[best_epoch-1]["validation"],test=result,test_response_ppl=math.exp(result["response_ce"]),
                unique_training_records=len({r["id"] for r in train_rows}),
                grounded_train_records=72 if grounded_validation else 0,
                grounded_test=evaluate(model,grounded_test,config) if grounded_test else None,
                train_records=len({r["id"] for r in train_rows}),training_sampling_exposures_per_epoch=len(train_rows),
                grounded_files_sha256={f:sha(ROOT/"datasets/phase3"/f) for f in ("grounded-cc0.jsonl","grounded-splits.json")} if grounded_validation else None,
                source_dialogues=len({r["group"] for r in train_rows if not r["id"].startswith("grounded-")}),seconds=elapsed,
                data_sha256={s:sha(ROOT/"datasets/phase3"/(s+".jsonl")) for s in ("train","validation","test")},
                torch=str(torch.__version__),numpy=np.__version__,native_export_supported=config["architecture"]=="gru")
    torch.save(dict(config=config,state=best_state,report=report),out/"best.pt")
    dest=ROOT/"research/phase3/results"/config["name"];dest.mkdir(parents=True,exist_ok=True)
    for folder in (out,dest):
        (folder/"training.json").write_text(json.dumps(report,indent=2)+"\n")
        (folder/"curve.json").write_text(json.dumps(curve,indent=2)+"\n")
    print(config["name"],"DONE",result,"seconds",elapsed,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args();train(json.loads(Path(a.config).read_text()))
