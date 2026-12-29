"""Teacher-forced quantization metrics and full, unselected native generation dump."""
import argparse, difflib, importlib.util, json, math, re, subprocess
from pathlib import Path
import numpy as np
import torch
from training.dataset import load,ROOT
from training.tokenizer import conversation,decode,encode,ASSISTANT,TURN_END,EOS,VOCAB
from training.architectures.recurrent import LanguageModel
spec=importlib.util.spec_from_file_location("zinn_reference",ROOT/"deps/zinn/tools/recurrent_reference.py")
ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
def logsoftmax(x):
    x=x-np.max(x,axis=-1,keepdims=True)
    return x-np.log(np.exp(x).sum(axis=-1,keepdims=True))
def main():
    p=argparse.ArgumentParser();p.add_argument("--name",default="gru64");a=p.parse_args();name=a.name
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]): obj=torch.load(ROOT/"runs"/name/"best.pt",weights_only=True,map_location="cpu")
    model=LanguageModel(obj["config"]["hidden"]);model.load_state_dict(obj["state"]);model.eval()
    splits=load();fp=[];quant=[];targets=[];mask=[]
    for row in splits["test"]:
        ids=conversation(row["turns"]);ctx=ref.NumpyContext(ROOT/"models"/(name+".zinn"))
        with torch.no_grad(): logits,_=model(torch.tensor([ids[:-1]]));f=logits[0].numpy()
        q=np.array([ctx.step(t) for t in ids[:-1]],dtype=np.float64)/4096
        active=False;m=[]
        for t in ids[1:]:
            m.append(active and t!=ASSISTANT)
            if t==ASSISTANT: active=True
            if t==TURN_END: active=False
        fp.extend(f);quant.extend(q);targets.extend(ids[1:]);mask.extend(m)
    fp=np.array(fp);quant=np.array(quant);targets=np.array(targets);mask=np.array(mask,dtype=bool)
    lf=logsoftmax(fp);lq=logsoftmax(quant);idx=np.arange(len(targets));pf=np.exp(lf)
    metrics=dict(response_tokens=int(mask.sum()),fp32_response_ce=float(-lf[idx,targets][mask].mean()),int8_response_ce=float(-lq[idx,targets][mask].mean()),
        fp32_perplexity=float(np.exp(-lf[idx,targets][mask].mean())),int8_perplexity=float(np.exp(-lq[idx,targets][mask].mean())),
        top1_agreement=float((fp.argmax(-1)==quant.argmax(-1))[mask].mean()),mean_kl_fp32_to_int8=float((pf*(lf-lq)).sum(-1)[mask].mean()),
        max_abs_logit_delta=float(np.abs(fp-quant).max()))
    def fp_greedy(prompt):
        ids=[1,4]+encode(prompt)+[6,5];state=None;out=[]
        with torch.no_grad():
            logits,state=model(torch.tensor([ids]),state)
            for _ in range(64):
                last=logits[0,-1].clone();last[[0,1,3,4,5]]=-float("inf")
                token=int(last.argmax())
                if token in (2,6):break
                out.append(token);logits,state=model(torch.tensor([[token]]),state)
        return decode(out)
    prompts=json.loads((ROOT/"tests/prompts.json").read_text());results=[]
    train_replies=[decode(encode(turn["text"])) for r in splits["train"] for turn in r["turns"] if turn["role"]=="assistant"]
    for prompt in prompts:
        for temperature,seed in [(0,42),(.8,1),(.8,42),(.8,123)]:
            command=[str(ROOT/"zig-out/bin/dd-chat"),"--model",str(ROOT/"models"/(name+".zinn")),"--prompt",prompt,"--temperature",str(temperature),"--seed",str(seed)]
            raw=subprocess.check_output(command,text=True)
            lines=raw.splitlines();mark=next(i for i,l in enumerate(lines) if l.startswith("Load+validate_ms:"));reply=lines[mark+1];stats=lines[mark+2]
            stop=re.search(r"stop=(\w+)",stats).group(1)
            results.append(dict(prompt=prompt,temperature=temperature,seed=seed,reply=reply,stop=stop,fp32_greedy_reply=fp_greedy(prompt) if temperature==0 else None,
                maximum_training_reply_similarity=max(difflib.SequenceMatcher(None,reply,t).ratio() for t in train_replies)))
    metrics["generation"]={"count":len(results),"normal_stop_rate":sum(r["stop"]=="model" for r in results)/len(results),
        "repeat_stop_rate":sum(r["stop"]=="repeat" for r in results)/len(results),"length_stop_rate":sum(r["stop"]=="length" for r in results)/len(results),
        "unique_reply_fraction":len({r["reply"] for r in results})/len(results),"empty_fraction":sum(not r["reply"] for r in results)/len(results),
        "human_relevance":None,"human_fluency":None}
    metrics["name"]=name
    out=ROOT/"benchmarks";out.mkdir(exist_ok=True)
    (out/(name+"-evaluation.json")).write_text(json.dumps(metrics,indent=2)+"\n")
    (out/(name+"-generations.jsonl")).write_text("".join(json.dumps(r)+"\n" for r in results))
    (out/(name+"-training.json")).write_text(json.dumps(obj["report"],indent=2)+"\n")
    (out/(name+"-curve.json")).write_text((ROOT/"runs"/name/"curve.json").read_text())
    print(json.dumps(metrics,indent=2),flush=True)
if __name__=="__main__":main()
