"""Offline FP32 research interface; never returns a canned response."""
import argparse
import torch
from training.phase3.evaluate import checkpoint,generate
from training.tokenizer import encode

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkpoint");p.add_argument("--prompt");p.add_argument("--seed",type=int);a=p.parse_args()
    torch.set_num_threads(1);torch.backends.mkldnn.enabled=False
    model,_=checkpoint(a.checkpoint);history=[]
    while True:
        try:prompt=a.prompt if a.prompt is not None else input("> ")
        except (EOFError,KeyboardInterrupt):break
        if prompt=="/quit":break
        if prompt=="/reset":history=[];continue
        try:
            if not encode(prompt):raise ValueError("empty input")
            answer,stop=generate(model,dict(history=history,prompt=prompt),a.seed)
            print(answer);print(f"[stop={stop}]")
            history += [["user",prompt],["assistant",answer]]
            if len(history)>=16:history=[]
        except ValueError as error:print(error)
        if a.prompt is not None:break
