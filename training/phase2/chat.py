"""Offline FP32 research chat. Uses the trained PyTorch module, no text fallback."""
import argparse
import torch
from training.phase2.evaluate import checkpoint, generate
from training.tokenizer import encode


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--temperature",type=float,default=0)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--max-length",type=int,default=64)
    parser.add_argument("--prompt")
    args=parser.parse_args()
    if not 0 <= args.temperature <= 10 or not 1 <= args.max_length <= 1024:
        parser.error("invalid temperature or max-length")
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled=False
    model,_=checkpoint(args.checkpoint)
    history=[]
    while True:
        try:
            prompt=args.prompt if args.prompt is not None else input("> ")
        except (EOFError,KeyboardInterrupt):
            break
        if prompt=="/quit":
            break
        if prompt=="/reset":
            history=[]
            print("Conversation reset.")
            continue
        try:
            if not encode(prompt):
                raise ValueError("empty input")
            item=dict(history=history,prompt=prompt)
            answer,stop,_=generate(model,item,None if args.temperature==0 else args.seed,args.temperature,max_length=args.max_length)
            print(answer)
            print(f"[stop={stop}]")
            history.extend([["user",prompt],["assistant",answer]])
            if len(history)>=16:
                history=[]
        except ValueError as exc:
            print(str(exc))
        if args.prompt is not None:
            break


if __name__=="__main__":
    main()
