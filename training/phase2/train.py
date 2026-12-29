"""Phase 2 controlled FP32 experiments; never overwrites legacy baseline runs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from training.architectures.recurrent import LanguageModel
from training.tokenizer import PAD, ASSISTANT, TURN_END, conversation
from training.phase2.data import ROOT, load, sha


def tensors(rows, config):
    samples = []
    truncated = 0
    for row in rows:
        turns = row["turns"] if config["multi_turn"] else row["turns"][-2:]
        ids = conversation(turns)
        active = False
        weights = []
        for token in ids:
            if token == ASSISTANT:
                active = True
                weights.append(0.0)
                continue
            weights.append(1.0 if active else config["user_loss_weight"])
            if token == TURN_END:
                active = False
        if config.get("last_response_only", False):
            last_assistant = max(i for i, token in enumerate(ids) if token == ASSISTANT)
            weights[:last_assistant + 1] = [0.0] * (last_assistant + 1)
        # Context truncation is explicit, retains final response and aligned target mask.
        length = config["sequence_length"] + 1
        if len(ids) > length:
            truncated += 1
            ids, weights = ids[-length:], weights[-length:]
        samples.append((torch.tensor(ids[:-1]), torch.tensor(ids[1:]), torch.tensor(weights[1:])))
    return samples, truncated


def batch(samples, indices, device):
    length = max(len(samples[i][0]) for i in indices)
    x = torch.full((len(indices), length), PAD, dtype=torch.long)
    y = x.clone()
    weight = torch.zeros((len(indices), length))
    for row, i in enumerate(indices):
        sx, sy, sw = samples[i]
        x[row, :len(sx)], y[row, :len(sy)], weight[row, :len(sw)] = sx, sy, sw
    return x.to(device), y.to(device), weight.to(device)


def objective(model, tensors_, indices, device):
    x, y, weights = batch(tensors_, indices, device)
    logits, _ = model(x)
    ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), y, reduction="none")
    return (ce * weights).sum(), weights.sum()


def evaluate(model, samples, device, batch_size=64):
    model.eval()
    total, count = 0.0, 0.0
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            value, n = objective(model, samples, list(range(start, min(start + batch_size, len(samples)))), device)
            total += value.item()
            count += n.item()
    return total / count


def train(config):
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config.get("threads", 1))
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    device = config.get("device", "cpu")
    out = ROOT / "runs/phase2" / config["name"]
    out.mkdir(parents=True, exist_ok=True)
    if config.get("short_responses", False):
        pool = [r for r in load("train") if all(len(t["text"]) <= 64 for t in r["turns"] if t["role"] == "assistant")]
        if len(pool) < config["size"]:
            raise ValueError("short-response pool smaller than requested size")
        train_rows = pool[:config["size"]]
    else:
        train_rows = load("train", config["size"])
    # Fixed validation subset, never fixed quality test prompts, for selection.
    val_rows = load("validation")[:config.get("validation_limit", 256)]
    train_samples, truncated = tensors(train_rows, config)
    response_config = dict(config, user_loss_weight=0.0, multi_turn=True, sequence_length=256, last_response_only=False)
    val_samples, val_truncated = tensors(val_rows, response_config)
    model = LanguageModel(config["hidden"], config.get("architecture", "gru"), config.get("embedding", 0), config["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config.get("weight_decay", .01))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=3, min_lr=1e-5) if config["scheduler"] == "plateau" else None
    random_ = random.Random(seed)
    curve, best, best_epoch, best_state = [], float("inf"), 0, None
    steps, max_gradient, clipped = 0, 0.0, 0
    started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        # Length buckets reduce padding without mixing source partitions.
        order = list(range(len(train_samples)))
        random_.shuffle(order)
        buckets = [order[i:i + config["batch_size"] * 10] for i in range(0, len(order), config["batch_size"] * 10)]
        batches = []
        for bucket in buckets:
            bucket.sort(key=lambda i: len(train_samples[i][0]))
            batches.extend(bucket[j:j + config["batch_size"]] for j in range(0, len(bucket), config["batch_size"]))
        random_.shuffle(batches)
        total, count = 0.0, 0.0
        for indices in batches:
            optimizer.zero_grad(set_to_none=True)
            value, n = objective(model, train_samples, indices, device)
            loss = value / n
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip"] if config["clip"] > 0 else float("inf"))
            if not torch.isfinite(norm):
                raise ValueError("nonfinite gradient")
            max_gradient = max(max_gradient, norm.item())
            clipped += int(config["clip"] > 0 and norm.item() > config["clip"])
            optimizer.step()
            steps += 1
            total += value.item()
            count += n.item()
        val = evaluate(model, val_samples, device)
        curve.append(dict(epoch=epoch, steps=steps, train_ce=total/count, validation_response_ce=val, lr=optimizer.param_groups[0]["lr"], seconds=time.perf_counter()-started))
        if val < best - config.get("min_delta", .001):
            best, best_epoch = val, epoch
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save(dict(config=config, state=best_state), out/"best.pt")
        if scheduler is not None:
            scheduler.step(val)
        if epoch == 1 or epoch % 5 == 0:
            print(config["name"], curve[-1], flush=True)
        if epoch - best_epoch >= config["patience"]:
            break
    elapsed = time.perf_counter() - started
    model.load_state_dict(best_state)
    test_rows = load("test")[:config.get("test_limit", 256)]
    test_samples, test_truncated = tensors(test_rows, response_config)
    test = evaluate(model, test_samples, device)
    h = config["hidden"]
    gates = 4 if config.get("architecture", "gru") == "lstm" else 3
    report = dict(config=config, parameters=sum(p.numel() for p in model.parameters()), fp32_parameter_bytes=sum(p.numel()*4 for p in model.parameters()),
                  zinn_int8_file_bytes=(32+3*h*(49+8)+3*h*(h+8)+49*(h+8)) if gates == 3 else None, inference_macs_per_token=gates*h*h+49*h,
                  source_dialogues=len({r["group"] for r in train_rows}), training_records=len(train_rows),
                  train_effective_tokens=sum(len(s[0]) for s in train_samples), train_target_weight_sum=sum(s[2].sum().item() for s in train_samples),
                  train_sequences_truncated=truncated, validation_sequences_truncated=val_truncated, test_sequences_truncated=test_truncated,
                  best_epoch=best_epoch, executed_epochs=len(curve), steps=steps, seconds=elapsed, validation_response_ce=best, test_response_ce=test, test_response_ppl=math.exp(test),
                  gradient_max_before_clip=max_gradient, clipped_steps=clipped, early_stopped=len(curve)<config["epochs"],
                  torch=str(torch.__version__), numpy=np.__version__, device=device,
                  dataset_sha256={s:sha(ROOT/"datasets/phase2"/(s+".jsonl")) for s in ("train","validation","test")},
                  evaluation_set_sha256=sha(ROOT/"research/phase2/evaluation-set.json"))
    torch.save(dict(config=config, state=best_state, report=report), out/"best.pt")
    destination = ROOT/"research/phase2/results"/config["name"]
    destination.mkdir(parents=True, exist_ok=True)
    for path in (out, destination):
        (path/"training.json").write_text(json.dumps(report, indent=2)+"\n")
        (path/"curve.json").write_text(json.dumps(curve, indent=2)+"\n")
    print(config["name"], "DONE", best, test, "seconds", elapsed, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train(json.loads(Path(args.config).read_text()))
