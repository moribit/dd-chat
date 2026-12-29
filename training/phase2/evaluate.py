"""FP32 generation on the precommitted suite. No model services or answer lookup."""
import argparse
from collections import Counter
import difflib
import hashlib
import json
from pathlib import Path
import re
import time
import torch
from training.architectures.recurrent import LanguageModel
from training.tokenizer import encode, decode, BOS, USER, ASSISTANT, TURN_END, EOS, VOCAB
from training.phase2.data import ROOT, load


def checkpoint(path):
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        obj = torch.load(path, map_location="cpu", weights_only=True)
    cfg = obj["config"]
    model = LanguageModel(cfg["hidden"], cfg.get("architecture", "gru"), cfg.get("embedding", 0), cfg.get("dropout", 0))
    model.load_state_dict(obj["state"])
    model.eval()
    return model, obj


def generate(model, item, seed=None, temperature=.8, top_k=8, max_length=64):
    ids = [BOS]
    for role, text in item["history"]:
        ids += [USER if role == "user" else ASSISTANT] + encode(text) + [TURN_END]
    ids += [USER] + encode(item["prompt"]) + [TURN_END, ASSISTANT]
    rng = torch.Generator(device="cpu").manual_seed(42 if seed is None else seed)
    output, stop = [], "length"
    start = time.perf_counter()
    with torch.no_grad():
        logits, state = model(torch.tensor([ids]))
        for _ in range(max_length):
            scores = logits[0, -1].clone()
            scores[[0, 1, 3, 4, 5]] = -float("inf")
            if seed is None:
                token = int(scores.argmax())
            else:
                values, indices = torch.topk(scores / temperature, top_k)
                chosen = int(torch.multinomial(torch.softmax(values, 0), 1, generator=rng))
                token = int(indices[chosen])
            if token in (EOS, TURN_END):
                stop = "model"
                break
            output.append(token)
            # All model outputs are retained; no artificial repeat stop hides degeneracy.
            logits, state = model(torch.tensor([[token]]), state)
    return decode(output), stop, time.perf_counter() - start


def evaluate(path, label=None):
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    model, obj = checkpoint(path)
    name = label or obj["config"]["name"]
    suite_path = ROOT/"research/phase2/evaluation-set.json"
    suite = json.loads(suite_path.read_text())
    train_rows = load("train", obj["config"]["size"]) if "size" in obj["config"] else []
    if obj["config"].get("short_responses", False):
        train_rows = [r for r in load("train") if all(len(t["text"]) <= 64 for t in r["turns"] if t["role"] == "assistant")][:obj["config"]["size"]]
    if not train_rows:
        from training.dataset import load as legacy_load
        train_rows = legacy_load()["train"]
    replies = [t["text"] for r in train_rows for t in r["turns"] if t["role"] == "assistant"]
    # Indexed exact/character-gram shortlist, then true SequenceMatcher over candidates.
    index = {}
    for j, text in enumerate(replies):
        for word in sorted(set(text.split())):
            index.setdefault(word, set()).add(j)
    word_set = {w for t in replies for w in re.findall(r"[A-Z]+(?:'[A-Z]+)?", t)}
    results = []
    for item in suite["items"]:
        for seed in [None] + suite["generation_seeds"]:
            reply, stop, seconds = generate(model, item, seed)
            tokens = re.findall(r"[A-Z]+(?:'[A-Z]+)?", reply)
            matches = Counter(j for word in sorted(set(reply.split())) for j in sorted(index.get(word, ())))
            candidates = [j for j, _ in matches.most_common(64)]
            similarity = max((difflib.SequenceMatcher(None, reply, replies[j]).ratio() for j in candidates), default=0)
            triples = [reply[i:i+3] for i in range(max(0, len(reply)-2))]
            results.append(dict(run=name, training_seed=obj["config"]["seed"], case_id=item["id"], category=item["category"],
                                history=item["history"], prompt=item["prompt"], criterion=item["criterion"],
                                decoding="greedy" if seed is None else "temperature", generation_seed=seed,
                                reply=reply, stop=stop, seconds=seconds, exact_training_reply=reply in replies,
                                nearest_training_reply_similarity_approx=similarity,
                                output_word_fraction_seen_in_training=sum(t in word_set for t in tokens)/max(1,len(tokens)),
                                repeated_character_trigram_fraction=1-len(set(triples))/max(1,len(triples)) if triples else 0,
                                relevance=None, fluency=None, evaluator=None))
    out = ROOT/"research/phase2/results"/name
    out.mkdir(parents=True, exist_ok=True)
    (out/"generations.jsonl").write_text("".join(json.dumps(r)+"\n" for r in results))
    report = dict(name=name, checkpoint=str(Path(path).relative_to(ROOT)) if Path(path).is_absolute() else str(path),
                  checkpoint_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                  evaluation_set_sha256=hashlib.sha256(suite_path.read_bytes()).hexdigest(),
                  count=len(results), model_stop_rate=sum(r["stop"]=="model" for r in results)/len(results),
                  empty_fraction=sum(not r["reply"] for r in results)/len(results),
                  exact_training_reply_fraction=sum(r["exact_training_reply"] for r in results)/len(results),
                  seen_word_fraction=sum(r["output_word_fraction_seen_in_training"] for r in results)/len(results),
                  repeated_trigram_fraction=sum(r["repeated_character_trigram_fraction"] for r in results)/len(results),
                  relevance=None, fluency=None, semantic_quality_status="not scored; automatic metrics do not establish quality")
    (out/"generation-metrics.json").write_text(json.dumps(report, indent=2)+"\n")
    print(name, {k:v for k,v in report.items() if k not in ("checkpoint_sha256", "evaluation_set_sha256")}, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--label")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.label)
