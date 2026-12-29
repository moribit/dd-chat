"""Group-level deterministic split: paraphrases in one family never cross splits."""
import hashlib, json
from pathlib import Path
from training.tokenizer import conversation
ROOT = Path(__file__).resolve().parents[1]
def load():
    rows = [json.loads(x) for x in (ROOT/"datasets/samples/pilot.jsonl").read_text().splitlines()]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids): raise ValueError("duplicate ID")
    seen = {}
    for r in rows:
        if not r["turns"] or len(r["turns"]) % 2: raise ValueError("conversation must contain user/assistant pairs")
        for i,turn in enumerate(r["turns"]):
            if turn["role"] != ("user" if i % 2 == 0 else "assistant"): raise ValueError("invalid role sequence")
            if not isinstance(turn["text"], str): raise ValueError("turn text must be a string")
        key = tuple(conversation(r["turns"]))
        if key in seen: raise ValueError("duplicate normalized conversation")
        seen[key] = r["group"]
    groups = sorted({r["group"] for r in rows}, key=lambda g: hashlib.sha256(("dd-chat-42:"+g).encode()).digest())
    n = len(groups)
    mapping = {g: "train" if i < int(n*.75) else "validation" if i < int(n*.875) else "test" for i,g in enumerate(groups)}
    return {s:[r for r in rows if mapping[r["group"]] == s] for s in ("train","validation","test")}
if __name__ == "__main__":
    for name,rows in load().items(): print(name, len(rows), "conversations", len({r["group"] for r in rows}), "groups")
