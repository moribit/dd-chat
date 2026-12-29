"""Pinned, deterministic DailyDialog research preprocessing; no synthetic expansion."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import urllib.request
import zipfile
from training.tokenizer import conversation

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".research/phase2"
OUT = ROOT / "datasets/phase2"
REVISION = "5214b2a66405abf87fd229e5c1007985501ffe3e"
HASHES = {
    "train": "c5179ab5a9a86a77b9d29114087c6b82cc4cb366abea25a43a0c24be761133f7",
    "validation": "1dbcb00a0b4fe709788ce6604b561ba76557c88fe41f049d7899287838f0ec6a",
    "test": "cfffc0bab93a3697c2562a9ee35c4533f0de2a93e86a4e4d3ea45cbde4bea00f",
}
# Frozen operational semantic-category exclusion, applied to entire original dialogues.
RESERVED = {
    "greeting": r"\b(HELLO|HI|HEY|GREETINGS)\b|GOOD (MORNING|AFTERNOON|EVENING)|HOW ARE YOU|NICE TO (SEE|MEET)",
    "identity": r"\b(NAME|NAMED|ROBOT|CHATBOT)\b|WHO ARE YOU",
    "weather": r"\b(WEATHER|RAIN|RAINY|RAINING|STORM|STORMS|SUNNY|FORECAST)\b",
    "gratitude": r"\b(THANK|THANKS|GRATEFUL)\b",
    "astronomy": r"\b(MOON|PLANET|PLANETS|ASTRONOMY|ASTRONAUT|SPACECRAFT)\b",
    "private-observation": r"\b(TEMPERATURE|THERMOMETER)\b",
    "color-memory": r"\b(RED|BLUE|GREEN|YELLOW|COLOR|COLOUR|BAG)\b",
    "pet-memory": r"\b(DOG|DOGS|PIP|PET|PETS)\b",
    "nature": r"\b(TREE|TREES|FOREST|WOODS|LEAF|LEAVES)\b",
    "loneliness": r"\b(LONELY|LONELINESS|ISOLATED)\b|SOME COMPANY",
    "apple-food": r"\b(APPLE|APPLES)\b",
    "farewell": r"GOOD NIGHT|\b(GOODBYE|BYE)\b|SEE YOU (LATER|SOON|TOMORROW)",
    "leisure": r"\b(FUN|HOBBY|HOBBIES|PLAY|PLAYING|LEISURE)\b",
}
PATTERNS = {k: re.compile(v) for k, v in RESERVED.items()}


def canonical(text):
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().upper()
    text = re.sub(r"\s*'\s*", "'", text)
    text = re.sub(r"[;:]", ",", text)
    text = re.sub(r"[^A-Z0-9 .,?!']", " ", text)
    text = re.sub(r"\s+([.,?!])", r"\1", text)
    text = re.sub(r"([.,?!])\1+", r"\1", text)
    return " ".join(text.split())


def concepts(text):
    return [key for key, pattern in PATTERNS.items() if pattern.search(text)]


def key(row):
    return " | ".join(t["text"] for t in row["turns"])


def grams(text):
    words = text.split()
    return set(zip(words, words[1:], words[2:])) or {tuple(words)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download():
    CACHE.mkdir(parents=True, exist_ok=True)
    for split, expected in HASHES.items():
        path = CACHE / (split + ".zip")
        if not path.exists():
            url = f"https://huggingface.co/datasets/roskoN/dailydialog/resolve/{REVISION}/{split}.zip"
            path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
        if sha(path) != expected:
            raise ValueError(f"source checksum mismatch: {split}")


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    suite = json.loads((ROOT / "research/phase2/evaluation-set.json").read_text())
    eval_grams = [grams(canonical(i["prompt"])) for i in suite["items"]]
    original_seen, record_seen = set(), set()
    # Cross-split exact word-trigram Jaccard check; shared-gram index is exhaustive.
    earlier, index = [], defaultdict(set)
    all_stats, exclusions = {}, Counter()
    for split in ("train", "validation", "test"):
        with zipfile.ZipFile(CACHE / (split + ".zip")) as archive:
            lines = archive.read(f"{split}/dialogues_{split}.txt").decode("utf-8").splitlines()
        rows, raw_windows = [], 0
        for number, line in enumerate(lines):
            utterances = [canonical(t) for t in line.split("__eou__") if t.strip()]
            parent_key = tuple(utterances)
            if parent_key in original_seen:
                exclusions[split + ":duplicate-parent"] += 1
                continue
            original_seen.add(parent_key)
            categories = concepts(" ".join(utterances))
            if categories:
                exclusions.update(split + ":reserved:" + c for c in categories)
                continue
            # Non-overlapping windows, at most two user/assistant exchanges.
            for start in range(0, len(utterances) - 1, 4):
                turns = utterances[start:start + 4]
                if len(turns) % 2:
                    turns = turns[:-1]
                raw_windows += 1
                if any(not t or len(t) > 128 for t in turns):
                    exclusions[split + ":length"] += 1
                    continue
                # No exact/near evaluation question in any speaker's utterance.
                if any(len(g & e) / max(1, len(g | e)) >= .65 for g in map(grams, turns) for e in eval_grams):
                    exclusions[split + ":eval-near"] += 1
                    continue
                row = {"id": f"dd2-{split}-{number}-{start}", "group": f"{split}-{number}",
                       "source": "DailyDialog Li et al. 2017; roskoN mirror " + REVISION,
                       "license": "CC-BY-NC-SA-4.0", "source_split": split, "source_start": start,
                       "turns": [{"role": "user" if i % 2 == 0 else "assistant", "text": t} for i, t in enumerate(turns)]}
                text = key(row)
                if text in record_seen:
                    exclusions[split + ":duplicate-window"] += 1
                    continue
                g = grams(text)
                if split != "train":
                    candidates = set()
                    for gram in g:
                        candidates.update(index[gram])
                    if any(len(g & earlier[i]) / len(g | earlier[i]) >= .8 for i in candidates):
                        exclusions[split + ":cross-split-near"] += 1
                        continue
                record_seen.add(text)
                rows.append(row)
        rows.sort(key=lambda r: hashlib.sha256(("phase2-42:" + r["id"]).encode()).digest())
        # Index only at split boundaries; does not pretend within-split near duplicates are removed.
        for row in rows:
            g = grams(key(row)); position = len(earlier); earlier.append(g)
            for gram in g:
                index[gram].add(position)
        path = OUT / (split + ".jsonl")
        path.write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows))
        words = Counter(w for r in rows for t in r["turns"] for w in re.findall(r"[A-Z]+(?:'[A-Z]+)?", t["text"]))
        lengths = sorted(len(t["text"]) for r in rows for t in r["turns"])
        all_stats[split] = {"original_dialogues": len(lines), "raw_eligible_parent_windows": raw_windows,
                            "records": len(rows), "source_dialogues": len({r["group"] for r in rows}),
                            "multi_turn_records": sum(len(r["turns"]) > 2 for r in rows),
                            "word_types": len(words), "word_tokens": sum(words.values()),
                            "utterance_chars": {str(q): lengths[min(len(lengths)-1, int(q*len(lengths)))] for q in (0,.25,.5,.75,.95,1)} if lengths else {},
                            "top_words": words.most_common(50), "sha256": sha(path),
                            "token_count": sum(len(conversation(r["turns"])) for r in rows)}
        print(split, {k:v for k,v in all_stats[split].items() if k not in ("top_words", "utterance_chars")}, flush=True)
    for size in sorted({1000, 5000, 10000, all_stats["train"]["records"]}):
        if size <= all_stats["train"]["records"]:
            rows = load("train", size)
            (OUT / f"subset-{size}-ids.json").write_text(json.dumps([r["id"] for r in rows], indent=2) + "\n")
    report = {"source_revision": REVISION, "source_sha256": HASHES, "license": "CC-BY-NC-SA-4.0",
              "evaluation_set_sha256": sha(ROOT/"research/phase2/evaluation-set.json"),
              "reserved_categories": RESERVED, "splits": all_stats, "exclusions": dict(exclusions),
              "normalization": "ASCII NFKD, uppercase, punctuation/contraction cleanup; max128 chars/utterance",
              "synthetic_records": 0, "near_duplicate_metric": "cross-split word-trigram Jaccard>=0.8",
              "within_split_near_duplicate_rate": None,
              "requested_training_sizes": {str(n): min(n, all_stats['train']['records']) for n in (1000,5000,10000)}}
    (OUT / "statistics.json").write_text(json.dumps(report, indent=2) + "\n")


def load(split, size=None):
    path = OUT / (split + ".jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if size is not None and len(rows) < size:
        raise ValueError(f"requested {size} conversations but only {len(rows)} available")
    return rows if size is None else rows[:size]


def audit_distributions():
    reports = {}
    for split in ("train", "validation", "test"):
        rows = load(split)
        words, chars, lengths = Counter(), Counter(), Counter()
        index, previous = defaultdict(set), []
        pairs, participants = 0, set()
        for i, row in enumerate(rows):
            for turn in row["turns"]:
                words.update(re.findall(r"[A-Z]+(?:'[A-Z]+)?", turn["text"]))
                chars.update(turn["text"])
                lengths[len(turn["text"])] += 1
            g = grams(key(row))
            overlaps = Counter(j for gram in g for j in index[gram])
            for j, overlap in overlaps.items():
                if overlap / (len(g) + len(previous[j]) - overlap) >= .8:
                    pairs += 1
                    participants.update((i, j))
            previous.append(g)
            for gram in g:
                index[gram].add(i)
        reports[split] = dict(records=len(rows), within_split_near_pairs=pairs,
                              records_in_near_pairs=len(participants),
                              within_split_near_record_fraction=len(participants)/len(rows),
                              word_frequencies=dict(words.most_common()),
                              character_frequencies=dict(sorted(chars.items())),
                              utterance_character_histogram=dict(sorted(lengths.items())))
    (OUT/"distributions.json").write_text(json.dumps(reports, indent=2) + "\n")
    statistics_path=OUT/"statistics.json"
    statistics=json.loads(statistics_path.read_text())
    statistics["within_split_near_duplicate_rate"]={k:v["within_split_near_record_fraction"] for k,v in reports.items()}
    statistics["within_split_near_pairs"]={k:v["within_split_near_pairs"] for k,v in reports.items()}
    statistics_path.write_text(json.dumps(statistics,indent=2)+"\n")


def audit_subsets():
    rows=load("train")
    records={}
    for size in sorted({1000,5000,len(rows)}):
        if size>len(rows):
            continue
        subset=rows[:size]
        words=Counter(w for r in subset for t in r["turns"] for w in re.findall(r"[A-Z]+(?:'[A-Z]+)?",t["text"]))
        lengths={}
        for role in ("user","assistant"):
            values=sorted(len(t["text"]) for r in subset for t in r["turns"] if t["role"]==role)
            lengths[role]=dict(mean=sum(values)/len(values),minimum=min(values),median=values[len(values)//2],maximum=max(values),histogram=dict(Counter(values)))
        records[str(size)]=dict(records=size,source_dialogues=len({r["group"] for r in subset}),
                                multi_turn_records=sum(len(r["turns"])>2 for r in subset),
                                word_types=len(words),word_tokens=sum(words.values()),top_words=words.most_common(30),
                                lengths=lengths,source_file_sha256=sha(OUT/"train.jsonl"))
    (OUT/"subset-statistics.json").write_text(json.dumps(records,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        download()
    else:
        for split, expected in HASHES.items():
            if sha(CACHE/(split+'.zip')) != expected:
                raise ValueError('source mismatch')
    prepare()
    audit_distributions()
    audit_subsets()
