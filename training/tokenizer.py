"""Fixed character vocabulary, shared with src/tokenizer.zig."""
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,?!'"
PAD, BOS, EOS, UNK, USER, ASSISTANT, TURN_END = range(7)
VOCAB = 7 + len(CHARS)
def normalize(text):
    text = "".join(chr(ord(c)-32) if "a" <= c <= "z" else c for c in text)
    return " ".join(c for c in text.replace("\t", " ").replace("\r", " ").replace("\n", " ").split(" ") if c)
def encode(text, max_length=128):
    text = normalize(text)
    if len(text) > max_length:
        raise ValueError("input exceeds normalized character limit")
    return [7 + CHARS.index(c) if c in CHARS else UNK for c in text]
def decode(ids):
    return "".join(CHARS[i-7] for i in ids if 7 <= i < VOCAB)
def conversation(turns):
    ids = [BOS]
    for turn in turns:
        ids += [USER if turn["role"] == "user" else ASSISTANT] + encode(turn["text"]) + [TURN_END]
    return ids + [EOS]
