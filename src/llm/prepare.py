"""
Turn raw documents into the token files the trainer reads.

    python3 -m src.llm.prepare --input src/data/code_real_train.jsonl --field auto --out src/data/llm_code \
        --merges 1000 --val-fraction 0.05

Input: a .txt file (documents separated by a line holding only "<doc>" or, with --split-blank, by blank lines),
or a .jsonl file (one JSON object per line; --field names the text key, or "auto" joins src + newline + tgt).
Output (in --out, a prefix):  <out>_train.npy, <out>_val.npy, <out>_vocab.json

The split is by DOCUMENT (never inside one), so validation text is genuinely unseen. Between documents the
stream gets an <eos> token; at generation time <eos> means "this document is finished".
"""
import argparse
import json

import numpy as np

from ..text import BPETokenizer, ByteBPETokenizer, Vocab, WordTokenizer


def read_documents(path: str, field: str = "auto", split_blank: bool = False) -> list:
    if path.endswith(".jsonl"):
        docs = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if field == "auto":
                    docs.append(rec["src"].rstrip("\n") + "\n" + rec["tgt"].strip("\n") + "\n" if "src" in rec else rec["text"])
                else:
                    docs.append(rec[field])
        return docs
    text = open(path, encoding="utf-8").read()
    parts = text.split("\n\n") if split_blank else text.split("\n<doc>\n")
    return [p.strip("\n") + "\n" for p in parts if p.strip()]


def build_streams(docs: list, vocab: Vocab, val_fraction: float, seed: int = 0):
    """Encode, shuffle by document, split, and join each side into one stream with <eos> after every document."""
    order = np.random.default_rng(seed).permutation(len(docs))
    n_val = max(1, int(len(docs) * val_fraction)) if val_fraction > 0 else 0
    val_idx, train_idx = set(order[:n_val].tolist()), order[n_val:]

    def stream(indices):
        ids = []
        for i in indices:
            ids.extend(vocab.encode(docs[i]))
            ids.append(vocab.eos_id)
        return np.array(ids, dtype=np.int32)

    return stream(train_idx), stream(sorted(val_idx))


def make_vocab(docs: list, tokenizer: str, merges: int) -> Vocab:
    if tokenizer == "byte_bpe":
        tok = ByteBPETokenizer.train(docs, merges)
    elif tokenizer == "bpe":
        tok = BPETokenizer.train(docs, merges)
    else:
        tok = WordTokenizer()
    return Vocab.build(docs, tokenizer=tok)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True, help="output prefix, e.g. src/data/llm_code")
    ap.add_argument("--field", default="auto")
    ap.add_argument("--split-blank", action="store_true")
    ap.add_argument("--tokenizer", choices=["word", "bpe", "byte_bpe"], default="byte_bpe")
    ap.add_argument("--merges", type=int, default=1000)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    docs = read_documents(a.input, a.field, a.split_blank)
    vocab = make_vocab(docs, a.tokenizer, a.merges)
    train, val = build_streams(docs, vocab, a.val_fraction, a.seed)
    np.save(a.out + "_train.npy", train)
    np.save(a.out + "_val.npy", val)
    vocab.save(a.out + "_vocab.json")
    print(f"{len(docs)} documents, vocab {len(vocab)}, train {len(train):,} tokens, val {len(val):,} tokens")


if __name__ == "__main__":
    main()
