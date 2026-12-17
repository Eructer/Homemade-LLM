"""
Continue a prompt with a trained model.

    python3 -m src.llm.generate --model src/models/llm_code --prompt 'def add(x, y):' --temperature 0.7 --top-k 20
"""
import argparse

import numpy as np

from ..text import Vocab
from .model import GPT


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="checkpoint prefix used by train.py (without .npz)")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-new", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    model = GPT.load(a.model + ".npz")
    vocab = Vocab.load(a.model + ".vocab.json")
    # An empty prompt starts a fresh document, which the model saw as "after <eos>"
    prompt = vocab.encode(a.prompt) if a.prompt else [vocab.eos_id]
    rng = np.random.default_rng(a.seed)
    new = model.generate(prompt, a.max_new, a.temperature, a.top_k, stop_id=vocab.eos_id, rng=rng)
    print(a.prompt + vocab.decode(new))


if __name__ == "__main__":
    main()
