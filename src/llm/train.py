"""
Train the decoder-only model on a token stream made by prepare.py.

    python3 -m src.llm.train --train src/data/llm_code_train.npy --val src/data/llm_code_val.npy \
        --vocab src/data/llm_code_vocab.json --out src/models/llm_code --steps 2000

Training is counted in STEPS (one step = one batch of random windows), not epochs: with a big text stream you
never loop over it in order. Resume an interrupted run with --resume (same --out); the weights, the Adam
state and the step counter come back, and the run continues as if it had never stopped.
"""
import argparse
import json
import math
import os
import shutil
import time

import numpy as np

from ..text import Vocab
from .data import eval_batches, get_batch, load_tokens
from .model import GPT, GPTConfig


def learning_rate(step: int, max_lr: float, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    """Linear warmup to max_lr, then cosine decay down to max_lr * min_ratio at the last step."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return max_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def evaluate(model: GPT, tokens: np.ndarray, batch_size: int, block_size: int, num_batches: int) -> float:
    """Mean loss over fixed validation windows."""
    losses = [model.loss(model.forward(x), y) for x, y in eval_batches(tokens, batch_size, block_size, num_batches)]
    return float(np.mean(losses))


def save_checkpoint(model: GPT, prefix: str, step: int) -> None:
    model.save(prefix + ".npz")
    np.savez(prefix + ".opt.npz", **model.optimizer_state())
    with open(prefix + ".state.json", "w") as f:
        json.dump({"step": step}, f)


def load_checkpoint(prefix: str):
    """Returns (model, step). Adam state is restored too."""
    model = GPT.load(prefix + ".npz")
    with np.load(prefix + ".opt.npz") as opt:
        model.load_optimizer_state({k: opt[k] for k in opt.files})
    with open(prefix + ".state.json") as f:
        return model, json.load(f)["step"]


def run(model, train_tokens, val_tokens, steps, batch_size, max_lr, warmup=100, seed=0, start_step=0,
        eval_every=200, eval_batches_n=8, log_every=50, save_every=0, out=None, log=print) -> dict:
    """
    The training loop. Each step draws its batch from default_rng([seed, step]), so a run resumed at step k
    sees exactly the batches an uninterrupted run would have seen.
    Returns {"train_loss": last logged loss, "val_loss": last val loss or None, "tokens_per_sec": float}.
    """
    block = model.config.block_size
    last_val, running, running_n = None, 0.0, 0
    t0, tokens_seen = time.time(), 0
    tokens_per_sec = 0.0
    for step in range(start_step, steps):
        x, y = get_batch(train_tokens, batch_size, block, np.random.default_rng([seed, step]))
        lr = learning_rate(step, max_lr, warmup, steps)
        probs = model.forward(x)
        loss = model.loss(probs, y)
        model.backward(y, lr)

        running, running_n, tokens_seen = running + loss, running_n + 1, tokens_seen + x.size
        done = step + 1
        if log_every and done % log_every == 0:
            tokens_per_sec = tokens_seen / (time.time() - t0)
            log(f"step {done:>6}/{steps}  loss {running / running_n:.4f}  lr {lr:.2e}  {tokens_per_sec:,.0f} tokens/s")
            running, running_n = 0.0, 0
        if val_tokens is not None and eval_every and (done % eval_every == 0 or done == steps):
            last_val = evaluate(model, val_tokens, batch_size, block, eval_batches_n)
            log(f"step {done:>6}  val loss {last_val:.4f}  perplexity {math.exp(last_val):.2f}")
        if out and save_every and done % save_every == 0:
            save_checkpoint(model, out, done)

    if out:
        save_checkpoint(model, out, steps)
    elapsed = time.time() - t0
    tokens_per_sec = tokens_seen / elapsed if elapsed > 0 else 0.0
    return {"train_loss": running / running_n if running_n else None, "val_loss": last_val, "tokens_per_sec": tokens_per_sec}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default=None)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out", required=True, help="checkpoint prefix, e.g. src/models/llm_code")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sample", default="", help="prompt to continue after training, to eyeball the result")
    a = ap.parse_args()

    vocab = Vocab.load(a.vocab)
    train_tokens = load_tokens(a.train)
    val_tokens = load_tokens(a.val) if a.val else None

    if a.resume and os.path.exists(a.out + ".opt.npz"):
        model, start = load_checkpoint(a.out)
        print(f"resumed {a.out} at step {start}")
    else:
        model = GPT(GPTConfig(vocab_size=len(vocab), d_model=a.d_model, num_heads=a.heads, num_layers=a.layers, num_loops=a.loops,
                              block_size=a.block_size, seed=a.seed))
        start = 0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    shutil.copyfile(a.vocab, a.out + ".vocab.json")
    print(f"{model.num_parameters():,} parameters, {len(train_tokens):,} training tokens, vocab {len(vocab)}")

    result = run(model, train_tokens, val_tokens, a.steps, a.batch_size, a.lr, a.warmup, a.seed, start,
                 a.eval_every, a.eval_batches, a.log_every, a.save_every, a.out)
    print(f"done. {result['tokens_per_sec']:,.0f} tokens/s")

    if a.sample is not None and a.sample != "":
        ids = model.generate(vocab.encode(a.sample), 80, temperature=0.8, top_k=20, stop_id=vocab.eos_id)
        print("--- sample ---")
        print(a.sample + vocab.decode(ids))


if __name__ == "__main__":
    main()
