"""
Checks for the decoder-only model. Run from the project root:

    python3 -m src.llm.test_llm

Gradient tests compare the hand-written backward pass with a numerical derivative of the loss
(nudge one weight up and down, see how the loss moves). A mismatch means a backward bug.
"""
import os
import tempfile

import numpy as np

from .data import eval_batches, get_batch
from .model import GPT, GPTConfig
from .prepare import build_streams, make_vocab
from .sampling import choose_next
from .train import learning_rate, load_checkpoint, run, save_checkpoint


def small_model(seed=0, vocab=23, layers=2):
    return GPT(GPTConfig(vocab_size=vocab, d_model=16, num_heads=2, num_layers=layers, block_size=12, seed=seed))


def batch(vocab=23, b=3, t=9, seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(0, vocab, (b, t)), rng.integers(0, vocab, (b, t))


def numeric_grad(model, x, y, array, index, eps=1e-5):
    old = array[index]
    array[index] = old + eps
    up = model.loss(model.forward(x), y)
    array[index] = old - eps
    down = model.loss(model.forward(x), y)
    array[index] = old
    return (up - down) / (2 * eps)


def test_initial_loss():
    m = small_model(vocab=200)
    x, y = batch(vocab=200)
    loss = m.loss(m.forward(x), y)
    assert abs(loss - np.log(200)) < 0.3, loss
    print(f"ok  initial loss {loss:.3f} is near ln(vocab) = {np.log(200):.3f}")


def test_causality():
    """Changing a later token must not change the predictions at earlier positions."""
    m = small_model()
    x, _ = batch()
    before = m.forward(x).copy()
    x2 = x.copy()
    x2[:, 5:] = (x2[:, 5:] + 1) % 23
    after = m.forward(x2)
    assert np.allclose(before[:, :5], after[:, :5])
    assert not np.allclose(before[:, 5:], after[:, 5:])
    print("ok  causal: future tokens do not affect earlier predictions")


def test_gradients():
    m = small_model()
    x, y = batch()
    m.forward(x)
    m.backward(y, 0.0)  # learning rate 0: computes gradients, changes nothing

    worst = 0.0
    rng = np.random.default_rng(3)
    checks = [("embedding", m.embedding.weights, m.embedding.grad)]
    for i, blk in enumerate(m.blocks):
        for name in ("w_q", "w_k", "w_v", "w_o"):
            checks.append((f"block{i}.{name}", blk.attention.params()[name], blk.attention.grads[name]))
    for label, arr, grad in checks:
        for _ in range(6):
            idx = tuple(rng.integers(0, s) for s in arr.shape)
            num = numeric_grad(m, x, y, arr, idx)
            err = abs(num - grad[idx]) / max(1e-8, abs(num) + abs(grad[idx]))
            worst = max(worst, err if abs(num) > 1e-7 else 0.0)
            assert abs(num - grad[idx]) < 1e-6 + 1e-4 * abs(num), (label, idx, num, grad[idx])
    print(f"ok  numerical gradients match (embedding and every attention weight, worst rel. err {worst:.1e})")


def test_batch_window():
    tokens = np.arange(1000)
    x, y = get_batch(tokens, 4, 10, np.random.default_rng(0))
    assert x.shape == y.shape == (4, 10) and np.all(y == x + 1)
    a = [b for b in eval_batches(tokens, 2, 10, 3)]
    b = [b for b in eval_batches(tokens, 2, 10, 3)]
    assert all(np.array_equal(p[0], q[0]) for p, q in zip(a, b))
    print("ok  windows: y is x shifted by one; eval windows are fixed")


def test_save_load_and_resume():
    tokens = np.tile(np.arange(5, 20), 40)
    kw = dict(batch_size=4, max_lr=1e-2, warmup=3, log_every=0, eval_every=0, log=lambda *_: None)
    total = 12

    unbroken = small_model()
    run(unbroken, tokens, None, total, **kw)

    # Train 6 of the 12 steps by hand (same schedule, same batches), checkpoint, reload, finish the rest
    half = small_model()
    for s in range(6):
        x, y = get_batch(tokens, 4, half.config.block_size, np.random.default_rng([0, s]))
        half.loss(half.forward(x), y)
        half.backward(y, learning_rate(s, 1e-2, 3, total))
    with tempfile.TemporaryDirectory() as d:
        prefix = os.path.join(d, "m")
        save_checkpoint(half, prefix, 6)
        resumed, step = load_checkpoint(prefix)
    assert step == 6
    run(resumed, tokens, None, total, start_step=step, **kw)

    for name, arr in unbroken.params().items():
        assert np.allclose(arr, resumed.params()[name], atol=1e-10), name
    print("ok  save/load round trip; resuming from a checkpoint gives identical weights to an unbroken run")


def test_learns_pattern():
    tokens = np.tile(np.arange(3, 11), 100)  # 3 4 5 ... 10 3 4 5 ...
    m = small_model(vocab=12)
    result = run(m, tokens, tokens, 150, 8, 1e-2, warmup=10, log_every=0, eval_every=150, log=lambda *_: None)
    assert result["val_loss"] < 0.3, result
    out = m.generate([3, 4, 5], 8, temperature=0.0)
    assert out == [6, 7, 8, 9, 10, 3, 4, 5], out
    print(f"ok  learns a repeating pattern (val loss {result['val_loss']:.3f}) and continues it greedily")


def test_generation_matches_forward():
    m = small_model()
    ids = m.generate([1, 2, 3], 5, temperature=0.0)
    seq = [1, 2, 3]
    for _ in range(5):
        seq.append(int(np.argmax(m.forward(np.array([seq]))[0, -1])))
    assert seq[3:] == ids
    long = m.generate(list(range(10)), 10, temperature=0.0)  # context grows past block_size 12
    assert len(long) == 10
    print("ok  generate() = repeated argmax of forward(); works past block_size")


def test_sampling():
    probs = np.array([[0.1, 0.6, 0.3]])
    assert choose_next(probs, 0.0, None, np.random.default_rng(0))[0] == 1
    draws = [choose_next(probs, 1.0, 1, np.random.default_rng(s))[0] for s in range(20)]
    assert set(draws) == {1}  # top_k=1 is greedy
    print("ok  sampling: temperature 0 and top_k=1 are greedy")


def test_lr_schedule():
    assert learning_rate(0, 1.0, 10, 100) < 0.2
    assert abs(learning_rate(10, 1.0, 10, 100) - 1.0) < 1e-9
    assert abs(learning_rate(99, 1.0, 10, 100, 0.1) - 0.1) < 0.01
    print("ok  learning-rate schedule: warmup, peak, cosine decay to 10%")


def test_prepare():
    docs = [f"def f{i}(x):\n    return x + {i}\n" for i in range(40)]
    vocab = make_vocab(docs, "byte_bpe", 30)
    train, val = build_streams(docs, vocab, 0.1)
    assert (train == vocab.eos_id).sum() == 36 and (val == vocab.eos_id).sum() == 4
    assert vocab.unk_id not in train
    print("ok  prepare: document-level split, <eos> between documents, no <unk>")


if __name__ == "__main__":
    test_initial_loss()
    test_causality()
    test_gradients()
    test_batch_window()
    test_save_load_and_resume()
    test_learns_pattern()
    test_generation_matches_forward()
    test_sampling()
    test_lr_schedule()
    test_prepare()
    print("\nall checks passed")
