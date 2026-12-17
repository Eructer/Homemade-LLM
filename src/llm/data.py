import numpy as np


def load_tokens(path: str) -> np.ndarray:
    """A .npy file holding one long 1D array of token ids (documents joined with <eos> between them)."""
    return np.load(path)


def get_batch(tokens: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator):
    """
    Random training windows. Each row of x is block_size consecutive tokens; the same row of y is the same
    window moved one token to the right, so y[b, t] is the token that follows x[b, t].
    """
    starts = rng.integers(0, len(tokens) - block_size - 1, size=batch_size)
    x = np.stack([tokens[s: s + block_size] for s in starts])
    y = np.stack([tokens[s + 1: s + block_size + 1] for s in starts])
    return x.astype(int), y.astype(int)


def eval_batches(tokens: np.ndarray, batch_size: int, block_size: int, num_batches: int):
    """
    The same windows every time (evenly spread over the stream), so validation losses from different runs,
    steps or machines are comparable.
    """
    limit = len(tokens) - block_size - 1
    count = batch_size * num_batches
    starts = np.linspace(0, limit - 1, count).astype(int)
    for i in range(num_batches):
        s = starts[i * batch_size: (i + 1) * batch_size]
        x = np.stack([tokens[j: j + block_size] for j in s])
        y = np.stack([tokens[j + 1: j + block_size + 1] for j in s])
        yield x.astype(int), y.astype(int)
