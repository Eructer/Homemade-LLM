import numpy as np


def positional_encoding(seq_len: int, d_model: int, n: float = 10_000.0) -> np.ndarray:
    """
    Sinusoidal position encoding, shape (seq_len, d_model).

    P[pos, 2j]   = sin(pos / n^(2j/d_model))
    P[pos, 2j+1] = cos(pos / n^(2j/d_model))

    Fixed (no parameters), so it needs no backward pass: the gradient passes
    straight through the addition.
    """
    if d_model % 2 != 0:
        raise ValueError("d_model must be even for sinusoidal positional encoding")

    pos = np.arange(seq_len)[:, None]
    j = np.arange(d_model // 2)[None, :]
    angles = pos / np.power(n, 2 * j / d_model)

    P = np.zeros((seq_len, d_model))
    P[:, 0::2] = np.sin(angles)
    P[:, 1::2] = np.cos(angles)
    return P
