import numpy as np


def choose_next(probs: np.ndarray, temperature: float, top_k: int, rng: np.random.Generator) -> np.ndarray:
    """
    Pick one token id per row of probs (batch, vocab).

    temperature : 0 picks the most likely token (greedy, always the same). Above 0 it samples:
                  1.0 follows the model's own probabilities, lower is more conservative, higher more random.
    top_k       : when sampling, only the k most likely tokens are possible.
    """
    if temperature <= 0:
        return np.argmax(probs, axis=-1)

    # Temperature means p ** (1 / T), renormalized. Done in log space for stability.
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
    if top_k is not None and top_k < logits.shape[-1]:
        cutoff = np.sort(logits, axis=-1)[:, -top_k][:, None]
        logits = np.where(logits < cutoff, -np.inf, logits)
    logits = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=-1, keepdims=True)

    # Inverse-CDF sampling, one draw per row
    draws = rng.random((p.shape[0], 1))
    return np.minimum((np.cumsum(p, axis=-1) < draws).sum(axis=-1), p.shape[-1] - 1)
