import numpy as np

from .Optim import Adam


class MultiHeadAttention:
    """
    Multi-head scaled dot-product attention with a manual backward pass.

    Used for self-attention (x_q is x_kv), masked self-attention (pass a causal
    mask) and cross-attention (queries from the decoder, keys/values from the
    encoder output). The query and key/value sequences may have different
    lengths.

    Shapes:
        x_q  : (batch, seq_q,  d_model)
        x_kv : (batch, seq_kv, d_model)
        out  : (batch, seq_q,  d_model)
    """

    def __init__(self, num_heads: int, d_model: int, rng: np.random.Generator = None):
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.num_heads = num_heads
        self.d_model = d_model
        self.d_k = d_model // num_heads

        rng = rng if rng is not None else np.random.default_rng()
        scale = 1.0 / np.sqrt(d_model)

        self.w_q = rng.normal(size=(d_model, d_model)) * scale
        self.w_k = rng.normal(size=(d_model, d_model)) * scale
        self.w_v = rng.normal(size=(d_model, d_model)) * scale
        self.w_o = rng.normal(size=(d_model, d_model)) * scale

        self._adam = Adam()
        self._cache = None
        self.grads = {}

    @staticmethod
    def causal_mask(seq_len: int) -> np.ndarray:
        """(seq_len, seq_len) matrix: 0 on and below the diagonal, -inf above it."""
        return np.triu(np.full((seq_len, seq_len), -np.inf), k=1)

    @staticmethod
    def padding_mask(ids: np.ndarray, pad_id: int) -> np.ndarray:
        """
        ids: (batch, seq) token ids. Returns (batch, 1, 1, seq): 0 for real
        tokens, -inf for padding, to be used as a key mask so that no query
        attends to padded positions.
        """
        return np.where(ids == pad_id, -np.inf, 0.0)[:, None, None, :]

    def forward(self, x_q: np.ndarray, x_kv: np.ndarray = None, mask: np.ndarray = None) -> np.ndarray:
        """
        mask: optional array added to the scores before the softmax (0 = keep,
              -inf = block). Must broadcast to (batch, heads, seq_q, seq_kv),
              e.g. causal_mask (seq_q, seq_kv) or padding_mask (batch, 1, 1, seq_kv).
        """
        if x_kv is None:
            x_kv = x_q

        q = self._split(x_q @ self.w_q)   # (batch, heads, seq_q,  d_k)
        k = self._split(x_kv @ self.w_k)  # (batch, heads, seq_kv, d_k)
        v = self._split(x_kv @ self.w_v)  # (batch, heads, seq_kv, d_k)

        # Scaled dot-product attention
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(self.d_k)  # (batch, heads, seq_q, seq_kv)
        if mask is not None:
            scores = scores + mask

        weights = self._softmax(scores)
        head_out = np.matmul(weights, v)  # (batch, heads, seq_q, d_k)

        concat = self._merge(head_out)    # (batch, seq_q, d_model)
        out = concat @ self.w_o

        self._cache = {
            "x_q": x_q, "x_kv": x_kv,
            "q": q, "k": k, "v": v,
            "weights": weights, "concat": concat,
        }
        return out

    def backward(self, d_out: np.ndarray, learning_rate: float):
        """
        Returns (d_x_q, d_x_kv): gradients w.r.t. the query input and the
        key/value input. For self-attention the caller adds them together.
        Weights are updated with Adam (use learning_rate=0 to only compute
        gradients; they are left in self.grads).
        """
        c = self._cache
        x_q, x_kv = c["x_q"], c["x_kv"]
        q, k, v = c["q"], c["k"], c["v"]
        weights, concat = c["weights"], c["concat"]

        # Weight gradients sum over the batch and sequence axes, so flatten them
        flat = lambda t: t.reshape(-1, t.shape[-1])

        # Output projection
        d_concat = d_out @ self.w_o.T
        d_w_o = flat(concat).T @ flat(d_out)
        d_head_out = self._split(d_concat)  # (batch, heads, seq_q, d_k)

        # head_out = weights @ v
        d_weights = np.matmul(d_head_out, np.swapaxes(v, -1, -2))  # (batch, heads, seq_q, seq_kv)
        d_v = np.matmul(np.swapaxes(weights, -1, -2), d_head_out)  # (batch, heads, seq_kv, d_k)

        # Softmax, then the 1/sqrt(d_k) scale. Masked entries have weight 0,
        # so their gradient is 0 too.
        d_scores = weights * (d_weights - np.sum(d_weights * weights, axis=-1, keepdims=True))
        d_scores = d_scores / np.sqrt(self.d_k)

        # scores = q @ k^T
        d_q = np.matmul(d_scores, k)                         # (batch, heads, seq_q,  d_k)
        d_k = np.matmul(np.swapaxes(d_scores, -1, -2), q)    # (batch, heads, seq_kv, d_k)

        d_q, d_k, d_v = self._merge(d_q), self._merge(d_k), self._merge(d_v)

        # Weight gradients
        d_w_q = flat(x_q).T @ flat(d_q)
        d_w_k = flat(x_kv).T @ flat(d_k)
        d_w_v = flat(x_kv).T @ flat(d_v)

        # Input gradients (computed with the pre-update weights)
        d_x_q = d_q @ self.w_q.T
        d_x_kv = d_k @ self.w_k.T + d_v @ self.w_v.T

        self.grads = {"w_q": d_w_q, "w_k": d_w_k, "w_v": d_w_v, "w_o": d_w_o}

        for name, grad in self.grads.items():
            self._adam.step(name, getattr(self, name), grad, learning_rate)

        return d_x_q, d_x_kv

    def params(self) -> dict:
        return {"w_q": self.w_q, "w_k": self.w_k, "w_v": self.w_v, "w_o": self.w_o}

    def _split(self, t: np.ndarray) -> np.ndarray:
        """(batch, seq, d_model) -> (batch, heads, seq, d_k)"""
        batch, seq, _ = t.shape
        return t.reshape(batch, seq, self.num_heads, self.d_k).transpose(0, 2, 1, 3)

    def _merge(self, t: np.ndarray) -> np.ndarray:
        """(batch, heads, seq, d_k) -> (batch, seq, d_model)"""
        batch, _, seq, _ = t.shape
        return t.transpose(0, 2, 1, 3).reshape(batch, seq, self.num_heads * self.d_k)

    @staticmethod
    def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
        m = np.max(x, axis=axis, keepdims=True)
        e = np.exp(x - m)
        return e / e.sum(axis=axis, keepdims=True)
