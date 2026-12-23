import numpy as np

from ..core import FeedForward, LayerNorm, MultiHeadAttention, collect_params


class DecoderBlock:
    """
    One block of a decoder-only transformer (GPT style, "pre-norm"):

        h = x + Attention(LayerNorm(x))        masked self-attention: a token sees only earlier tokens
        y = h + FeedForward(LayerNorm(h))

    Compared with the encoder-decoder's Decoder there is no cross-attention (there is no encoder), and the
    layer norms sit BEFORE each sub-layer instead of after the addition. Pre-norm keeps a clean residual
    path from the first layer to the last, which makes deeper stacks much easier to train. A model built from
    these blocks needs one more LayerNorm after the last block (GPT does that).

    Works on batches of shape (batch, seq, d_model). Call backward() once after each forward().
    """

    def __init__(self, num_heads: int, d_model: int, rng: np.random.Generator = None):
        self.attention = MultiHeadAttention(num_heads, d_model, rng)
        self.ffn = FeedForward(d_model)
        self.ln1 = LayerNorm(d_model)
        self.ln2 = LayerNorm(d_model)

    def forward(self, x: np.ndarray, mask: np.ndarray = None) -> np.ndarray:
        """mask defaults to the causal mask for this call's sequence length."""
        if mask is None:
            mask = MultiHeadAttention.causal_mask(x.shape[1])
        h = x + self.attention.forward(self.ln1.forward(x), mask=mask)
        return h + self.ffn.forward(self.ln2.forward(h))

    def backward(self, gradient: np.ndarray, learning_rate: float) -> np.ndarray:
        """Returns the gradient w.r.t. the block input; updates every weight."""
        # y = h + ffn(ln2(h)): the gradient reaches h directly (residual) and through ln2 and the ffn
        d_h = gradient + self.ln2.backward(self.ffn.backward(gradient, learning_rate), learning_rate)

        # h = x + attention(ln1(x)): the same shape of path for x. Self-attention takes the same input for
        # queries and for keys/values, so its two input gradients are added.
        d_q, d_kv = self.attention.backward(d_h, learning_rate)
        return d_h + self.ln1.backward(d_q + d_kv, learning_rate)

    def params(self) -> dict:
        return collect_params(attention=self.attention, ffn=self.ffn, ln1=self.ln1, ln2=self.ln2)
