import numpy as np

from ..ann.net_base import Layer, Network


class OutputProjection:
    """
    Final layer: decoder output (d_model) -> probabilities over the target vocabulary.

    Wraps a single softmax net_base.Layer. backward() takes the gradient of the
    loss w.r.t. the logits (the pre-softmax scores), which for softmax +
    cross-entropy is simply (probs - one_hot).
    """

    def __init__(self, d_model: int, vocab_size: int):
        self.d_model = d_model
        self.net = Network()
        self.net.add_layer(Layer(d_model, vocab_size, activation="softmax"))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """(..., d_model) -> (..., vocab_size)"""
        flat = x.reshape(-1, self.d_model)
        probs = self.net.forward(flat)
        return probs.reshape(*x.shape[:-1], probs.shape[-1])

    def backward(self, d_logits: np.ndarray, learning_rate: float) -> np.ndarray:
        """d_logits: (..., vocab_size). Returns the gradient w.r.t. the input, (..., d_model)."""
        flat = d_logits.reshape(-1, d_logits.shape[-1])
        rows = flat.shape[0]
        # Same scaling trick as FeedForward.backward: the Layer averages its
        # weight gradient over the rows, so scale up by `rows` to get the true one.
        d_in = self.net.backward(flat * rows, learning_rate) / rows
        return d_in.reshape(*d_logits.shape[:-1], self.d_model)

    def params(self) -> dict:
        layer = self.net.layers[0]
        return {"layer0.weights": layer.weights, "layer0.bias": layer.bias}
