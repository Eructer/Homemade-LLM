import numpy as np

from ..ann.net_base import Layer, Network


class FeedForward:
    """
    Position-wise feed-forward block: Linear(d -> 4d, leaky ReLU) -> Linear(4d -> d).

    Wraps a net_base.Network, which works on 2D (rows, features) arrays, so any
    leading axes (batch, sequence) are flattened going in and restored coming out.
    """

    def __init__(self, d_model: int, d_hidden: int = None):
        d_hidden = d_hidden or d_model * 4
        self.d_model = d_model
        self.net = Network()
        self.net.add_layer(Layer(d_model, d_hidden, activation="lrelu"))
        self.net.add_layer(Layer(d_hidden, d_model, activation="linear"))

    def forward(self, x: np.ndarray) -> np.ndarray:
        flat = x.reshape(-1, self.d_model)
        return self.net.forward(flat).reshape(x.shape)

    def backward(self, gradient: np.ndarray, learning_rate: float) -> np.ndarray:
        flat = gradient.reshape(-1, self.d_model)
        rows = flat.shape[0]
        # Layer.backward averages weight gradients over the rows it sees. Scaling
        # the incoming gradient by `rows` makes those the true gradients (so they
        # don't depend on batch size), and dividing the returned input gradient
        # by `rows` undoes the same factor there.
        d_in = self.net.backward(flat * rows, learning_rate) / rows
        return d_in.reshape(gradient.shape)

    def params(self) -> dict:
        out = {}
        for i, layer in enumerate(self.net.layers):
            out[f"layer{i}.weights"] = layer.weights
            out[f"layer{i}.bias"] = layer.bias
        return out
