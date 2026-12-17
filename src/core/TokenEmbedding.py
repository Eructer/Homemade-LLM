import numpy as np

from .Optim import Adam


class TokenEmbedding:
    """
    Trainable lookup table: token ids -> vectors.

    Pass `weights` (vocab_size, d_model) to start from pretrained vectors,
    for example vectors from a pretrained word2vec model.
    """

    def __init__(self, vocab_size: int, d_model: int, rng: np.random.Generator = None, weights: np.ndarray = None):
        if weights is not None:
            if weights.shape != (vocab_size, d_model):
                raise ValueError(f"weights must be {(vocab_size, d_model)}, got {weights.shape}")
            self.weights = weights.astype(float).copy()
        else:
            rng = rng if rng is not None else np.random.default_rng()
            self.weights = rng.normal(size=(vocab_size, d_model))

        self._adam = Adam()
        self._ids = None
        self.grad = None

    def forward(self, ids) -> np.ndarray:
        """ids: integer array of any shape, e.g. (batch, seq). Returns ids.shape + (d_model,)."""
        self._ids = np.asarray(ids, dtype=int)
        return self.weights[self._ids]

    def backward(self, gradient: np.ndarray, learning_rate: float) -> None:
        """gradient: ids.shape + (d_model,). A token used more than once gets all its gradients."""
        grad = np.zeros_like(self.weights)
        np.add.at(grad, self._ids, gradient)
        self.grad = grad
        self._adam.step("weights", self.weights, grad, learning_rate)

    def params(self) -> dict:
        return {"weights": self.weights}
