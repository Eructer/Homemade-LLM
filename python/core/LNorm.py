import numpy

from .Optim import Adam


class LayerNorm:
    """Layer normalization over the last (feature) axis."""

    def __init__(self, embedding_dim, epsilon=1e-6):
        self.embedding_dim = embedding_dim
        self.epsilon = epsilon
        self.gamma = numpy.ones(embedding_dim)  # scale
        self.beta = numpy.zeros(embedding_dim)  # shift
        self._adam = Adam()

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        self.x = x

        self.mean = numpy.mean(x, axis=-1, keepdims=True)
        self.var = numpy.var(x, axis=-1, keepdims=True)

        self.std = numpy.sqrt(self.var + self.epsilon)
        self.normalized = (x - self.mean) / self.std

        out = self.gamma * self.normalized + self.beta
        return out

    def backward(self, gradient, learning_rate=0.001):
        D = self.x.shape[-1]

        # gamma and beta are shared across positions: sum over every axis but the last
        batch_axes = tuple(range(gradient.ndim - 1))
        dgamma = numpy.sum(gradient * self.normalized, axis=batch_axes)
        dbeta = numpy.sum(gradient, axis=batch_axes)

        dnormalized = gradient * self.gamma

        # The mean and variance are taken over the feature axis, so the
        # correction terms sum over that same axis.
        dx = (
            (1.0 / D)
            / self.std
            * (
                D * dnormalized
                - numpy.sum(dnormalized, axis=-1, keepdims=True)
                - self.normalized * numpy.sum(dnormalized * self.normalized, axis=-1, keepdims=True)
            )
        )

        self._adam.step("gamma", self.gamma, dgamma, learning_rate)
        self._adam.step("beta", self.beta, dbeta, learning_rate)

        return dx

    def params(self) -> dict:
        return {"gamma": self.gamma, "beta": self.beta}
