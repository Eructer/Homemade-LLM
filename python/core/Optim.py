import numpy as np


class Adam:
    """
    Adam optimizer state for a group of named parameters.

    Each module that owns parameters holds its own Adam instance and calls
    step(name, param, grad, lr) to update `param` in place.
    """

    def __init__(self, beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8):
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self._state = {}

    def step(self, name: str, param: np.ndarray, grad: np.ndarray, learning_rate: float) -> None:
        s = self._state.get(name)
        if s is None:
            s = self._state[name] = {"m": np.zeros_like(param), "v": np.zeros_like(param), "t": 0}

        s["t"] += 1
        s["m"] = self.beta1 * s["m"] + (1 - self.beta1) * grad
        s["v"] = self.beta2 * s["v"] + (1 - self.beta2) * grad ** 2

        m_hat = s["m"] / (1 - self.beta1 ** s["t"])
        v_hat = s["v"] / (1 - self.beta2 ** s["t"])

        param -= learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)

    def state_dict(self) -> dict:
        """Copy of the optimizer state: {parameter name: {"m": array, "v": array, "t": step count}}."""
        return {name: {"m": s["m"].copy(), "v": s["v"].copy(), "t": s["t"]} for name, s in self._state.items()}

    def load_state_dict(self, state: dict) -> None:
        """Restore what state_dict() returned (used to resume an interrupted training run)."""
        self._state = {name: {"m": s["m"].copy(), "v": s["v"].copy(), "t": int(s["t"])} for name, s in state.items()}
