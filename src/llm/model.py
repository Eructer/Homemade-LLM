import json
from dataclasses import asdict, dataclass

import numpy as np

from ..core import LayerNorm, MultiHeadAttention, OutputProjection, TokenEmbedding, collect_params, positional_encoding
from .block import DecoderBlock
from .sampling import choose_next


@dataclass
class GPTConfig:
    vocab_size: int
    d_model: int = 64
    num_heads: int = 4
    num_layers: int = 2
    block_size: int = 128      # the longest context the model can read (positions it has encodings for)
    num_loops: int = 4        # how many times the looping blocks (index 1 .. num_layers-2) are applied
    seed: int = 0


class GPT:
    """
    A decoder-only language model. It reads a sequence of token ids and, at EVERY position, predicts the
    next token. That is the whole training signal: no source/target pairs, just text.

        ids (B, T)
          -> token embedding + position encoding
          -> num_layers x DecoderBlock (masked self-attention + feed-forward, pre-norm)
          -> final LayerNorm
          -> output projection + softmax          probs (B, T, vocab)

    probs[b, t] is the model's distribution for the token that comes AFTER ids[b, t].
    So the training target is the same sequence shifted left by one (see data.get_batch).

        model = GPT(GPTConfig(vocab_size=1260))
        probs = model.forward(x)                  # x: (B, T) ints
        loss = model.loss(probs, y)               # y: (B, T) ints, y[:, t] is the token after x[:, t]
        model.backward(y, learning_rate=1e-3)     # updates every weight
        ids = model.generate(prompt_ids, max_new_tokens=50, temperature=0.8, top_k=40)
    """

    def __init__(self, config: GPTConfig):
        self.config = config
        c = config

        rng = np.random.default_rng(c.seed)
        # net_base.Layer draws from numpy's global generator, so seed that too
        np.random.seed(c.seed)

        self.embedding = TokenEmbedding(c.vocab_size, c.d_model, rng)
        self.positions = positional_encoding(c.block_size, c.d_model)
        self.blocks = [DecoderBlock(c.num_heads, c.d_model, rng) for _ in range(c.num_layers)]
        self.final_norm = LayerNorm(c.d_model)
        self.output = OutputProjection(c.d_model, c.vocab_size)
        # Start with small logits so the first loss is close to ln(vocab) (a uniform guess)
        self.output.net.layers[0].weights *= 0.1

        self._probs = None

    # ------------------------------------------------------------------ forward

    def forward(self, ids: np.ndarray) -> np.ndarray:
        """ids (batch, seq) -> probabilities (batch, seq, vocab). seq must be <= block_size."""
        ids = np.asarray(ids)
        if ids.shape[1] > self.config.block_size:
            raise ValueError(f"Sequence length {ids.shape[1]} exceeds block_size {self.config.block_size}")
        h = self.embedding.forward(ids) + self.positions[: ids.shape[1]]
        mask = MultiHeadAttention.causal_mask(ids.shape[1])


        # Looping transformer: first block processes once, middle blocks loop, last block once
        if len(self.blocks) > 2:
            h = self.blocks[0].forward(h, mask)
            for _ in range(self.config.num_loops):
                for block in self.blocks[1:-1]:
                    h = block.forward(h, mask)
            h = self.blocks[-1].forward(h, mask)
        else:
            for block in self.blocks:
                h = block.forward(h, mask)

                
        self._probs = self.output.forward(self.final_norm.forward(h))
        return self._probs

    __call__ = forward

    def loss(self, probs: np.ndarray, targets: np.ndarray) -> float:
        """Mean cross-entropy over every position: -log(probability given to the true next token)."""
        picked = np.take_along_axis(probs, np.asarray(targets)[..., None], axis=-1)[..., 0]
        return float(-np.mean(np.log(np.clip(picked, 1e-12, 1.0))))

    # ----------------------------------------------------------------- backward

    def backward(self, targets: np.ndarray, learning_rate: float) -> None:
        """Backpropagate the loss of the most recent forward() and update every weight (call once per forward)."""
        targets = np.asarray(targets)
        # d(mean cross-entropy)/d(logits) = (probs - one_hot) / number_of_positions
        d_logits = self._probs.copy()
        np.put_along_axis(d_logits, targets[..., None], np.take_along_axis(d_logits, targets[..., None], axis=-1) - 1.0, axis=-1)
        d_logits /= targets.size

        d = self.final_norm.backward(self.output.backward(d_logits, learning_rate), learning_rate)
        # Reverse the loop: first block, then looping blocks in reverse order, then middle blocks, then first block again
        if len(self.blocks) > 2:
            d = self.blocks[-1].backward(d, learning_rate)
            for _ in range(self.config.num_loops):
                for block in reversed(self.blocks[1:-1]):
                    d = block.backward(d, learning_rate)
            d = self.blocks[0].backward(d, learning_rate)
        else:
            for block in reversed(self.blocks):
                d = block.backward(d, learning_rate)
        self.embedding.backward(d, learning_rate)

    # --------------------------------------------------------------- generation

    def generate(self, prompt_ids, max_new_tokens: int, temperature: float = 0.0, top_k: int = None,
                 stop_id: int = None, rng: np.random.Generator = None) -> list:
        """
        Continue a prompt (a list of ids). Returns only the NEW ids. Stops at stop_id (not included) or after
        max_new_tokens. When the context outgrows block_size, only the most recent block_size tokens are read.
        temperature 0 = greedy; see sampling.choose_next.
        """
        rng = rng if rng is not None else np.random.default_rng()
        ids = list(prompt_ids)
        new = []
        for _ in range(max_new_tokens):
            window = np.array([ids[-self.config.block_size:]])
            probs = self.forward(window)[:, -1]
            next_id = int(choose_next(probs, temperature, top_k, rng)[0])
            if stop_id is not None and next_id == stop_id:
                break
            ids.append(next_id)
            new.append(next_id)
        return new

    # ------------------------------------------------------------ save and load

    def params(self) -> dict:
        """Live references to every trainable array, keyed by name."""
        modules = {"embedding": self.embedding}
        for i, block in enumerate(self.blocks):
            modules[f"block{i}"] = block
        modules["final_norm"] = self.final_norm
        modules["output"] = self.output
        return collect_params(**modules)

    def num_parameters(self) -> int:
        return sum(a.size for a in self.params().values())

    def save(self, path: str) -> None:
        """Weights + config in one .npz file."""
        np.savez(path, __config__=json.dumps(asdict(self.config)), **self.params())

    @classmethod
    def load(cls, path: str) -> "GPT":
        with np.load(path, allow_pickle=False) as data:
            model = cls(GPTConfig(**json.loads(str(data["__config__"]))))
            for name, arr in model.params().items():
                arr[...] = data[name]
        return model

    # Adam keeps two running averages (m, v) and a step count per weight. Training can only be resumed
    # exactly if those are saved too. They live inside the modules, so collect them here.

    def _adam_holders(self) -> dict:
        """name -> object holding Adam state, either an Adam instance or a net_base Layer."""
        holders = {"embedding": self.embedding._adam}
        for i, block in enumerate(self.blocks):
            holders[f"block{i}.attention"] = block.attention._adam
            holders[f"block{i}.ln1"] = block.ln1._adam
            holders[f"block{i}.ln2"] = block.ln2._adam
            for j, layer in enumerate(block.ffn.net.layers):
                holders[f"block{i}.ffn.layer{j}"] = layer
        holders["final_norm"] = self.final_norm._adam
        holders["output.layer0"] = self.output.net.layers[0]
        return holders

    def optimizer_state(self) -> dict:
        """Flat {name: array} of all Adam state, ready for np.savez."""
        out = {}
        for name, h in self._adam_holders().items():
            if hasattr(h, "state_dict"):
                for pname, s in h.state_dict().items():
                    out[f"{name}.{pname}.m"], out[f"{name}.{pname}.v"] = s["m"], s["v"]
                    out[f"{name}.{pname}.t"] = np.array(s["t"])
            else:  # net_base Layer
                out[f"{name}.m_w"], out[f"{name}.v_w"] = h.m_w.copy(), h.v_w.copy()
                out[f"{name}.m_b"], out[f"{name}.v_b"] = h.m_b.copy(), h.v_b.copy()
                out[f"{name}.t"] = np.array(h.t)
        return out

    def load_optimizer_state(self, state: dict) -> None:
        for name, h in self._adam_holders().items():
            if hasattr(h, "load_state_dict"):
                prefix = name + "."
                pnames = sorted({k[len(prefix):].rsplit(".", 1)[0] for k in state if k.startswith(prefix)})
                h.load_state_dict({p: {"m": state[f"{prefix}{p}.m"], "v": state[f"{prefix}{p}.v"],
                                       "t": int(state[f"{prefix}{p}.t"])} for p in pnames})
            else:
                h.m_w[...], h.v_w[...] = state[f"{name}.m_w"], state[f"{name}.v_w"]
                h.m_b[...], h.v_b[...] = state[f"{name}.m_b"], state[f"{name}.v_b"]
                h.t = int(state[f"{name}.t"])
