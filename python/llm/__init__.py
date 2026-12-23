"""The main line of the project: a decoder-only (GPT-style) language model, built from scratch in numpy.

The encoder-decoder transformer in src/transformers is a side branch. Both models share src/core (attention,
feed-forward, layer norm, embeddings, Adam) and src/text (tokenizers, vocabulary), and import nothing from each other.
"""
from .model import GPT, GPTConfig

__all__ = ["GPT", "GPTConfig"]
