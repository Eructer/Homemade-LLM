import json
from collections import Counter

from .Tokenizer import WordTokenizer, tokenizer_from_dict


class Vocab:
    """
    Token <-> id mapping, together with the tokenizer that produced the tokens
    (words by default, or BPE subwords). The special tokens always get the
    first ids: <pad>=0, <sos>=1, <eos>=2, <unk>=3.
    """

    PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
    SPECIALS = (PAD, SOS, EOS, UNK)

    def __init__(self, tokens: list = None, tokenizer=None):
        """tokens: the full list in id order, specials first. Use Vocab.build for new data."""
        self.index_to_token = list(tokens) if tokens is not None else list(self.SPECIALS)
        if tuple(self.index_to_token[: len(self.SPECIALS)]) != self.SPECIALS:
            raise ValueError("The first four tokens must be the special tokens")
        self.token_to_index = {t: i for i, t in enumerate(self.index_to_token)}
        self.tokenizer = tokenizer if tokenizer is not None else WordTokenizer()

    @classmethod
    def build(cls, sentences, min_freq: int = 1, tokenizer=None) -> "Vocab":
        """
        sentences: iterable of strings. `tokenizer` splits them into tokens
        (default: one token per word); every token seen at least min_freq times
        gets an id.
        """
        tokenizer = tokenizer if tokenizer is not None else WordTokenizer()
        counts = Counter(tok for s in sentences for tok in tokenizer.tokenize(s))
        found = {t for t, c in counts.items() if c >= min_freq}
        # Subword tokenizers list the pieces that must always exist (their alphabet)
        found.update(getattr(tokenizer, "base_tokens", lambda: [])())
        tokens = sorted(found - set(cls.SPECIALS))
        return cls(list(cls.SPECIALS) + tokens, tokenizer)

    def __len__(self) -> int:
        return len(self.index_to_token)

    @property
    def pad_id(self) -> int:
        return self.token_to_index[self.PAD]

    @property
    def sos_id(self) -> int:
        return self.token_to_index[self.SOS]

    @property
    def eos_id(self) -> int:
        return self.token_to_index[self.EOS]

    @property
    def unk_id(self) -> int:
        return self.token_to_index[self.UNK]

    def encode(self, sentence: str, add_sos: bool = False, add_eos: bool = False) -> list:
        ids = [self.token_to_index.get(t, self.unk_id) for t in self.tokenizer.tokenize(sentence)]
        if add_sos:
            ids = [self.sos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids, strip_special: bool = True) -> str:
        tokens = [self.index_to_token[int(i)] for i in ids]
        if strip_special:
            tokens = [t for t in tokens if t not in self.SPECIALS]
        return self.tokenizer.detokenize(tokens)

    def unknown_tokens(self, sentence: str) -> list:
        """Tokens of `sentence` that are not in the vocabulary (they would encode as <unk>)."""
        return [t for t in self.tokenizer.tokenize(sentence) if t not in self.token_to_index]

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"tokens": self.index_to_token, "tokenizer": self.tokenizer.to_dict()}, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Vocab":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):  # older files: just a list of word tokens
            return cls(data)
        return cls(data["tokens"], tokenizer_from_dict(data["tokenizer"]))
