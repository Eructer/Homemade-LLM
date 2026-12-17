import re
from collections import Counter


def split_words(text: str) -> list:
    """
    Lowercase and split into words. Sentence-ending marks (. ? !) are kept as
    their own words so a model can see where sentences stop; all other
    punctuation is dropped.
    """
    return re.findall(r"\w+|[.?!]", text.lower())


class WordTokenizer:
    """One token per word. Any word not seen when the vocabulary was built becomes <unk>."""

    def tokenize(self, text: str) -> list:
        return split_words(text)

    def detokenize(self, tokens: list) -> str:
        return " ".join(tokens)

    def to_dict(self) -> dict:
        return {"type": "word"}


class BPETokenizer:
    """
    Byte-pair-encoding tokenizer: words are split into subword pieces learned from data.

    Training starts with every word spelled out as single characters (the last
    one carries an end-of-word marker, so "cat" -> c a t</w>) and repeatedly
    merges the most frequent adjacent pair into one new symbol. Common words
    end up as one token; rare or unseen words fall apart into smaller known
    pieces instead of becoming <unk>, so a model can still read and copy them.
    """

    END = "</w>"

    def __init__(self, merges: list = None, alphabet: list = None):
        """
        merges  : list of (left, right) pairs in the order they were learned.
        alphabet: every character seen in training. These always stay in the
                  vocabulary (even if merging absorbed them everywhere), so any
                  unseen word made of known letters can be spelled out.
        """
        self.merges = [tuple(m) for m in (merges or [])]
        self.alphabet = sorted(set(alphabet or []))
        self._rank = {pair: i for i, pair in enumerate(self.merges)}
        self._cache = {}

    @classmethod
    def train(cls, texts, num_merges: int) -> "BPETokenizer":
        word_counts = Counter(w for text in texts for w in split_words(text))
        alphabet = {ch for w in word_counts for ch in w}

        # Each distinct word as a tuple of symbols, weighted by how often it occurs
        words = {cls._spell(w): c for w, c in word_counts.items()}

        merges = []
        for _ in range(num_merges):
            pair_counts = Counter()
            for symbols, count in words.items():
                for pair in zip(symbols, symbols[1:]):
                    pair_counts[pair] += count
            if not pair_counts:
                break
            # Most frequent pair; ties broken alphabetically so training is deterministic
            best = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            merges.append(best)
            words = {cls._merge(symbols, best): count for symbols, count in words.items()}

        return cls(merges, sorted(alphabet))

    def tokenize(self, text: str) -> list:
        tokens = []
        for word in split_words(text):
            tokens.extend(self._encode_word(word))
        return tokens

    def detokenize(self, tokens: list) -> str:
        return "".join(tokens).replace(self.END, " ").strip()

    def base_tokens(self) -> list:
        """
        Every symbol the tokenizer can produce: the single characters (plain and
        end-of-word) plus the result of every merge. All of them belong in the
        vocabulary even if later merges absorbed them in the training text, so
        that a word never seen in training can still be split into known pieces.
        """
        chars = [ch for c in self.alphabet for ch in (c, c + self.END)]
        return chars + [left + right for left, right in self.merges]

    def to_dict(self) -> dict:
        return {"type": "bpe", "merges": [list(m) for m in self.merges], "alphabet": self.alphabet}

    # ---------------------------------------------------------------- helpers

    def _encode_word(self, word: str) -> list:
        cached = self._cache.get(word)
        if cached is not None:
            return cached

        symbols = self._spell(word)
        while len(symbols) > 1:
            # Apply the earliest-learned merge that is present
            pairs = set(zip(symbols, symbols[1:]))
            best = min(pairs, key=lambda p: self._rank.get(p, float("inf")))
            if best not in self._rank:
                break
            symbols = self._merge(symbols, best)

        result = list(symbols)
        self._cache[word] = result
        return result

    @classmethod
    def _spell(cls, word: str) -> tuple:
        chars = list(word)
        chars[-1] = chars[-1] + cls.END
        return tuple(chars)

    @staticmethod
    def _merge(symbols: tuple, pair: tuple) -> tuple:
        out, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                out.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        return tuple(out)


def _byte_to_char() -> dict:
    """
    Maps each of the 256 byte values to a distinct printable character, so a
    token (a string) can stand for raw bytes and still be readable in a JSON
    vocabulary file. Bytes that are already printable map to themselves; the
    rest (control characters, space, newline, ...) are shifted above 255.
    """
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    mapping, extra = {}, 0
    for b in range(256):
        if b in keep:
            mapping[b] = chr(b)
        else:
            mapping[b] = chr(256 + extra)
            extra += 1
    return mapping


class ByteBPETokenizer:
    """
    Byte-level BPE, meant for source code. It differs from BPETokenizer in three ways:

      1. Whitespace is kept. Indentation and newlines are syntax in code, so a
         model has to see (and write) them. A space stays attached to the front
         of the word after it (" return" is one piece) and a newline travels
         together with the indentation after it ("\n    " is one piece).
      2. Case is kept (code is case-sensitive).
      3. The base symbols are the 256 byte values, so ANY text can be encoded:
         there is never an <unk>. Characters outside ASCII become several byte
         symbols that merges may or may not combine.

    Text is first cut into rough pieces (a word, a number, a run of
    punctuation, a newline plus indentation) by a regular expression; merges
    never cross a piece boundary. "snake_case" names break at underscores,
    which lets get_user_name and get_user_id share the pieces "get" and "user".
    """

    PIECES = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?_+| ?[^\sA-Za-z0-9_]+|\n[ \t]*|[ \t]+|\s")
    _TO_CHAR = _byte_to_char()
    _TO_BYTE = {c: b for b, c in _TO_CHAR.items()}

    def __init__(self, merges: list = None):
        self.merges = [tuple(m) for m in (merges or [])]
        self._rank = {pair: i for i, pair in enumerate(self.merges)}
        self._cache = {}

    @classmethod
    def train(cls, texts, num_merges: int) -> "ByteBPETokenizer":
        piece_counts = Counter(p for text in texts for p in cls.PIECES.findall(text))
        pieces = {cls._spell(p): c for p, c in piece_counts.items()}

        merges = []
        for _ in range(num_merges):
            pair_counts = Counter()
            for symbols, count in pieces.items():
                for pair in zip(symbols, symbols[1:]):
                    pair_counts[pair] += count
            if not pair_counts:
                break
            best = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            merges.append(best)
            pieces = {cls._merge(symbols, best): count for symbols, count in pieces.items()}
        return cls(merges)

    def tokenize(self, text: str) -> list:
        tokens = []
        for piece in self.PIECES.findall(text):
            tokens.extend(self._encode_piece(piece))
        return tokens

    def detokenize(self, tokens: list) -> str:
        data = bytes(self._TO_BYTE[ch] for tok in tokens for ch in tok)
        # A model may stop in the middle of a multi-byte character: show it as U+FFFD, don't crash
        return data.decode("utf-8", errors="replace")

    def base_tokens(self) -> list:
        """All 256 single-byte symbols plus every merge result, so the vocabulary can spell anything."""
        return [self._TO_CHAR[b] for b in range(256)] + [left + right for left, right in self.merges]

    def to_dict(self) -> dict:
        return {"type": "byte_bpe", "merges": [list(m) for m in self.merges]}

    # ---------------------------------------------------------------- helpers

    def _encode_piece(self, piece: str) -> list:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        symbols = self._spell(piece)
        while len(symbols) > 1:
            pairs = set(zip(symbols, symbols[1:]))
            best = min(pairs, key=lambda p: self._rank.get(p, float("inf")))
            if best not in self._rank:
                break
            symbols = self._merge(symbols, best)
        result = list(symbols)
        self._cache[piece] = result
        return result

    @classmethod
    def _spell(cls, piece: str) -> tuple:
        return tuple(cls._TO_CHAR[b] for b in piece.encode("utf-8"))

    @staticmethod
    def _merge(symbols: tuple, pair: tuple) -> tuple:
        out, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                out.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        return tuple(out)


def tokenizer_from_dict(d: dict):
    if d["type"] == "word":
        return WordTokenizer()
    if d["type"] == "bpe":
        return BPETokenizer(d["merges"], d.get("alphabet"))
    if d["type"] == "byte_bpe":
        return ByteBPETokenizer(d["merges"])
    raise ValueError(f"Unknown tokenizer type: {d['type']}")
