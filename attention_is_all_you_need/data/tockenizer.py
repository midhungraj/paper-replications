from collections import Counter
import json
from pathlib import Path
import re


class Tokenizer:
    """Word/punctuation tokenizer with vocabulary building and ID conversion."""

    UNK_TOKEN = "<unk>"
    PAD_TOKEN = "<pad>"
    SOS_TOKEN = "<sos>"
    EOS_TOKEN = "<eos>"

    SPECIAL_TOKENS = (UNK_TOKEN, PAD_TOKEN, SOS_TOKEN, EOS_TOKEN)

    def __init__(self, spacy_model=None, lowercase=True):
        self.lowercase = lowercase
        self._spacy_nlp = None
        if spacy_model is not None:
            try:
                import spacy

                self._spacy_nlp = spacy.load(spacy_model)
            except (ImportError, OSError):
                self._spacy_nlp = None

        self.stoi = {tok: idx for idx, tok in enumerate(self.SPECIAL_TOKENS)}
        self.itos = {idx: tok for idx, tok in enumerate(self.SPECIAL_TOKENS)}

    @property
    def unk_idx(self):
        return self.stoi[self.UNK_TOKEN]

    @property
    def pad_idx(self):
        return self.stoi[self.PAD_TOKEN]

    @property
    def sos_idx(self):
        return self.stoi[self.SOS_TOKEN]

    @property
    def eos_idx(self):
        return self.stoi[self.EOS_TOKEN]

    @property
    def vocab_size(self):
        return len(self.stoi)

    def tokenize(self, text):
        if self.lowercase:
            text = text.lower()
        if self._spacy_nlp is not None:
            return [tok.text for tok in self._spacy_nlp.tokenizer(text) if not tok.is_space]
        return re.findall(r"\w+|[^\w\s]", text)

    def build_vocab(self, texts, min_freq=1, max_vocab_size=None):
        counter = Counter()
        for text in texts:
            counter.update(self.tokenize(text))

        self.stoi = {tok: idx for idx, tok in enumerate(self.SPECIAL_TOKENS)}
        sorted_tokens = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))

        for token, freq in sorted_tokens:
            if freq < min_freq or token in self.stoi:
                continue
            if max_vocab_size is not None and len(self.stoi) >= max_vocab_size:
                break
            self.stoi[token] = len(self.stoi)

        self.itos = {idx: tok for tok, idx in self.stoi.items()}
        return self

    def encode(self, text, add_sos=True, add_eos=True):
        tokens = self.tokenize(text)
        ids = [self.stoi.get(tok, self.unk_idx) for tok in tokens]
        if add_sos:
            ids = [self.sos_idx] + ids
        if add_eos:
            ids = ids + [self.eos_idx]
        return ids

    def decode(self, ids, skip_special_tokens=True):
        special_ids = {self.unk_idx, self.pad_idx, self.sos_idx, self.eos_idx}
        tokens = []
        for idx in ids:
            idx = int(idx)
            if idx == self.eos_idx:
                break
            if skip_special_tokens and idx in special_ids:
                continue
            tokens.append(self.itos.get(idx, self.UNK_TOKEN))

        text = " ".join(tokens)
        return re.sub(r"\s+([.,!?;:])", r"\1", text)

    def save(self, path):
        payload = {
            "lowercase": self.lowercase,
            "stoi": self.stoi,
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path, spacy_model=None):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tokenizer = cls(spacy_model=spacy_model, lowercase=payload.get("lowercase", True))
        tokenizer.stoi = {str(k): int(v) for k, v in payload["stoi"].items()}
        tokenizer.itos = {int(v): str(k) for k, v in tokenizer.stoi.items()}
        return tokenizer
