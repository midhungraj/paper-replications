import math
from torch import nn

from .positional_encoding import PositionalEncoding
from .token_embeddings import TokenEmbedding


class TransformerEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, max_len, drop_prob, device=None, padding_idx=1):
        super(TransformerEmbedding, self).__init__()
        self.tok_emb = TokenEmbedding(vocab_size, d_model, padding_idx=padding_idx)
        self.pos_emb = PositionalEncoding(d_model, max_len=max_len, dropout=drop_prob)
        self.scale = math.sqrt(d_model)

    def forward(self, x):
        tok_emb = self.tok_emb(x) * self.scale
        return self.pos_emb(tok_emb)


        