import torch
import torch.nn as nn

from .decoder import Decoder
from .encoder import Encoder


class Transformer(nn.Module):
    """Full Encoder-Decoder Transformer from 'Attention Is All You Need'."""

    def __init__(
        self,
        src_pad_idx,
        trg_pad_idx,
        trg_sos_idx,
        enc_voc_size,
        dec_voc_size,
        d_model=512,
        n_head=8,
        max_len=5000,
        ffn_hidden=2048,
        n_layers=6,
        drop_prob=0.1,
        device=None,
    ):
        super().__init__()
        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx
        self.trg_sos_idx = trg_sos_idx
        self.device = device if device is not None else torch.device("cpu")

        self.encoder = Encoder(
            enc_voc_size=enc_voc_size,
            max_len=max_len,
            d_model=d_model,
            ffn_hidden=ffn_hidden,
            n_head=n_head,
            n_layers=n_layers,
            drop_prob=drop_prob,
            device=self.device,
            padding_idx=src_pad_idx,
        )

        self.decoder = Decoder(
            dec_voc_size=dec_voc_size,
            max_len=max_len,
            d_model=d_model,
            ffn_hidden=ffn_hidden,
            n_head=n_head,
            n_layers=n_layers,
            drop_prob=drop_prob,
            device=self.device,
            padding_idx=trg_pad_idx,
        )

    def make_src_mask(self, src):
        """Return boolean mask of shape (batch, 1, 1, src_len), True for non-pad tokens."""
        return (src != self.src_pad_idx).unsqueeze(1).unsqueeze(2)

    def make_trg_mask(self, trg):
        """Return causal + padding boolean mask of shape (batch, 1, trg_len, trg_len)."""
        trg_pad_mask = (trg != self.trg_pad_idx).unsqueeze(1).unsqueeze(2)
        trg_len = trg.size(1)
        trg_sub_mask = torch.tril(
            torch.ones((trg_len, trg_len), device=trg.device, dtype=torch.bool)
        )
        return trg_pad_mask & trg_sub_mask

    def forward(self, src, trg):
        src_mask = self.make_src_mask(src)
        trg_mask = self.make_trg_mask(trg)
        enc_src = self.encoder(src, src_mask)
        output = self.decoder(trg, enc_src, trg_mask, src_mask)
        return output

    @torch.no_grad()
    def greedy_decode(self, src, max_len=100, eos_idx=None):
        """Autoregressively decode target token IDs given source sequences."""
        self.eval()
        src_mask = self.make_src_mask(src)
        enc_src = self.encoder(src, src_mask)

        batch_size = src.size(0)
        trg = torch.full(
            (batch_size, 1),
            self.trg_sos_idx,
            dtype=torch.long,
            device=src.device,
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=src.device)

        for _ in range(max_len - 1):
            trg_mask = self.make_trg_mask(trg)
            logits = self.decoder(trg, enc_src, trg_mask, src_mask)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            trg = torch.cat([trg, next_token], dim=1)

            if eos_idx is not None:
                finished = finished | (next_token.squeeze(-1) == eos_idx)
                if finished.all():
                    break

        return trg
