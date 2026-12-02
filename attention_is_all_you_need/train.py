import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR

from data.dataset import create_dataloaders, load_parallel_texts
from model.transformer import Transformer


PRESETS = {
    "small": {
        "d_model": 128,
        "n_head": 4,
        "n_layers": 2,
        "ffn_hidden": 512,
        "drop_prob": 0.1,
        "max_len": 256,
        "warmup_steps": 200,
        "epochs": 40,
        "batch_size": 8,
    },
    "paper": {
        "d_model": 512,
        "n_head": 8,
        "n_layers": 6,
        "ffn_hidden": 2048,
        "drop_prob": 0.1,
        "max_len": 5000,
        "warmup_steps": 4000,
        "epochs": 20,
        "batch_size": 32,
    },
}


def initialize_weights(model):
    """Apply Xavier uniform initialization to multi-dimensional weight tensors."""
    for param in model.parameters():
        if param.dim() > 1:
            nn.init.xavier_uniform_(param)


def noam_lr_lambda(step, d_model, warmup_steps):
    """Noam learning rate schedule from Attention Is All You Need (Section 5.3)."""
    step = max(step, 1)
    return (d_model ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))


def train_epoch(model, dataloader, optimizer, scheduler, criterion, device, clip=1.0):
    """Run one training epoch using teacher forcing."""
    model.train()
    total_loss = 0.0

    for src, trg in dataloader:
        src = src.to(device)
        trg = trg.to(device)

        trg_input = trg[:, :-1]
        trg_target = trg[:, 1:]

        optimizer.zero_grad()
        logits = model(src, trg_input)

        loss = criterion(logits.reshape(-1, logits.size(-1)), trg_target.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    return total_loss / max(len(dataloader), 1)


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """Evaluate model loss on validation batches."""
    model.eval()
    total_loss = 0.0

    for src, trg in dataloader:
        src = src.to(device)
        trg = trg.to(device)

        trg_input = trg[:, :-1]
        trg_target = trg[:, 1:]

        logits = model(src, trg_input)
        loss = criterion(logits.reshape(-1, logits.size(-1)), trg_target.reshape(-1))
        total_loss += loss.item()

    return total_loss / max(len(dataloader), 1)


@torch.no_grad()
def translate_sentence(model, sentence, src_tokenizer, trg_tokenizer, device, max_len=64):
    """Encode a source sentence and greedily decode a target translation."""
    src_ids = src_tokenizer.encode(sentence, add_sos=True, add_eos=True)
    src_tensor = torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(0)
    output_ids = model.greedy_decode(src_tensor, max_len=max_len, eos_idx=trg_tokenizer.eos_idx)
    return trg_tokenizer.decode(output_ids.squeeze(0).tolist(), skip_special_tokens=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Transformer (Attention Is All You Need)")
    parser.add_argument("--preset", choices=tuple(PRESETS.keys()), default="small")
    parser.add_argument("--src-file", type=str, default=None, help="Path to line-aligned source corpus")
    parser.add_argument("--trg-file", type=str, default=None, help="Path to line-aligned target corpus")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-head", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--ffn-hidden", type=int, default=None)
    parser.add_argument("--drop-prob", type=float, default=None)
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = dict(PRESETS[args.preset])
    for key in ("epochs", "batch_size", "d_model", "n_head", "n_layers", "ffn_hidden", "drop_prob", "max_len", "warmup_steps"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if bool(args.src_file) != bool(args.trg_file):
        raise ValueError("Provide both --src-file and --trg-file, or neither to use built-in toy data.")

    src_texts, trg_texts = (None, None)
    if args.src_file and args.trg_file:
        src_texts, trg_texts = load_parallel_texts(args.src_file, args.trg_file)

    train_loader, val_loader, src_tokenizer, trg_tokenizer = create_dataloaders(
        src_texts=src_texts,
        trg_texts=trg_texts,
        batch_size=cfg["batch_size"],
        max_len=cfg["max_len"],
    )

    model = Transformer(
        src_pad_idx=src_tokenizer.pad_idx,
        trg_pad_idx=trg_tokenizer.pad_idx,
        trg_sos_idx=trg_tokenizer.sos_idx,
        enc_voc_size=src_tokenizer.vocab_size,
        dec_voc_size=trg_tokenizer.vocab_size,
        d_model=cfg["d_model"],
        n_head=cfg["n_head"],
        max_len=cfg["max_len"],
        ffn_hidden=cfg["ffn_hidden"],
        n_layers=cfg["n_layers"],
        drop_prob=cfg["drop_prob"],
        device=device,
    ).to(device)
    initialize_weights(model)

    optimizer = Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: noam_lr_lambda(step, cfg["d_model"], cfg["warmup_steps"]),
    )
    criterion = nn.CrossEntropyLoss(
        ignore_index=trg_tokenizer.pad_idx,
        label_smoothing=args.label_smoothing,
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    src_tokenizer.save(save_dir / "src_vocab.json")
    trg_tokenizer.save(save_dir / "trg_vocab.json")

    best_val_loss = float("inf")
    print(f"Training on {device} | preset={args.preset} | enc_vocab={src_tokenizer.vocab_size} | dec_vocab={trg_tokenizer.vocab_size}")

    for epoch in range(1, cfg["epochs"] + 1):
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        val_ppl = math.exp(min(val_loss, 20.0))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "val_loss": val_loss,
                },
                save_dir / "best_model.pt",
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == cfg["epochs"]:
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch:03d}/{cfg['epochs']:03d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_ppl={val_ppl:.2f} | lr={lr:.6f}"
            )

    sample = "the cat sits on the mat."
    translation = translate_sentence(model, sample, src_tokenizer, trg_tokenizer, device)
    print(f"\nSample input : {sample}")
    print(f"Translation  : {translation}")


if __name__ == "__main__":
    main()
