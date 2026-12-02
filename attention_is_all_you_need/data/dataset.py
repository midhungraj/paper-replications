from functools import partial
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .tockenizer import Tokenizer


class TranslationDataset(Dataset):
    """Parallel sequence-to-sequence dataset returning encoded (src, trg) pairs."""

    def __init__(self, src_texts, trg_texts, src_tokenizer, trg_tokenizer, max_len=128):
        if len(src_texts) != len(trg_texts):
            raise ValueError("Source and target text lists must have the same length.")

        self.src_texts = src_texts
        self.trg_texts = trg_texts
        self.src_tokenizer = src_tokenizer
        self.trg_tokenizer = trg_tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.src_texts)

    def __getitem__(self, idx):
        src_ids = self.src_tokenizer.encode(self.src_texts[idx], add_sos=True, add_eos=True)
        trg_ids = self.trg_tokenizer.encode(self.trg_texts[idx], add_sos=True, add_eos=True)

        src_ids = src_ids[: self.max_len]
        trg_ids = trg_ids[: self.max_len]

        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(trg_ids, dtype=torch.long)


def collate_fn(batch, src_pad_idx=1, trg_pad_idx=1):
    """Pad variable-length source and target tensors in a batch."""
    src_batch, trg_batch = zip(*batch)
    src_padded = pad_sequence(src_batch, batch_first=True, padding_value=src_pad_idx)
    trg_padded = pad_sequence(trg_batch, batch_first=True, padding_value=trg_pad_idx)
    return src_padded, trg_padded


def load_parallel_texts(src_path, trg_path):
    """Load line-aligned parallel corpus files."""
    src_lines = Path(src_path).read_text(encoding="utf-8").splitlines()
    trg_lines = Path(trg_path).read_text(encoding="utf-8").splitlines()

    pairs = [(s.strip(), t.strip()) for s, t in zip(src_lines, trg_lines) if s.strip() and t.strip()]
    if not pairs:
        raise ValueError("No valid parallel sentence pairs found.")

    src_texts, trg_texts = zip(*pairs)
    return list(src_texts), list(trg_texts)


def get_toy_translation_data():
    """Return a built-in English-French dataset for quick training verification."""
    pairs = [
        ("the cat sits on the mat.", "le chat est assis sur le tapis."),
        ("the dog runs in the park.", "le chien court dans le parc."),
        ("she reads a good book.", "elle lit un bon livre."),
        ("he drinks hot coffee every morning.", "il boit du cafe chaud chaque matin."),
        ("we are learning how transformers work.", "nous apprenons comment fonctionnent les transformeurs."),
        ("they walk to school together.", "ils marchent ensemble vers l ecole."),
        ("the sun is shining today.", "le soleil brille aujourd hui."),
        ("it is raining outside right now.", "il pleut dehors en ce moment."),
        ("i love music and art.", "j aime la musique et l art."),
        ("you speak french very well.", "vous parlez tres bien francais."),
        ("a small bird sings in the tree.", "un petit oiseau chante dans l arbre."),
        ("the train arrives at five.", "le train arrive a cinq heures."),
        ("my friend lives in paris.", "mon ami habite a paris."),
        ("she writes code in python.", "elle ecrit du code en python."),
        ("he plays the piano at night.", "il joue du piano le soir."),
        ("the water is cold and clear.", "l eau est froide et claire."),
        ("we eat dinner at seven.", "nous dinons a sept heures."),
        ("the children play with a ball.", "les enfants jouent avec un ballon."),
        ("the red car is very fast.", "la voiture rouge est tres rapide."),
        ("a big tree stands near the house.", "un grand arbre se trouve pres de la maison."),
        ("i need a cup of tea.", "j ai besoin d une tasse de the."),
        ("she opens the window slowly.", "elle ouvre la fenetre lentement."),
        ("the stars shine in the dark sky.", "les etoiles brillent dans le ciel noir."),
        ("he buys fresh bread at the bakery.", "il achete du pain frais a la boulangerie."),
        ("we watch a movie tonight.", "nous regardons un film ce soir."),
        ("the cat sleeps on the sofa.", "le chat dort sur le canape."),
        ("the dog barks at the stranger.", "le chien aboie sur l etranger."),
        ("she studies mathematics at university.", "elle etudie les mathematiques a l universite."),
        ("the flowers bloom in spring.", "les fleurs fleurissent au printemps."),
        ("he travels around the world.", "il voyage autour du monde."),
        ("i remember that day clearly.", "je me souviens clairement de ce jour."),
        ("they build a bridge over the river.", "ils construisent un pont sur la riviere."),
    ]
    src_texts = [s for s, _ in pairs]
    trg_texts = [t for _, t in pairs]
    return src_texts, trg_texts


def create_dataloaders(
    src_texts=None,
    trg_texts=None,
    batch_size=8,
    max_len=128,
    min_freq=1,
    val_ratio=0.15,
    src_spacy_model=None,
    trg_spacy_model=None,
):
    """Build tokenizers, split train/val, and return PyTorch DataLoaders."""
    if src_texts is None or trg_texts is None:
        src_texts, trg_texts = get_toy_translation_data()

    split_idx = max(1, int(len(src_texts) * (1.0 - val_ratio)))
    if split_idx >= len(src_texts):
        split_idx = max(1, len(src_texts) - 1)

    train_src, val_src = src_texts[:split_idx], src_texts[split_idx:]
    train_trg, val_trg = trg_texts[:split_idx], trg_texts[split_idx:]

    src_tokenizer = Tokenizer(spacy_model=src_spacy_model).build_vocab(train_src, min_freq=min_freq)
    trg_tokenizer = Tokenizer(spacy_model=trg_spacy_model).build_vocab(train_trg, min_freq=min_freq)

    train_dataset = TranslationDataset(
        train_src, train_trg, src_tokenizer, trg_tokenizer, max_len=max_len
    )
    val_dataset = TranslationDataset(
        val_src, val_trg, src_tokenizer, trg_tokenizer, max_len=max_len
    )

    batch_collate = partial(
        collate_fn,
        src_pad_idx=src_tokenizer.pad_idx,
        trg_pad_idx=trg_tokenizer.pad_idx,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=batch_collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=batch_collate,
    )

    return train_loader, val_loader, src_tokenizer, trg_tokenizer
