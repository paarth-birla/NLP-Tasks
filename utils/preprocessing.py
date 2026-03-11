"""
preprocessing.py
Shared tokenization, vocabulary, padding, and batching utilities.
"""

import re
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from typing import List, Dict, Tuple, Optional


# ─── Special tokens ────────────────────────────────────────────────────────────
PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3


# ─── Vocabulary ────────────────────────────────────────────────────────────────
class Vocabulary:
    def __init__(self, max_vocab_size: int = 10000):
        self.max_vocab_size = max_vocab_size
        self.word2idx: Dict[str, int] = {
            PAD_TOKEN: PAD_IDX,
            SOS_TOKEN: SOS_IDX,
            EOS_TOKEN: EOS_IDX,
            UNK_TOKEN: UNK_IDX,
        }
        self.idx2word: Dict[int, str] = {v: k for k, v in self.word2idx.items()}
        self.freq: Counter = Counter()

    def build(self, sentences: List[List[str]]):
        for tokens in sentences:
            self.freq.update(tokens)
        most_common = self.freq.most_common(self.max_vocab_size - 4)
        for word, _ in most_common:
            if word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def encode(self, tokens: List[str], add_sos: bool = False, add_eos: bool = False) -> List[int]:
        ids = [self.word2idx.get(t, UNK_IDX) for t in tokens]
        if add_sos:
            ids = [SOS_IDX] + ids
        if add_eos:
            ids = ids + [EOS_IDX]
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> List[str]:
        special = {PAD_IDX, SOS_IDX, EOS_IDX} if skip_special else set()
        return [self.idx2word.get(i, UNK_TOKEN) for i in ids if i not in special]

    def __len__(self):
        return len(self.word2idx)


# ─── Tokenizer ─────────────────────────────────────────────────────────────────
def simple_tokenize(text: str) -> List[str]:
    """Simple whitespace + punctuation tokenizer."""
    text = text.lower().strip()
    text = re.sub(r"([.!?,;:\"'()\[\]])", r" \1 ", text)
    return text.split()


def tokenize_batch(sentences: List[str]) -> List[List[str]]:
    return [simple_tokenize(s) for s in sentences]


# ─── Padding ───────────────────────────────────────────────────────────────────
def pad_sequences(sequences: List[List[int]], max_len: Optional[int] = None,
                  pad_idx: int = PAD_IDX) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pad a list of integer sequences to the same length.
    Returns:
        padded: (batch, max_len) LongTensor
        lengths: (batch,) LongTensor of original lengths
    """
    lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
    if max_len is None:
        max_len = int(lengths.max().item())
    padded = torch.full((len(sequences), max_len), pad_idx, dtype=torch.long)
    for i, seq in enumerate(sequences):
        end = min(len(seq), max_len)
        padded[i, :end] = torch.tensor(seq[:end], dtype=torch.long)
    return padded, lengths


# ─── Datasets ──────────────────────────────────────────────────────────────────
class MT_Dataset(Dataset):
    """Machine Translation & Summarization dataset."""

    def __init__(self, data, src_vocab: Vocabulary, tgt_vocab: Vocabulary,
                 max_src_len=100, max_tgt_len=50,
                 src_key="src", tgt_key="tgt"):
        self.data = data
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.src_key = src_key
        self.tgt_key = tgt_key

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        src_tokens = simple_tokenize(item[self.src_key])[:self.max_src_len]
        tgt_tokens = simple_tokenize(item[self.tgt_key])[:self.max_tgt_len]
        src_ids = self.src_vocab.encode(src_tokens, add_sos=True, add_eos=True)
        tgt_ids = self.tgt_vocab.encode(tgt_tokens, add_sos=True, add_eos=True)
        return src_ids, tgt_ids


class Classification_Dataset(Dataset):
    """Sentiment classification dataset."""

    def __init__(self, data, vocab: Vocabulary, max_len=200):
        self.data = data
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        tokens = simple_tokenize(item["text"])[:self.max_len]
        ids = self.vocab.encode(tokens)
        return ids, item["label"]


class NER_Dataset(Dataset):
    """Named Entity Recognition dataset."""

    def __init__(self, data, vocab: Vocabulary, max_len=128):
        self.data = data
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        tokens = [t.lower() for t in item["tokens"][:self.max_len]]
        labels = item["labels"][:self.max_len]
        ids = self.vocab.encode(tokens)
        return ids, labels


# ─── Collate functions ─────────────────────────────────────────────────────────
def collate_seq2seq(batch):
    src_seqs, tgt_seqs = zip(*batch)
    src_padded, src_lengths = pad_sequences(src_seqs)
    tgt_padded, tgt_lengths = pad_sequences(tgt_seqs)
    return src_padded, tgt_padded, src_lengths, tgt_lengths


def collate_classification(batch):
    seqs, labels = zip(*batch)
    padded, lengths = pad_sequences(seqs)
    return padded, torch.tensor(labels, dtype=torch.long), lengths


def collate_ner(batch):
    seqs, labels = zip(*batch)
    token_padded, lengths = pad_sequences(seqs)
    label_padded, _ = pad_sequences(labels, max_len=token_padded.size(1), pad_idx=-1)
    return token_padded, label_padded, lengths


# ─── Vocabulary builder helpers ────────────────────────────────────────────────
def build_vocabs_for_task(task_name, data, max_vocab=8000):
    """
    Build vocabulary/vocabularies for a given task from the training split.
    Returns appropriate vocab objects.
    """
    train_data = data["train"]

    if task_name == "machine_translation":
        src_sentences = [simple_tokenize(d["src"]) for d in train_data]
        tgt_sentences = [simple_tokenize(d["tgt"]) for d in train_data]
        src_vocab = Vocabulary(max_vocab)
        tgt_vocab = Vocabulary(max_vocab)
        src_vocab.build(src_sentences)
        tgt_vocab.build(tgt_sentences)
        return src_vocab, tgt_vocab

    elif task_name == "summarization":
        src_sentences = [simple_tokenize(d["input"]) for d in train_data]
        tgt_sentences = [simple_tokenize(d["target"]) for d in train_data]
        vocab = Vocabulary(max_vocab)
        vocab.build(src_sentences + tgt_sentences)
        return vocab, vocab  # shared vocab

    elif task_name == "sentiment":
        sentences = [simple_tokenize(d["text"]) for d in train_data]
        vocab = Vocabulary(max_vocab)
        vocab.build(sentences)
        return vocab

    elif task_name == "ner":
        sentences = [[t.lower() for t in d["tokens"]] for d in train_data]
        vocab = Vocabulary(max_vocab)
        vocab.build(sentences)
        return vocab


def get_dataloaders(task_name, data, vocabs, batch_size=32):
    """Create DataLoader objects for train/val/test splits."""
    loaders = {}

    for split in ["train", "validation", "test"]:
        split_data = data.get(split, [])
        if not split_data:
            loaders[split] = None
            continue

        shuffle = (split == "train")

        if task_name in ("machine_translation", "summarization"):
            src_v, tgt_v = vocabs
            src_key = "src" if task_name == "machine_translation" else "input"
            tgt_key = "tgt" if task_name == "machine_translation" else "target"
            ds = MT_Dataset(split_data, src_v, tgt_v, src_key=src_key, tgt_key=tgt_key)
            loaders[split] = DataLoader(ds, batch_size=batch_size,
                                        shuffle=shuffle, collate_fn=collate_seq2seq)
        elif task_name == "sentiment":
            ds = Classification_Dataset(split_data, vocabs)
            loaders[split] = DataLoader(ds, batch_size=batch_size,
                                        shuffle=shuffle, collate_fn=collate_classification)
        elif task_name == "ner":
            ds = NER_Dataset(split_data, vocabs)
            loaders[split] = DataLoader(ds, batch_size=batch_size,
                                        shuffle=shuffle, collate_fn=collate_ner)

    return loaders
