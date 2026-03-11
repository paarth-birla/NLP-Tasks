"""
lstm_model.py
LSTM-based encoder-decoder with attention.
Supports: Machine Translation, Summarization, Sentiment Classification, NER.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import random

# Removed LSTMAttention class

class LSTMEncoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_size, num_layers=2,
                 dropout=0.3, pad_idx=0, bidirectional=False):
        super().__init__()
        self.hidden_size   = hidden_size
        self.bidirectional = bidirectional
        self.num_layers    = num_layers
        dirs = 2 if bidirectional else 1

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.rnn = nn.LSTM(
            emb_dim, hidden_size, num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional, batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc_h = nn.Linear(hidden_size * dirs, hidden_size)
        self.fc_c = nn.Linear(hidden_size * dirs, hidden_size)

    def forward(self, src, src_lengths=None):
        emb = self.dropout(self.embedding(src))
        if src_lengths is not None:
            emb = nn.utils.rnn.pack_padded_sequence(
                emb, src_lengths.cpu(), batch_first=True, enforce_sorted=False
            )
        outputs, (hidden, cell) = self.rnn(emb)
        if src_lengths is not None:
            outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)

        if self.bidirectional:
            def merge(t):
                t = t.view(self.num_layers, 2, t.size(1), self.hidden_size)
                return torch.cat([t[:, 0], t[:, 1]], dim=-1)
            hidden = torch.tanh(self.fc_h(merge(hidden)))
            cell   = torch.tanh(self.fc_c(merge(cell)))
        return outputs, hidden, cell


class LSTMDecoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_size, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.rnn = nn.LSTM(
            emb_dim, hidden_size, num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )
        self.fc_out = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward_step(self, tgt_tok, hidden, cell):
        emb = self.dropout(self.embedding(tgt_tok.unsqueeze(1)))   # (batch,1,emb)
        rnn_out, (hidden, cell) = self.rnn(emb, (hidden.contiguous(), cell.contiguous()))
        logits = self.fc_out(rnn_out.squeeze(1))
        return logits, hidden, cell


class LSTMModel(nn.Module):
    """Unified LSTM model for four NLP tasks."""

    def __init__(self, src_vocab_size, tgt_vocab_size=None,
                 emb_dim=256, hidden_size=512, num_layers=2,
                 dropout=0.3, pad_idx=0, num_classes=2,
                 task="machine_translation", teacher_forcing_ratio=0.5):
        super().__init__()
        self.task = task
        self.pad_idx = pad_idx
        self.teacher_forcing_ratio = teacher_forcing_ratio

        self.encoder = LSTMEncoder(
            src_vocab_size, emb_dim, hidden_size, num_layers, dropout, pad_idx
        )

        if task in ("machine_translation", "summarization"):
            assert tgt_vocab_size is not None
            self.decoder = LSTMDecoder(tgt_vocab_size, emb_dim, hidden_size, num_layers, dropout)
            self.tgt_vocab_size = tgt_vocab_size
        elif task == "sentiment":
            self.classifier = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, num_classes),
            )
        elif task == "ner":
            self.token_classifier = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, num_classes),
            )

    def _src_mask(self, src):
        return src != self.pad_idx

    def forward(self, src, tgt=None, src_lengths=None):
        enc_outputs, hidden, cell = self.encoder(src, src_lengths)
        src_mask = self._src_mask(src)

        if self.task in ("machine_translation", "summarization"):
            assert tgt is not None
            batch, tgt_len = tgt.size()
            outputs = torch.zeros(batch, tgt_len, self.tgt_vocab_size, device=src.device)
            tok = tgt[:, 0]
            for t in range(1, tgt_len):
                logits, hidden, cell = self.decoder.forward_step(tok, hidden, cell)
                outputs[:, t, :] = logits
                use_tf = random.random() < self.teacher_forcing_ratio
                tok = tgt[:, t] if use_tf else logits.argmax(-1)
            return outputs

        elif self.task == "sentiment":
            return self.classifier(hidden[-1])

        elif self.task == "ner":
            return self.token_classifier(enc_outputs)

    @torch.no_grad()
    def greedy_decode(self, src, max_len=50, sos_idx=1, eos_idx=2, src_lengths=None):
        self.eval()
        enc_outputs, hidden, cell = self.encoder(src, src_lengths)
        src_mask = self._src_mask(src)
        batch = src.size(0)
        tok = torch.full((batch,), sos_idx, dtype=torch.long, device=src.device)
        tgt = tok.unsqueeze(1)
        for _ in range(max_len - 1):
            logits, hidden, cell = self.decoder.forward_step(tok, hidden, cell)
            tok = logits.argmax(-1)
            tgt = torch.cat([tgt, tok.unsqueeze(1)], dim=1)
            if (tok == eos_idx).all():
                break
        return tgt


def build_lstm(task, src_vocab_size, tgt_vocab_size=None, num_classes=2,
               emb_dim=128, hidden_size=256, num_layers=2, dropout=0.3, pad_idx=0):
    return LSTMModel(
        src_vocab_size=src_vocab_size, tgt_vocab_size=tgt_vocab_size,
        emb_dim=emb_dim, hidden_size=hidden_size, num_layers=num_layers,
        dropout=dropout, pad_idx=pad_idx, num_classes=num_classes, task=task,
    )
