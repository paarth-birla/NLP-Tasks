"""
transformer_model.py
Full Transformer architecture from scratch using pure PyTorch.
Supports: Machine Translation, Summarization (seq2seq),
          Sentiment Classification (encoder + cls head),
          Named Entity Recognition (encoder + token cls head).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Positional Encoding ──────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


# ─── Scaled Dot-Product Attention ─────────────────────────────────────────────
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """
    q, k, v: (batch, heads, seq, d_k)
    mask: (batch, 1, 1, seq) or (batch, 1, seq, seq)  – additive mask (−inf to block)
    """
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-1e9"))
    attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        attn = dropout(attn)
    return torch.matmul(attn, v), attn


# ─── Multi-Head Attention ─────────────────────────────────────────────────────
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.attn_weights = None

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, seq, d_model) → (batch, heads, seq, d_k)
        batch, seq, _ = x.size()
        x = x.view(batch, seq, self.num_heads, self.d_k)
        return x.transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q = self.split_heads(self.W_q(query))
        k = self.split_heads(self.W_k(key))
        v = self.split_heads(self.W_v(value))

        x, self.attn_weights = scaled_dot_product_attention(q, k, v, mask, self.dropout)

        # (batch, heads, seq, d_k) → (batch, seq, d_model)
        batch, _, seq, _ = x.size()
        x = x.transpose(1, 2).contiguous().view(batch, seq, self.num_heads * self.d_k)
        return self.W_o(x)


# ─── Feed-Forward Network ─────────────────────────────────────────────────────
class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


# ─── Encoder Layer ────────────────────────────────────────────────────────────
class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        # Pre-LN variant
        attn_out = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), src_mask)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


# ─── Decoder Layer ────────────────────────────────────────────────────────────
class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn   = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn  = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff          = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, src_mask=None, tgt_mask=None):
        # Masked self-attention
        self_out = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), tgt_mask)
        x = x + self.dropout(self_out)
        # Cross-attention over encoder output
        cross_out = self.cross_attn(self.norm2(x), enc_out, enc_out, src_mask)
        x = x + self.dropout(cross_out)
        x = x + self.dropout(self.ff(self.norm3(x)))
        return x


# ─── Transformer Encoder ──────────────────────────────────────────────────────
class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers,
                 d_ff, max_len=512, dropout=0.1, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_enc   = PositionalEncoding(d_model, max_len, dropout)
        self.layers    = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model
        self.pad_idx = pad_idx

    def make_src_mask(self, src):
        # src: (batch, seq)  → mask: (batch, 1, 1, seq)
        return (src != self.pad_idx).unsqueeze(1).unsqueeze(2)

    def forward(self, src, src_mask=None):
        if src_mask is None:
            src_mask = self.make_src_mask(src)
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x), src_mask


# ─── Transformer Model (unified) ──────────────────────────────────────────────
class TransformerModel(nn.Module):
    """
    Unified Transformer for four tasks.
    task: 'machine_translation' | 'summarization' | 'sentiment' | 'ner'
    """

    def __init__(self, src_vocab_size, tgt_vocab_size=None,
                 d_model=128, num_heads=4, num_layers=2,
                 d_ff=256, max_len=512, dropout=0.1,
                 pad_idx=0, num_classes=2, task="machine_translation"):
        super().__init__()
        self.task = task
        self.pad_idx = pad_idx
        self.d_model = d_model

        self.encoder = TransformerEncoder(
            src_vocab_size, d_model, num_heads, num_layers, d_ff, max_len, dropout, pad_idx
        )

        if task in ("machine_translation", "summarization"):
            assert tgt_vocab_size is not None
            self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)
            self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
            self.decoder_layers = nn.ModuleList(
                [DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
            )
            self.dec_norm   = nn.LayerNorm(d_model)
            self.output_proj = nn.Linear(d_model, tgt_vocab_size)
        elif task == "sentiment":
            self.classifier = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, num_classes),
            )
        elif task == "ner":
            self.token_classifier = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, num_classes),
            )

    def make_tgt_mask(self, tgt):
        # tgt: (batch, tgt_len)
        tgt_len = tgt.size(1)
        pad_mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)
        causal   = torch.tril(torch.ones(tgt_len, tgt_len, device=tgt.device)).unsqueeze(0).unsqueeze(0)
        return pad_mask & causal.bool()

    def encode(self, src):
        return self.encoder(src)

    def decode(self, tgt, enc_out, src_mask, tgt_mask):
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        for layer in self.decoder_layers:
            x = layer(x, enc_out, src_mask, tgt_mask)
        return self.dec_norm(x)

    def forward(self, src, tgt=None):
        enc_out, src_mask = self.encode(src)

        if self.task in ("machine_translation", "summarization"):
            assert tgt is not None
            tgt_mask = self.make_tgt_mask(tgt)
            dec_out  = self.decode(tgt, enc_out, src_mask, tgt_mask)
            return self.output_proj(dec_out)  # (batch, tgt_len, vocab)

        elif self.task == "sentiment":
            # Mean-pool encoder output (ignore PAD)
            mask_float = src_mask.squeeze(1).squeeze(1).unsqueeze(-1).float()
            pooled = (enc_out * mask_float).sum(1) / mask_float.sum(1).clamp(min=1)
            return self.classifier(pooled)  # (batch, num_classes)

        elif self.task == "ner":
            return self.token_classifier(enc_out)  # (batch, seq_len, num_classes)

    @torch.no_grad()
    def greedy_decode(self, src, max_len=50, sos_idx=1, eos_idx=2):
        """Greedy decoding for seq2seq tasks."""
        self.eval()
        enc_out, src_mask = self.encode(src)
        batch = src.size(0)
        tgt = torch.full((batch, 1), sos_idx, dtype=torch.long, device=src.device)
        for _ in range(max_len - 1):
            tgt_mask = self.make_tgt_mask(tgt)
            dec_out  = self.decode(tgt, enc_out, src_mask, tgt_mask)
            logits   = self.output_proj(dec_out[:, -1, :])
            next_tok = logits.argmax(-1, keepdim=True)
            tgt = torch.cat([tgt, next_tok], dim=1)
            if (next_tok == eos_idx).all():
                break
        return tgt


def build_transformer(task, src_vocab_size, tgt_vocab_size=None, num_classes=2,
                      d_model=128, num_heads=4, num_layers=2, d_ff=256,
                      max_len=512, dropout=0.1, pad_idx=0):
    return TransformerModel(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=d_model, num_heads=num_heads, num_layers=num_layers,
        d_ff=d_ff, max_len=max_len, dropout=dropout,
        pad_idx=pad_idx, num_classes=num_classes, task=task,
    )
